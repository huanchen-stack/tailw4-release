#!/usr/bin/env python3
"""What INT4 base weights change in the sampling distribution, besides the answer length: KL, entropy, stopping, trajectories.

Inference only, one vLLM engine per command. Every stage saves after each chunk of questions and continues where it stopped, so
it can run in short jobs. All outputs go to --out, one folder per adapter:

  sample    BF16 weights + adapter write one answer per question (temperature 1) -> samples.jsonl
  score     one precision reads the same BF16 answers and gives, per token, the probability of the written token and the top 20
            -> score_<precision>/part_*.npz. "bf16_repeat" is a second BF16 pass with other batching: the numerical noise floor.
  continue  one precision continues the same BF16 prefixes from fixed positions (0 = from the start, as in full INT4)
            -> continue_<precision>.jsonl. Compare w4 with bf16 here, never with the original answer's remaining length.
  analyze   CPU only. Prints and writes summary.json; 95% intervals resample questions.

    S="scripts/dist_shift.py"; A="--adapter <peft dir or global_step_200> --out OUT --no-thinking"
    $PY $S sample   $A --data validation.parquet --limit 512 --skip-rows 108,197,425
    $PY $S score    $A --precision bf16        --model Qwen/Qwen3.5-4B
    $PY $S score    $A --precision bf16_repeat --model Qwen/Qwen3.5-4B --max-num-batched-tokens 3072
    $PY $S score    $A --precision w4          --model Intel/Qwen3.5-4B-int4-AutoRound
    $PY $S continue $A --precision bf16        --model Qwen/Qwen3.5-4B
    $PY $S continue $A --precision w4          --model Intel/Qwen3.5-4B-int4-AutoRound
    $PY $S analyze  --out OUT
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

VERL = Path(os.environ.get("TAILW4_VERL", Path(__file__).resolve().parents[1] / "third_party" / "verl")).resolve()
PS = VERL / "examples" / "precision_scheduler"
PRECISIONS = ("bf16", "bf16_repeat", "w4", "w8")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read(path: Path) -> list[dict]:
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").split("\n"):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:  # empty, or cut off by a kill
                pass
    return rows


def append(path: Path, rows: list[dict]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write("".join(json.dumps(r) + "\n" for r in rows))


def rewrite(path: Path, rows: list[dict]) -> None:
    """Drops a last line cut off by a kill, so that appending is safe."""
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def check_setup(args, name: str, **values) -> None:
    """Refuses to mix two settings in one file."""
    path = args.out / f"setup_{name}.json"
    values = {k: str(v) if isinstance(v, Path) else v for k, v in values.items()}
    if path.exists() and json.loads(path.read_text()) != values:
        raise SystemExit(f"{path} describes other settings; use a new --out")
    path.write_text(json.dumps(values, indent=2) + "\n")


def engine(args):
    from vllm import LLM
    from vllm.lora.request import LoRARequest

    adapter = _load("ps_eval", PS / "long_run" / "evaluate_lora_patch.py").resolve_adapter(args.adapter)
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=args.cap + 2048, max_num_seqs=args.max_num_seqs,
              max_num_batched_tokens=args.max_num_batched_tokens, gpu_memory_utilization=args.gpu_memory_utilization,
              enable_lora=True, max_lora_rank=16, enable_prefix_caching=False, trust_remote_code=True)
    return llm, LoRARequest("dist_shift", 1, str(adapter))


def grader():
    sys.path.insert(0, str(VERL))  # the math check imports verl
    return _load("ps_rewards", PS / "rewards.py")


def cmd_sample(args) -> None:
    import pandas as pd
    from transformers import AutoTokenizer
    from vllm import SamplingParams

    skip = {int(x) for x in args.skip_rows.split(",")} if args.skip_rows else set()
    frame = pd.read_parquet(args.data)
    frame = frame.iloc[[i for i in range(len(frame)) if i not in skip]].iloc[: args.limit]
    check_setup(args, "sample", data=args.data.resolve(), limit=args.limit, skip_rows=sorted(skip), adapter=args.adapter,
                model=args.model, cap=args.cap, thinking=not args.no_thinking, seed=args.seed)
    frame.reset_index(names="row_index").to_parquet(args.out / "questions.parquet")
    path = args.out / "samples.jsonl"
    rows = read(path)
    rewrite(path, rows)
    done = {r["row"] for r in rows}
    todo = [i for i in range(len(frame)) if i not in done]
    if not todo:
        return
    prompts = _load("ps_eval", PS / "long_run" / "evaluate_lora_patch.py").render_prompts(
        AutoTokenizer.from_pretrained(args.model, trust_remote_code=True), frame, not args.no_thinking)
    llm, lora = engine(args)
    for at in range(0, len(todo), args.chunk):
        part = todo[at: at + args.chunk]
        params = [SamplingParams(temperature=1.0, top_p=1.0, max_tokens=args.cap, seed=args.seed + i) for i in part]
        outputs = llm.generate([prompts[i] for i in part], params, lora_request=lora)
        append(path, [{"row": i, "prompt_ids": list(o.prompt_token_ids), "response_ids": list(o.outputs[0].token_ids),
                       "finish_reason": o.outputs[0].finish_reason} for i, o in zip(part, outputs, strict=True)])
        print(f"sample: {len(done) + at + len(part)}/{len(frame)}", flush=True)


def cmd_score(args) -> None:
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    samples = sorted(read(args.out / "samples.jsonl"), key=lambda s: s["row"])
    folder = args.out / f"score_{args.precision}"
    folder.mkdir(exist_ok=True)
    check_setup(args, f"score_{args.precision}", model=args.model, answers=len(samples), top_k=args.top_k, chunk=args.chunk,
                max_num_batched_tokens=args.max_num_batched_tokens)
    parts = [(number, samples[at: at + args.chunk]) for number, at in enumerate(range(0, len(samples), args.chunk))]
    parts = [(number, part) for number, part in parts if not (folder / f"part_{number:03d}.npz").exists()]
    if not parts:
        return
    llm, lora = engine(args)
    k = args.top_k
    params = SamplingParams(temperature=1.0, max_tokens=1, prompt_logprobs=k)
    for number, part in parts:
        outputs = llm.generate([TokensPrompt(prompt_token_ids=s["prompt_ids"] + s["response_ids"]) for s in part], params, lora_request=lora)
        columns: dict[str, list] = {"chosen": [], "top_ids": [], "top_lp": [], "row": [], "position": []}
        for sample, output in zip(part, outputs, strict=True):
            start = len(sample["prompt_ids"])
            for offset, token in enumerate(sample["response_ids"]):
                entry = output.prompt_logprobs[start + offset]
                best = sorted(((lp.logprob, i) for i, lp in entry.items()), reverse=True)[:k]
                best += [(-math.inf, -1)] * (k - len(best))
                columns["chosen"].append(entry[token].logprob)
                columns["top_lp"].append([lp for lp, _ in best])
                columns["top_ids"].append([i for _, i in best])
                columns["row"].append(sample["row"])
                columns["position"].append(offset)
        temporary = folder / f"tmp_{number:03d}.npz"
        np.savez_compressed(temporary, **{n: np.asarray(v, np.float32 if n in ("chosen", "top_lp") else np.int32) for n, v in columns.items()})
        temporary.rename(folder / f"part_{number:03d}.npz")
        print(f"score {args.precision}: part {number}, {len(columns['chosen'])} tokens", flush=True)


def cmd_continue(args) -> None:
    import pandas as pd
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    samples = sorted(read(args.out / "samples.jsonl"), key=lambda s: s["row"])
    frame = pd.read_parquet(args.out / "questions.parquet")
    cuts = [int(c) for c in args.cuts.split(",")]
    check_setup(args, f"continue_{args.precision}", model=args.model, cuts=cuts, answers=len(samples), cap=args.cap, seed=args.seed)
    path = args.out / f"continue_{args.precision}.jsonl"
    rows = read(path)
    rewrite(path, rows)
    done = {(r["row"], r["cut"]) for r in rows}
    jobs = [(s, cut) for s in samples for cut in cuts if len(s["response_ids"]) > cut and (s["row"], cut) not in done]
    if not jobs:
        return
    tokenizer, rewards = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True), grader()
    llm, lora = engine(args)
    size = args.chunk * len(cuts)
    for at in range(0, len(jobs), size):
        part = jobs[at: at + size]
        prompts = [TokensPrompt(prompt_token_ids=s["prompt_ids"] + s["response_ids"][:cut]) for s, cut in part]
        # Not the seed of the original answer, or BF16 would partly rewrite it.
        params = [SamplingParams(temperature=1.0, top_p=1.0, max_tokens=args.cap - cut, seed=args.seed + 1_000_000 + 100 * s["row"] + cuts.index(cut))
                  for s, cut in part]
        outputs = llm.generate(prompts, params, lora_request=lora)
        new = []
        for (s, cut), output in zip(part, outputs, strict=True):
            answer = output.outputs[0]
            text = tokenizer.decode(s["response_ids"][:cut] + list(answer.token_ids), skip_special_tokens=True)
            score = rewards.compute_score(str(frame["data_source"].iloc[s["row"]]), text, frame["reward_model"].iloc[s["row"]]["ground_truth"])
            new.append({"row": s["row"], "cut": cut, "tokens": len(answer.token_ids), "finish_reason": answer.finish_reason,
                        "reward": float(score["accuracy"])})
        append(path, new)
        print(f"continue {args.precision}: {at + len(part)}/{len(jobs)}", flush=True)


def topk_entropy(top_lp: np.ndarray) -> np.ndarray:
    """Entropy of the top tokens, with everything else counted as one token (a lower bound, tight when little is left)."""
    p = np.where(np.isfinite(top_lp), np.exp(top_lp), 0.0).astype(np.float64)
    rest = np.clip(1.0 - p.sum(axis=1), 1e-12, 1.0)
    return -np.sum(np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0), axis=1) - rest * np.log(rest)


def load_scores(folder: Path) -> dict[str, np.ndarray]:
    parts = [np.load(p) for p in sorted(folder.glob("part_*.npz"))]
    return {name: np.concatenate([p[name] for p in parts]) for name in parts[0].files}


def ratio_interval(top: np.ndarray, bottom: np.ndarray, rng) -> list[float]:
    """sum(top) / sum(bottom) over questions, with a 95% interval that resamples questions."""
    weights = rng.multinomial(len(top), np.full(len(top), 1 / len(top)), size=5000)
    boot = (weights @ top) / np.maximum(weights @ bottom, 1e-12)
    return [float(top.sum() / max(bottom.sum(), 1e-12)), *(float(x) for x in np.percentile(boot, [2.5, 97.5]))]


def cmd_analyze(args) -> None:
    rng = np.random.default_rng(0)
    samples = {s["row"]: s for s in read(args.out / "samples.jsonl")}
    summary: dict = {"answers": len(samples), "tokens": sum(len(s["response_ids"]) for s in samples.values()),
                     "stopped": sum(s["finish_reason"] == "stop" for s in samples.values())}
    show = lambda v, f="{:.4f}": f"{f} ({f} to {f})".format(*v)  # noqa: E731
    print(f"{summary['answers']} answers, {summary['tokens']} tokens, {summary['stopped']} stopped by themselves")

    if (args.out / "score_bf16").exists():
        base = load_scores(args.out / "score_bf16")
        rows, owner = np.unique(base["row"], return_inverse=True)
        if len(rows) != len(samples) or len(owner) != summary["tokens"]:
            raise SystemExit("score_bf16 is incomplete")
        length = np.asarray([len(samples[r]["response_ids"]) for r in rows])
        ended = np.asarray([samples[r]["finish_reason"] == "stop" for r in rows])
        stopped = (ended[owner] & (base["position"] == length[owner] - 1)).astype(np.float64)
        h_base = topk_entropy(base["top_lp"])
        for precision in PRECISIONS[1:]:
            if not (args.out / f"score_{precision}").exists():
                continue
            q = load_scores(args.out / f"score_{precision}")
            if not (np.array_equal(q["row"], base["row"]) and np.array_equal(q["position"], base["position"])):
                raise SystemExit(f"score_{precision} is incomplete")
            log_ratio = (q["chosen"] - base["chosen"]).astype(np.float64)
            h_q = topk_entropy(q["top_lp"])
            result = summary[precision] = {}
            for label, mask in (("all", np.ones(len(owner), bool)), (f"before {args.split}", base["position"] < args.split),
                                (f"from {args.split}", base["position"] >= args.split)):
                add = lambda x: np.bincount(owner[mask], weights=np.asarray(x, np.float64)[mask], minlength=len(rows))  # noqa: E731,B023
                n = add(np.ones(len(owner)))
                result[label] = {
                    "tokens": int(n.sum()),
                    # E_P[log P/Q] and the lower-variance form of the same quantity; the answers were sampled from P = BF16
                    "kl": ratio_interval(add(-log_ratio), n, rng),
                    "kl_low_variance": ratio_interval(add(np.expm1(log_ratio) - log_ratio), n, rng),
                    "entropy_bf16": ratio_interval(add(h_base), n, rng),
                    "entropy_change": ratio_interval(add(h_q - h_base), n, rng),
                    "same_top_token": ratio_interval(add(q["top_ids"][:, 0] == base["top_ids"][:, 0]), n, rng),
                    # Total probability of stopping over all steps of these answers, against BF16's. Estimated from the steps where
                    # BF16 did stop, weighted by Q/P, which is unbiased because BF16 sampled them. Below 1: tends to go on.
                    "stop_probability_ratio": ratio_interval(add(stopped * np.exp(log_ratio)), add(stopped), rng),
                }
                print(f"\n{precision} against bf16, {label}, {result[label]['tokens']} tokens")
                for name, value in list(result[label].items())[1:]:
                    print(f"  {name}: {show(value)}")

    paths = {p: args.out / f"continue_{p}.jsonl" for p in PRECISIONS}
    if paths["bf16"].exists():
        base = {(r["row"], r["cut"]): r for r in read(paths["bf16"])}
        for precision in PRECISIONS[2:]:
            other = {(r["row"], r["cut"]): r for r in read(paths[precision])}
            if not other:
                continue
            if other.keys() != base.keys():
                raise SystemExit(f"continue_{precision} and continue_bf16 cover different prefixes; one is incomplete")
            result = summary.setdefault(precision, {}).setdefault("continue", {})
            for cut in sorted({c for _, c in base}):
                keys = [key for key in base if key[1] == cut]
                column = lambda side, name: np.asarray([float(side[key][name]) for key in keys])  # noqa: E731,B023
                capped = lambda side: np.asarray([side[key]["finish_reason"] == "length" for key in keys], float)  # noqa: E731,B023
                one = np.ones(len(keys))
                result[cut] = {"prefixes": len(keys),
                               "tokens_bf16": float(column(base, "tokens").mean()),
                               "tokens_ratio": ratio_interval(column(other, "tokens"), column(base, "tokens"), rng),
                               "accuracy_bf16": float(column(base, "reward").mean()),
                               "accuracy_change": ratio_interval(column(other, "reward") - column(base, "reward"), one, rng),
                               "at_cap_bf16": float(capped(base).mean()), "at_cap": float(capped(other).mean())}
                r = result[cut]
                print(f"\n{precision} continues {r['prefixes']} BF16 prefixes of {cut} tokens: tokens {show(r['tokens_ratio'], '{:.3f}')} x BF16's "
                      f"{r['tokens_bf16']:.0f}; accuracy {show(r['accuracy_change'], '{:+.4f}')} against {r['accuracy_bf16']:.4f}; "
                      f"at the cap {r['at_cap']:.1%} against {r['at_cap_bf16']:.1%}")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    def add(name: str, func, chunk: int, batched: int):
        p = sub.add_parser(name)
        p.add_argument("--adapter", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--no-thinking", action="store_true")
        p.add_argument("--cap", type=int, default=24576)
        p.add_argument("--chunk", type=int, default=chunk, help="questions per save")
        p.add_argument("--seed", type=int, default=20261226)
        p.add_argument("--max-num-seqs", type=int, default=128)
        p.add_argument("--max-num-batched-tokens", type=int, default=batched)
        p.add_argument("--gpu-memory-utilization", type=float, default=0.80)
        p.set_defaults(func=func)
        return p

    p = add("sample", cmd_sample, 128, 8192)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--limit", type=int, default=512)
    p.add_argument("--skip-rows", metavar="I,J")
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p = add("score", cmd_score, 32, 4096)  # every prompt token gets a full probability vector, so keep the batch small
    p.add_argument("--precision", choices=PRECISIONS, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--top-k", type=int, default=20)
    p = add("continue", cmd_continue, 64, 8192)
    p.add_argument("--precision", choices=("bf16", "w4", "w8"), required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--cuts", default="0,1000,3000", help="response tokens kept from BF16")
    p = sub.add_parser("analyze")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", type=int, default=3000, help="also report the tokens before and after this position")
    p.set_defaults(func=cmd_analyze)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.func(args)


if __name__ == "__main__":
    main()
