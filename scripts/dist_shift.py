#!/usr/bin/env python3
"""Offline analysis: how weight quantization changes the sampling distribution, beyond response length.

Answers the ICLR AC's question ("quantization perturbs logits, entropy, reasoning trajectories and EOS,
not only length") and gives the counterfactual "what if the tail had not been quantized" at fixed
prefixes. Inference only; one vLLM engine per process, so run the stages as separate commands.

Stages (all outputs under --out):

  sample    BF16 base (+ LoRA adapter) samples one response per held-out prompt at temperature 1.0.
            -> samples.jsonl  {row, prompt_ids, response_ids, finish_reason, reward}
  score     Teacher-forces every BF16 sample under one precision (bf16 | w4 | w8) and records, per response
            token, the log-probability of the sampled token and the top-K distribution.
            -> score_<precision>.npz
  continue  Cuts every BF16 sample at fractions of its length and lets one precision continue the BF16
            prefix (temperature 1.0, remaining budget up to the cap).
            -> continue_<precision>.jsonl  {row, cut_frac, prefix_tokens, cont_tokens, finish_reason, reward}
  analyze   Per position bin: KL(BF16 || Q) (k1 and k3 estimators over BF16-sampled tokens; unbiased because
            the tokens were sampled from BF16), BF16 entropy, top-K entropy of Q, top-1 agreement, the
            log-ratio log Q(y)/BF16(y) that truncated IS sees, P(EOS) under each precision at the positions
            where BF16 actually stopped, and the continuation lengths / accuracy per cut.
            -> dist_shift_summary.json, dist_shift_bins.csv

Example (Qwen3.5-4B, Big-Math validation of the e2e experiment, adapter from a checkpoint):
  W=$TAILW4_WORK/experiments/e2e_q4b_bigmath
  python scripts/dist_shift.py sample   --base-model Qwen/Qwen3.5-4B --adapter <peft dir> --data $W/data/train/validation.parquet --out $W/dist_shift/step100
  python scripts/dist_shift.py score    --model Qwen/Qwen3.5-4B --precision bf16 --adapter <peft dir> --out $W/dist_shift/step100
  python scripts/dist_shift.py score    --model Intel/Qwen3.5-4B-int4-AutoRound --precision w4 --adapter <peft dir> --out ...
  python scripts/dist_shift.py score    --model <w8a16 checkpoint> --precision w8 --adapter <peft dir> --out ...
  python scripts/dist_shift.py continue --model <same per precision> --precision {bf16,w4,w8} --adapter <peft dir> --out ...
  python scripts/dist_shift.py analyze  --out $W/dist_shift/step100
The adapter may be a PEFT dir or a verl FSDP checkpoint (global_step_k); it is exported like the eval stage does.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
PS = REPO / "third_party" / "verl" / "examples" / "precision_scheduler"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _eval_module():
    return _load("ps_eval", PS / "long_run" / "evaluate_lora_patch.py")


def _rewards():
    return _load("ps_rewards", PS / "rewards.py")


def _engine(args, model: str):
    from vllm import LLM

    return LLM(
        model=model,
        tokenizer=args.tokenizer or None,
        dtype="bfloat16",
        max_model_len=args.max_response_tokens + args.max_prompt_tokens,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_lora=args.adapter is not None,
        max_lora_rank=args.max_lora_rank,
        enable_prefix_caching=False,
        trust_remote_code=True,
        seed=args.seed,
    )


def _lora(args):
    if args.adapter is None:
        return None
    from vllm.lora.request import LoRARequest

    adapter = _eval_module().resolve_adapter(args.adapter)
    return LoRARequest("dist_shift", 1, str(adapter))


def _read_jsonl(path: Path) -> list[dict]:
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


def _score_text(rewards, frame, row: int, text: str) -> float:
    gold = frame["reward_model"].iloc[row]["ground_truth"]
    source = str(frame["data_source"].iloc[row])
    return float(rewards.compute_score(source, text, gold)["accuracy"])


# ----------------------------------------------------------------------------------------------- stages


def cmd_sample(args) -> None:
    import pandas as pd
    from transformers import AutoTokenizer
    from vllm import SamplingParams

    frame = pd.read_parquet(args.data)
    if args.limit:
        frame = frame.sample(n=min(args.limit, len(frame)), random_state=args.seed).sort_index()
    frame = frame.reset_index(drop=True)
    frame.to_parquet(args.out / "prompts.parquet")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.base_model, trust_remote_code=True)
    prompts = _eval_module().render_prompts(tokenizer, frame, enable_thinking=True)
    llm = _engine(args, args.base_model)
    params = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=args.max_response_tokens, seed=args.seed)
    outputs = llm.generate(prompts, params, lora_request=_lora(args))
    rewards = _rewards()
    rows = []
    for row, out in enumerate(outputs):
        completion = out.outputs[0]
        rows.append({
            "row": row,
            "prompt_ids": list(out.prompt_token_ids),
            "response_ids": list(completion.token_ids),
            "finish_reason": completion.finish_reason,
            "reward": _score_text(rewards, frame, row, completion.text),
        })
    _write_jsonl(args.out / "samples.jsonl", rows)
    print(f"sampled {len(rows)} responses, mean length {np.mean([len(r['response_ids']) for r in rows]):.0f}")


def cmd_score(args) -> None:
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    samples = _read_jsonl(args.out / "samples.jsonl")
    llm = _engine(args, args.model)
    params = SamplingParams(temperature=1.0, max_tokens=1, prompt_logprobs=args.top_k)
    prompts = [TokensPrompt(prompt_token_ids=s["prompt_ids"] + s["response_ids"]) for s in samples]
    outputs = llm.generate(prompts, params, lora_request=_lora(args))
    k = args.top_k
    chosen, top_ids, top_lp, owner, position = [], [], [], [], []
    for sample, out in zip(samples, outputs, strict=True):
        start = len(sample["prompt_ids"])
        plp = out.prompt_logprobs
        for offset, token in enumerate(sample["response_ids"]):
            entry = plp[start + offset]
            chosen.append(entry[token].logprob)
            ranked = sorted(entry.items(), key=lambda item: -item[1].logprob)[:k]
            ids = [tid for tid, _ in ranked] + [-1] * (k - len(ranked))
            lps = [lp.logprob for _, lp in ranked] + [-math.inf] * (k - len(ranked))
            top_ids.append(ids)
            top_lp.append(lps)
            owner.append(sample["row"])
            position.append(offset)
    np.savez_compressed(
        args.out / f"score_{args.precision}.npz",
        chosen=np.asarray(chosen, np.float32),
        top_ids=np.asarray(top_ids, np.int32),
        top_lp=np.asarray(top_lp, np.float32),
        row=np.asarray(owner, np.int32),
        position=np.asarray(position, np.int32),
    )
    print(f"scored {len(samples)} responses / {len(chosen)} tokens under {args.precision}")


def cmd_continue(args) -> None:
    import pandas as pd
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    samples = _read_jsonl(args.out / "samples.jsonl")
    frame = pd.read_parquet(args.out / "prompts.parquet")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.model, trust_remote_code=True)
    cuts = [float(c) for c in args.cuts.split(",")]
    jobs = []
    for s in samples:
        length = len(s["response_ids"])
        for frac in cuts:
            keep = int(length * frac)
            if length - keep < 2:
                continue
            jobs.append((s, frac, keep))
    llm = _engine(args, args.model)
    prompts, params = [], []
    for i, (s, frac, keep) in enumerate(jobs):
        prompts.append(TokensPrompt(prompt_token_ids=s["prompt_ids"] + s["response_ids"][:keep]))
        params.append(SamplingParams(temperature=1.0, top_p=1.0, max_tokens=args.max_response_tokens - keep, seed=args.seed + i))
    outputs = llm.generate(prompts, params, lora_request=_lora(args))
    rewards = _rewards()
    rows = []
    for (s, frac, keep), out in zip(jobs, outputs, strict=True):
        completion = out.outputs[0]
        text = tokenizer.decode(s["response_ids"][:keep] + list(completion.token_ids), skip_special_tokens=True)
        rows.append({
            "row": s["row"], "cut_frac": frac, "prefix_tokens": keep,
            "cont_tokens": len(completion.token_ids), "bf16_rest_tokens": len(s["response_ids"]) - keep,
            "finish_reason": completion.finish_reason, "reward": _score_text(rewards, frame, s["row"], text),
        })
    _write_jsonl(args.out / f"continue_{args.precision}.jsonl", rows)
    print(f"{args.precision}: {len(rows)} continuations")


# ------------------------------------------------------------------------------------------------ analyze


def _topk_entropy(top_lp: np.ndarray) -> np.ndarray:
    """Entropy of the top-K distribution with the residual mass as one extra bucket (a lower bound)."""
    p = np.exp(np.where(np.isfinite(top_lp), top_lp, -np.inf))
    mass = p.sum(axis=1)
    residual = np.clip(1.0 - mass, 1e-12, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.nansum(np.where(p > 0, p * np.log(p), 0.0), axis=1)
    return h - residual * np.log(residual)


def cmd_analyze(args) -> None:
    import pandas as pd

    samples = {s["row"]: s for s in _read_jsonl(args.out / "samples.jsonl")}
    base = np.load(args.out / "score_bf16.npz")
    bins = [int(b) for b in args.bins.split(",")]
    summary: dict = {"responses": len(samples), "bf16_tokens": int(len(base["chosen"]))}
    table = []
    for prec in ("w8", "w4"):
        path = args.out / f"score_{prec}.npz"
        if not path.exists():
            continue
        q = np.load(path)
        assert np.array_equal(q["row"], base["row"]) and np.array_equal(q["position"], base["position"])
        log_ratio = q["chosen"] - base["chosen"]  # log Q(y) - log P(y), y ~ P
        k1 = -log_ratio
        k3 = np.expm1(log_ratio) - log_ratio
        h_p = -base["chosen"]
        h_q = _topk_entropy(q["top_lp"])
        h_p_topk = _topk_entropy(base["top_lp"])
        agree = (q["top_ids"][:, 0] == base["top_ids"][:, 0]).astype(np.float64)
        trunc = (np.exp(-log_ratio) > args.tis_threshold).astype(np.float64)  # P/Q > c: weight capped by TIS
        # P(EOS) where BF16 stopped: the sampled token at the last position of a finished response is EOS.
        last = np.zeros(len(base["row"]), bool)
        for row, s in samples.items():
            if s["finish_reason"] == "stop" and s["response_ids"]:
                idx = np.nonzero((base["row"] == row) & (base["position"] == len(s["response_ids"]) - 1))[0]
                last[idx] = True
        summary[prec] = {
            "kl_k1": float(k1.mean()), "kl_k3": float(k3.mean()),
            "entropy_bf16_sampled": float(h_p.mean()), "entropy_bf16_topk": float(h_p_topk.mean()),
            "entropy_q_topk": float(h_q.mean()), "top1_agreement": float(agree.mean()),
            "tis_truncated_frac": float(trunc.mean()),
            "eos_at_bf16_stop": {"bf16": float(np.exp(base["chosen"][last]).mean()) if last.any() else None,
                                 prec: float(np.exp(q["chosen"][last]).mean()) if last.any() else None,
                                 "n": int(last.sum())},
        }
        pos = base["position"]
        edges = bins + [int(pos.max()) + 1]
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (pos >= lo) & (pos < hi)
            if not m.any():
                continue
            table.append({"precision": prec, "pos_lo": lo, "pos_hi": hi, "tokens": int(m.sum()),
                          "kl_k1": float(k1[m].mean()), "kl_k3": float(k3[m].mean()),
                          "entropy_bf16_topk": float(h_p_topk[m].mean()), "entropy_q_topk": float(h_q[m].mean()),
                          "top1_agreement": float(agree[m].mean()), "tis_truncated_frac": float(trunc[m].mean())})
    cont = {}
    for prec in ("bf16", "w8", "w4"):
        path = args.out / f"continue_{prec}.jsonl"
        if not path.exists():
            continue
        frame = pd.DataFrame(_read_jsonl(path))
        cont[prec] = {
            str(frac): {"n": int(len(g)), "cont_tokens_mean": float(g.cont_tokens.mean()),
                        "bf16_rest_tokens_mean": float(g.bf16_rest_tokens.mean()),
                        "inflation": float(g.cont_tokens.mean() / max(g.bf16_rest_tokens.mean(), 1e-9)),
                        "cap_rate": float((g.finish_reason == "length").mean()), "accuracy": float(g.reward.mean())}
            for frac, g in frame.groupby("cut_frac")
        }
    summary["continuations"] = cont
    summary["bf16_sample_accuracy"] = float(np.mean([s["reward"] for s in samples.values()]))
    (args.out / "dist_shift_summary.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame(table).to_csv(args.out / "dist_shift_bins.csv", index=False)
    print(json.dumps(summary, indent=2))


# ------------------------------------------------------------------------------------------------ CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def engine_args(p):
        p.add_argument("--adapter", type=Path, default=None)
        p.add_argument("--tokenizer", default=None)
        p.add_argument("--max-response-tokens", type=int, default=24576)
        p.add_argument("--max-prompt-tokens", type=int, default=2048)
        p.add_argument("--max-num-seqs", type=int, default=64)
        p.add_argument("--max-num-batched-tokens", type=int, default=4096, help="bounds prompt-logprob memory")
        p.add_argument("--max-lora-rank", type=int, default=16)
        p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
        p.add_argument("--seed", type=int, default=20261220)

    p = sub.add_parser("sample")
    engine_args(p)
    p.add_argument("--base-model", required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--limit", type=int, default=256)
    p.set_defaults(func=cmd_sample)

    p = sub.add_parser("score")
    engine_args(p)
    p.add_argument("--model", required=True)
    p.add_argument("--precision", choices=("bf16", "w4", "w8"), required=True)
    p.add_argument("--top-k", type=int, default=20)
    p.set_defaults(func=cmd_score)

    p = sub.add_parser("continue")
    engine_args(p)
    p.add_argument("--model", required=True)
    p.add_argument("--precision", choices=("bf16", "w4", "w8"), required=True)
    p.add_argument("--cuts", default="0,0.5,0.75,0.9")
    p.set_defaults(func=cmd_continue)

    p = sub.add_parser("analyze")
    p.add_argument("--bins", default="0,1000,2000,4000,8000,12000,16000,20000")
    p.add_argument("--tis-threshold", type=float, default=2.0)
    p.set_defaults(func=cmd_analyze)

    for p in sub.choices.values():
        p.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
