#!/usr/bin/env python3
"""Accuracy with the sampling used in training (temperature 1), several answers per question, for one or more checkpoints.

The main evaluation is greedy. Greedy answers can run into repetition loops that never finish, which training never sees,
so this measures what GRPO optimizes: the expected reward of a sampled answer. Same prompts, reward, cap and BF16 weights.

  sample   writes OUT/<name>.jsonl, one row per answer, for every --adapter NAME=PATH (a PEFT directory or a verl
           checkpoint global_step_K; "none" = the plain model). An interrupted run continues where it stopped.
  compare  accuracy per checkpoint and paired differences between checkpoints; intervals resample questions. CPU only.

    $PY scripts/sampled_eval.py sample --data train.parquet --rows 3072:4096 --no-thinking --out OUT \\
        --adapter start=<exp>/start/adapter --adapter bf16=<exp>/runs/bf16/seed42/checkpoints/global_step_100
    $PY scripts/sampled_eval.py compare --out OUT --pair bf16:start
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERL = Path(os.environ.get("TAILW4_VERL", ROOT / "third_party" / "verl")).resolve()
MODEL = "Qwen/Qwen3.5-4B"


def read(path: Path) -> list[dict]:
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").split("\n"):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:  # empty, or cut off by a kill
                pass
    return rows


def boxed_letter(text: str) -> str | None:
    """The option letter in the last \\boxed{}, for multiple-choice questions."""
    found = re.findall(r"\\boxed\{\s*(?:\\(?:text|textbf|mathrm|mathbf)\{)?\s*\(?([A-J])\b", text)
    return found[-1] if found else None


def cmd_sample(args) -> None:
    import pandas as pd
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    spec = importlib.util.spec_from_file_location(
        "evaluate_lora_patch", VERL / "examples" / "precision_scheduler" / "long_run" / "evaluate_lora_patch.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    sys.path.insert(0, str(VERL))  # the math check imports verl
    rewards = ev.load_rewards()
    sys.path.insert(0, str(ROOT / "scripts"))
    import logic_rewards

    adapters = {}
    for item in args.adapter:
        name, sep, path = item.partition("=")
        if not sep or not name or name in adapters:
            raise SystemExit(f"--adapter needs a new NAME=PATH, got {item!r}")
        adapters[name] = None if path == "none" else ev.resolve_adapter(Path(path))
    first, last = (int(x) for x in args.rows.split(":")) if args.rows else (0, None)
    frame = pd.read_parquet(args.data).iloc[first:last]
    args.out.mkdir(parents=True, exist_ok=True)
    setup = {"data": str(args.data.resolve()), "rows": args.rows, "n": args.n, "seed": args.seed, "cap": args.cap,
             "thinking": not args.no_thinking, "questions": len(frame)}
    if args.model != MODEL:
        setup["model"] = args.model
    record = args.out / "setup.json"
    if record.exists() and json.loads(record.read_text()) != setup:
        raise SystemExit(f"{record} describes other settings; use a new --out")
    record.write_text(json.dumps(setup, indent=2) + "\n")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompts = ev.render_prompts(tokenizer, frame, not args.no_thinking)
    golds = [item["ground_truth"] for item in frame["reward_model"]]
    sources = [str(s) for s in frame["data_source"]]
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=args.cap + 2048, max_num_seqs=args.max_num_seqs,
              max_num_batched_tokens=8192, gpu_memory_utilization=args.gpu_memory_utilization, enable_lora=True,
              max_lora_rank=16, enable_prefix_caching=False, trust_remote_code=True)
    for number, (name, adapter) in enumerate(adapters.items(), start=1):
        path = args.out / f"{name}.jsonl"
        rows = read(path)
        counts: dict[int, int] = {}
        for r in rows:
            counts[r["row_index"]] = counts.get(r["row_index"], 0) + 1
        path.write_text("".join(json.dumps(r) + "\n" for r in rows if counts[r["row_index"]] == args.n), encoding="utf-8")
        todo = [i for i in range(len(frame)) if counts.get(first + i, 0) != args.n]
        started = time.time()
        for at in range(0, len(todo), args.chunk):
            part = todo[at: at + args.chunk]
            # per question, so every checkpoint gets the same random numbers; vLLM adds 0..n-1 for the n answers
            params = [SamplingParams(n=args.n, temperature=1.0, top_p=1.0, max_tokens=args.cap, seed=args.seed + args.n * i) for i in part]
            lora = LoRARequest(name, number, str(adapter)) if adapter else None
            outputs = llm.generate([prompts[i] for i in part], params, lora_request=lora)
            with path.open("a", encoding="utf-8") as stream:
                for i, output in zip(part, outputs, strict=True):
                    for answer in output.outputs:
                        if sources[i] == "choice_letter":
                            score = {"accuracy": answer.finish_reason == "stop" and boxed_letter(answer.text) == golds[i]}
                        elif sources[i] == logic_rewards.SOURCE:
                            score = logic_rewards.compute_score(sources[i], answer.text, golds[i])
                        else:
                            score = rewards.compute_score(sources[i], answer.text, golds[i])
                        stream.write(json.dumps({"row_index": first + i, "reward": float(score["accuracy"]), "tokens": len(answer.token_ids),
                                                 "finish_reason": answer.finish_reason, "answer": answer.text}) + "\n")
            print(f"{name}: {at + len(part)}/{len(todo)} questions, {(time.time() - started) / 60:.1f} min", flush=True)


def cmd_compare(args) -> None:
    setup = json.loads((args.out / "setup.json").read_text())
    skip = {int(x) for x in args.skip_rows.split(",")} if args.skip_rows else set()
    print(f"{setup['questions'] - len(skip)} questions, {setup['n']} answers each, rows {setup['rows'] or 'all'} of {setup['data']}"
          + (f", without rows {sorted(skip)}" if skip else ""))
    scores: dict[str, dict[int, float]] = {}
    summary: dict = {"setup": setup, "skipped_rows": sorted(skip), "accuracy": {}, "pairs": {}}
    rng = random.Random(0)

    def interval(values: list[float]) -> tuple[float, float]:
        boot = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(5000))
        return boot[124], boot[4874]

    paths = {path.stem: path for path in sorted(args.out.glob("*.jsonl"))}
    for other in args.other:
        label, _, folder = other.partition("=")
        there = json.loads((Path(folder) / "setup.json").read_text())
        if {k: v for k, v in there.items() if k != "model"} != {k: v for k, v in setup.items() if k != "model"}:
            raise SystemExit(f"{folder} has other questions or sampling settings")
        paths.update({f"{label}/{path.stem}": path for path in sorted(Path(folder).glob("*.jsonl"))})
    for name, path in paths.items():
        groups: dict[int, list[dict]] = {}
        for r in read(path):
            groups.setdefault(r["row_index"], []).append(r)
        if len(groups) != setup["questions"] or any(len(g) != setup["n"] for g in groups.values()):
            print(f"{name}: incomplete ({len(groups)} questions), left out")
            continue
        if not skip <= groups.keys():
            raise SystemExit(f"--skip-rows: not in {name}: {sorted(skip - groups.keys())}")
        groups = {k: g for k, g in groups.items() if k not in skip}
        rows = [r for g in groups.values() for r in g]
        scores[name] = {k: statistics.fmean(r["reward"] for r in g) for k, g in groups.items()}
        low, high = interval(list(scores[name].values()))
        info = {"accuracy": statistics.fmean(scores[name].values()), "low": low, "high": high,
                "mean_tokens": statistics.fmean(r["tokens"] for r in rows),
                "unfinished": sum(r["finish_reason"] == "length" for r in rows),
                "mixed_questions": sum(0 < s < 1 for s in scores[name].values()) / len(groups)}
        # a gain can come from new questions solved (fewer with 0 right) or from answering known ones more reliably (more with n right)
        right = [round(s * setup["n"]) for s in scores[name].values()]
        info["questions_by_right_answers"] = [right.count(k) / len(right) for k in range(setup["n"] + 1)]
        summary["accuracy"][name] = info
        print(f"{name:20} accuracy {info['accuracy']:.4f} ({low:.4f}-{high:.4f}), {info['mean_tokens']:.0f} tokens per answer, "
              f"{info['unfinished']} of {len(rows)} unfinished, {info['mixed_questions']:.1%} of questions with different rewards")
        print(f"{'':20} questions with 0..{setup['n']} right answers: " + " ".join(f"{x:.1%}" for x in info["questions_by_right_answers"]))
    for pair in args.pair:
        a, _, b = pair.partition(":")
        if a not in scores or b not in scores:
            print(f"{pair}: missing")
            continue
        diff = [scores[a][k] - scores[b][k] for k in scores[a]]
        low, high = interval(diff)
        summary["pairs"][f"{a} - {b}"] = {"difference": statistics.fmean(diff), "low": low, "high": high}
        print(f"{a} - {b}: {statistics.fmean(diff):+.4f} (95% interval {low:+.4f} to {high:+.4f})")
    (args.out / ("comparison_skipped_rows.json" if skip else "comparison.json")).write_text(json.dumps(summary, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("sample")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--rows", help="FIRST:LAST, positions in the parquet file (default: all)")
    p.add_argument("--adapter", action="append", required=True, metavar="NAME=PATH")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--cap", type=int, default=24576)
    p.add_argument("--seed", type=int, default=20261224)
    p.add_argument("--no-thinking", action="store_true")
    p.add_argument("--chunk", type=int, default=256, help="questions per save; smaller loses less when a job ends")
    p.add_argument("--model", default=MODEL, help="weights to sample with; use a separate --out for others, such as the INT4 checkpoint")
    p.add_argument("--max-num-seqs", type=int, default=128)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    p.set_defaults(func=cmd_sample)
    p = sub.add_parser("compare")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--other", action="append", default=[], metavar="LABEL=OUT", help="add another --out, named LABEL/<name>")
    p.add_argument("--pair", action="append", default=[], metavar="A:B")
    p.add_argument("--skip-rows", metavar="I,J", help="leave these row_index values out of every checkpoint, such as near-copies of training questions")
    p.set_defaults(func=cmd_compare)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
