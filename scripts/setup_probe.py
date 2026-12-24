#!/usr/bin/env python3
"""Pick the training problems: sample the untrained BF16 model and check that a setup can answer the paper's question.

    sample   64 prompts x 4 answers for one candidate -> OUT/answers.jsonl, OUT/summary.json
             A = easier Big-Math band, thinking on; B = the hard band of the first runs, thinking off
    rescore  rollout dumps of an existing run (RUN_DIR/rollouts/*.jsonl) under the current reward
    filter   keep the prompts of a sampled candidate that the model solves sometimes -> OUT/train.parquet

    CUDA_VISIBLE_DEVICES=0 $PY scripts/setup_probe.py sample --candidate A --out $WORK/setup_probe/A
    CUDA_VISIBLE_DEVICES=1 $PY scripts/setup_probe.py sample --candidate B --out $WORK/setup_probe/B
    $PY scripts/setup_probe.py rescore RUN_DIR [--steps 2-5]
    $PY scripts/setup_probe.py filter --probe $WORK/setup_probe/B --out $WORK/data/bigmath_filtered

$PY is the run environment (.venv/bin/python). ``sample`` can be repeated with a larger --prompts: finished prompts are
kept and only new ones are sampled, which is how the filter gets enough prompts. Everything uses the reward of the
training runs (examples/precision_scheduler/rewards.py in the verl fork).
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERL = Path(os.environ.get("TAILW4_VERL", ROOT / "third_party" / "verl")).resolve()
PS = VERL / "examples" / "precision_scheduler"
os.environ["PYTHONPATH"] = f"{VERL}:{os.environ.get('PYTHONPATH', '')}"  # the reward's worker processes import verl too
sys.path.insert(0, str(VERL))

# llama8b_solve_rate is in 1/64 units; the hard band is 2/64 .. 16/64.
CANDIDATES = {
    "A": {"min_solve_rate": 17 / 64, "max_solve_rate": 32 / 64, "thinking": True},
    "B": {"min_solve_rate": 2 / 64, "max_solve_rate": 16 / 64, "thinking": False},
}
# Fixed before sampling (2026-12-24).
MAX_CAP_RATE, REWARD_RANGE, MIN_MIXED = 0.10, (0.25, 0.75), 0.35
CHUNK = 256  # prompts per generate call; answers are saved after each


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:  # a line cut off by a kill
            pass
    return rows


def quantile(values: list[int], q: float) -> int:
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def summarize(rows: list[dict], cap: int, n: int) -> dict:
    lengths = [r["response_tokens"] for r in rows]
    capped = [r for r in rows if r["finish_reason"] == "length"]
    finished = [r for r in rows if r["finish_reason"] != "length"]
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["row_index"]].append(r["reward"])
    groups = [g for g in groups.values() if len(g) == n]
    out = {
        "prompts": len(groups),
        "answers": len(rows),
        "cap_rate": len(capped) / len(rows),
        "mean_tokens": statistics.mean(lengths),
        "length_quantiles": {str(q): quantile(lengths, q) for q in (0.1, 0.25, 0.5, 0.667, 0.75, 0.8, 0.9, 0.95)},
        "alive_of_32_at": {str(t): round(32 * sum(x > t for x in lengths) / len(lengths), 1)
                           for t in (1000, 2000, 4000, 8000, 12000, 16000, 20000, cap - 1)},
        "mean_reward": statistics.mean(r["reward"] for r in rows),
        "mean_reward_finished": statistics.mean([r["reward"] for r in finished] or [0]),
        "mean_reward_capped": statistics.mean([r["reward"] for r in capped] or [0]),
        "groups_mixed": sum(len(set(g)) > 1 for g in groups) / max(len(groups), 1),
        "groups_all_right": sum(min(g) > 0 for g in groups) / max(len(groups), 1),
        "groups_all_wrong": sum(max(g) == 0 for g in groups) / max(len(groups), 1),
        # Checks of the reward itself: finished answers it refuses to read (the model ignores the format).
        "finished_but_not_graded": sum(not r["graded"] for r in finished) / max(len(finished), 1),
    }
    out["passes"] = {
        "cap_rate": out["cap_rate"] <= MAX_CAP_RATE,
        "mean_reward": REWARD_RANGE[0] <= out["mean_reward"] <= REWARD_RANGE[1],
        "groups_mixed": out["groups_mixed"] >= MIN_MIXED,
    }
    return out


def cmd_sample(args) -> None:
    import pandas as pd

    setup = CANDIDATES[args.candidate]
    data = args.out / "data"
    if not (data / "manifest.json").exists():
        prepare = load("prepare_bigmath", PS / "data" / "prepare_bigmath.py")
        prepare.prepare(source=Path(args.source or prepare.DEFAULT_SOURCE), output_dir=data,
                        min_solve_rate=setup["min_solve_rate"], max_solve_rate=setup["max_solve_rate"])
    frame = pd.read_parquet(data / "train.parquet").iloc[: args.prompts]
    path = args.out / "answers.jsonl"
    rows = read_jsonl(path)
    counts = collections.Counter(r["row_index"] for r in rows)
    todo = [i for i in range(len(frame)) if counts[i] < args.n]
    rows = [r for r in rows if counts[r["row_index"]] >= args.n]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    if todo:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        rewards = load("ps_rewards", PS / "rewards.py")
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        llm = LLM(model=args.model, dtype="bfloat16", max_model_len=args.cap + 2048, max_num_seqs=args.max_num_seqs,
                  max_num_batched_tokens=8192, gpu_memory_utilization=args.gpu_memory_utilization,
                  enable_prefix_caching=False, trust_remote_code=True)
        for at in range(0, len(todo), CHUNK):
            part = todo[at : at + CHUNK]
            prompts = [tokenizer.apply_chat_template([dict(m) for m in frame.iloc[i]["prompt"]], tokenize=False,
                                                     add_generation_prompt=True, enable_thinking=setup["thinking"]) for i in part]
            # One request per answer, each with its own seed.
            requests = [(i, k, p) for i, p in zip(part, prompts) for k in range(args.n)]
            params = [SamplingParams(temperature=1.0, top_p=1.0, max_tokens=args.cap, seed=args.seed + i * args.n + k)
                      for i, k, _ in requests]
            started = time.time()
            outputs = llm.generate([p for _, _, p in requests], params)
            print(f"{len(requests)} answers in {time.time() - started:.0f} s", flush=True)
            with path.open("a", encoding="utf-8") as stream:
                for (i, k, _), output in zip(requests, outputs, strict=True):
                    answer, item = output.outputs[0], frame.iloc[i]
                    row = {"row_index": i, "sample": k, "response_tokens": len(answer.token_ids),
                           "finish_reason": answer.finish_reason, "gold": item["reward_model"]["ground_truth"],
                           "graded": rewards.final_answer(answer.text) is not None,
                           "reward": rewards.compute_score(item["data_source"], answer.text,
                                                           item["reward_model"]["ground_truth"])["score"],
                           "response": answer.text}
                    rows.append(row)
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"candidate": args.candidate, **setup, "cap": args.cap, "n": args.n, **summarize(rows, args.cap, args.n)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def cmd_rescore(args) -> None:
    rewards = load("ps_rewards", PS / "rewards.py")
    lo, hi = (int(x) for x in args.steps.split("-")) if args.steps else (0, 10**9)
    files = sorted((args.run_dir / "rollouts").glob("*.jsonl"), key=lambda p: int(p.stem))
    kinds, groups, old, new, changed = collections.Counter(), collections.defaultdict(list), [], [], []
    for path in (p for p in files if lo <= int(p.stem) <= hi):
        for row in read_jsonl(path):
            text = row["output"]
            score = rewards.compute_score(rewards.BIGMATH, text, row["gts"])["score"]
            read = rewards.final_answer(text)
            kind = "unfinished" if read is None else "answer tag" if read.startswith(r"\boxed{") else "finished without tag"
            before = float(row["score"])
            kinds[(kind, before, score)] += 1
            old.append(before)
            new.append(score)
            groups[(path.stem, row["uid"].rsplit("_", 2)[0])].append(score)
            if before != score:
                changed.append((path.stem, row["uid"], before, score, str(row["gts"])[:40], text[-120:]))
    print(f"{len(new)} answers: mean reward {statistics.mean(old):.3f} before, {statistics.mean(new):.3f} now")
    for (kind, before, score), count in sorted(kinds.items()):
        print(f"  {kind:22} {before:.0f} -> {score:.0f}: {count}")
    multi = [g for g in groups.values() if len(g) > 1]
    if multi:
        print(f"groups: mixed {sum(len(set(g)) > 1 for g in multi)}/{len(multi)}, "
              f"all right {sum(min(g) > 0 for g in multi)}, all wrong {sum(max(g) == 0 for g in multi)}")
    for item in changed[: args.show]:
        print("changed:", item)


def cmd_filter(args) -> None:
    import pandas as pd

    per_prompt = collections.defaultdict(list)
    for row in read_jsonl(args.probe / "answers.jsonl"):
        per_prompt[row["row_index"]].append(row["reward"])
    keep = sorted(i for i, g in per_prompt.items() if len(g) >= 2 and 0 < sum(g) < len(g))
    frame = pd.read_parquet(args.probe / "data" / "train.parquet")
    args.out.mkdir(parents=True, exist_ok=True)
    frame.iloc[keep].to_parquet(args.out / "train.parquet", index=False)
    for name in ("validation", "test"):  # held-out problems stay unfiltered
        pd.read_parquet(args.probe / "data" / f"{name}.parquet").to_parquet(args.out / f"{name}.parquet", index=False)
    print(f"kept {len(keep)} of {len(per_prompt)} sampled prompts -> {args.out / 'train.parquet'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sample")
    p.add_argument("--candidate", choices=sorted(CANDIDATES), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prompts", type=int, default=64)
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--cap", type=int, default=24576)
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--source", help="Big-Math parquet (default: the pinned snapshot in the HF cache)")
    p.add_argument("--max-num-seqs", type=int, default=64)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=20261224)
    p.set_defaults(func=cmd_sample)
    p = sub.add_parser("rescore")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--steps", help="FIRST-LAST")
    p.add_argument("--show", type=int, default=15, help="changed answers to print")
    p.set_defaults(func=cmd_rescore)
    p = sub.add_parser("filter")
    p.add_argument("--probe", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_filter)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
