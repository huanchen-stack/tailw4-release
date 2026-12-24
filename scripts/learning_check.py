#!/usr/bin/env python3
"""Did the arms learn anything the greedy accuracy misses? Training rewards over time and what unfinished answers cost.

    python scripts/learning_check.py EXPERIMENT_DIR [--steps 100] [--seed 42]

CPU only, standard library, reads runs/<arm>/seed*/rollouts/<step>.jsonl and eval/. Steps use different problems, so a
change of the reward over the steps mixes learning with problem difficulty; the difference between two arms at the same
steps does not, since they answer the same problems.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

ARMS = ("bf16", "tail_w4", "uniform_w4")


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8", errors="replace").split("\n") if line.strip()]


def mean_interval(values: list[float]) -> str:
    rng = random.Random(0)
    boot = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(5000))
    return f"{statistics.fmean(values):+.3f} ({boot[124]:+.3f} to {boot[4874]:+.3f})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", type=Path)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # step -> problem -> rewards of its answers
    arms: dict[str, dict[int, dict[str, list[float]]]] = {}
    for arm in ARMS:
        for path in (args.experiment / "runs" / arm / f"seed{args.seed}" / "rollouts").glob("*.jsonl"):
            if 1 <= int(path.stem) <= args.steps:
                groups: dict[str, list[float]] = {}
                for r in read(path):
                    groups.setdefault(r["input"], []).append(float(r["score"]))
                arms.setdefault(arm, {})[int(path.stem)] = groups
    blocks = [(i * args.steps // 4 + 1, (i + 1) * args.steps // 4) for i in range(4)]
    print("training reward (share of problems whose answers got different rewards)")
    for arm, steps in arms.items():
        cells = []
        for low, high in blocks:
            groups = [g for s, gs in steps.items() if low <= s <= high for g in gs.values()]
            cells.append(f"steps {low}-{high}: " + (f"{statistics.fmean(x for g in groups for x in g):.3f} ({statistics.fmean(len(set(g)) > 1 for g in groups):.0%})"
                                                    if groups else "-"))
        print(f"  {arm:11} " + "   ".join(cells))
    print("difference to BF16 on the same problems (95% interval over problems)")
    for arm in (a for a in arms if a != "bf16" and "bf16" in arms):
        for low, high in blocks:
            diff = [statistics.fmean(arms[arm][s][p]) - statistics.fmean(arms["bf16"][s][p])
                    for s in arms[arm] if low <= s <= high and s in arms["bf16"] for p in arms[arm][s] if p in arms["bf16"][s]]
            if diff:
                print(f"  {arm:11} steps {low}-{high}: {mean_interval(diff)}, {len(diff)} problems")

    # Tail-W4's BF16 rollouts and its switched ones: a gap only in the switched ones comes from sampling with INT4 weights,
    # a gap in both from what the arm has learned.
    switched = {int(r["rollout_index"]) for r in read(args.experiment / "runs" / "tail_w4" / f"seed{args.seed}" / "switch_observations.jsonl")
                if r.get("event") == "switch_cohort"}
    if switched and "bf16" in arms and "tail_w4" in arms:
        for label, chosen in (("with a switch to INT4", switched), ("entirely in BF16", set(arms["tail_w4"]) - switched)):
            diff = [statistics.fmean(arms["tail_w4"][s][p]) - statistics.fmean(arms["bf16"][s][p])
                    for s in sorted(chosen) if s in arms["tail_w4"] and s in arms["bf16"] for p in arms["tail_w4"][s] if p in arms["bf16"][s]]
            if diff:
                print(f"  tail_w4 rollouts {label}: {mean_interval(diff)}, {len(diff)} problems")

    start = {r["row_index"]: r for r in read(args.experiment / "eval" / "start" / "step0.jsonl")}
    for arm in ARMS:
        end = {r["row_index"]: r for r in read(args.experiment / "eval" / arm / f"seed{args.seed}" / f"step{args.steps}.jsonl")}
        if not end or set(end) != set(start):
            continue
        cut = lambda r: r["finish_reason"] == "length"  # noqa: E731
        both = [i for i in start if not cut(start[i]) and not cut(end[i])]
        new = [i for i in start if cut(end[i]) and not cut(start[i])]
        gone = [i for i in start if cut(start[i]) and not cut(end[i])]
        print(f"\ngreedy evaluation, {arm} against the start")
        print(f"  finished both times: {len(both)} questions, change {mean_interval([end[i]['reward'] - start[i]['reward'] for i in both])}")
        print(f"  finished only before training: {len(new)}, of which right then {sum(start[i]['reward'] for i in new):.0f}")
        print(f"  finished only after training: {len(gone)}, of which right now {sum(end[i]['reward'] for i in gone):.0f}")
        print(f"  unfinished both times: {sum(cut(start[i]) and cut(end[i]) for i in start)}")


if __name__ == "__main__":
    main()
