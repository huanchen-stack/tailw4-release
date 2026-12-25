#!/usr/bin/env python3
"""Is an accuracy gain in sampled_eval.py real, or did the model only learn to end its answer the way the reward wants?

    python scripts/format_check.py OUT --pair bf16_1e4:start

The reward gives 0 to an answer that ends without </answer> (unless it closed a </think>), even if it is right. This grades
every finished answer that scored 0 a second time, on its whole text and without that rule, and compares both accuracies.
If a gain shrinks a lot under the second rule, much of it is format. The second rule is only a check: it can also credit
an answer that never settled on a result. CPU only; needs the data file named in OUT/setup.json.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERL = Path(os.environ.get("TAILW4_VERL", ROOT / "third_party" / "verl")).resolve()


def mean_interval(values: list[float]) -> str:
    rng = random.Random(0)
    boot = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(5000))
    return f"{statistics.fmean(values):+.4f} (95% interval {boot[124]:+.4f} to {boot[4874]:+.4f})"


def main() -> None:
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--pair", action="append", required=True, metavar="A:B")
    args = ap.parse_args()
    sys.path.insert(0, str(VERL))
    spec = importlib.util.spec_from_file_location("ps_rewards", VERL / "examples" / "precision_scheduler" / "rewards.py")
    rewards = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rewards)
    from verl.utils.reward_score.math_verify import compute_score as verify

    setup = json.loads((args.out / "setup.json").read_text())
    golds = [str(item["ground_truth"]) for item in pd.read_parquet(setup["data"])["reward_model"]]
    pairs = [tuple(pair.split(":")) for pair in args.pair]
    strict: dict[str, dict[int, float]] = {}
    loose: dict[str, dict[int, float]] = {}
    for name in dict.fromkeys(n for pair in pairs for n in pair):
        rows = [json.loads(line) for line in (args.out / f"{name}.jsonl").read_text(encoding="utf-8").split("\n") if line.strip()]
        kinds = dict.fromkeys(("right", "wrong", "finished, not graded", "cut off"), 0)
        regained = dict.fromkeys(("wrong", "finished, not graded"), 0)
        by_question: dict[int, list[tuple[float, float]]] = {}
        for r in rows:
            if r["reward"] > 0:
                kind = "right"
            elif r["finish_reason"] == "length":
                kind = "cut off"
            else:
                kind = "wrong" if rewards.final_answer(r["answer"]) is not None else "finished, not graded"
            second = r["reward"]
            if kind in regained:
                second = float(verify(r["answer"], golds[r["row_index"]], timeout_score=0, timeout=rewards.MATH_VERIFY_TIMEOUT))
                regained[kind] += second > 0
            kinds[kind] += 1
            by_question.setdefault(r["row_index"], []).append((r["reward"], second))
        if len(by_question) != setup["questions"] or any(len(g) != setup["n"] for g in by_question.values()):
            raise SystemExit(f"{name} is incomplete")
        strict[name] = {k: statistics.fmean(a for a, _ in g) for k, g in by_question.items()}
        loose[name] = {k: statistics.fmean(b for _, b in g) for k, g in by_question.items()}
        print(f"{name}: " + ", ".join(f"{k} {n / len(rows):.1%}" for k, n in kinds.items()))
        print(f"  accuracy {statistics.fmean(strict[name].values()):.4f}, second rule {statistics.fmean(loose[name].values()):.4f}; "
              + "right under the second rule only: " + ", ".join(f"{n} {k}" for k, n in regained.items()))
    for a, b in pairs:
        for label, scores in (("reward", strict), ("second rule", loose)):
            print(f"{a} - {b}, {label}: {mean_interval([scores[a][k] - scores[b][k] for k in scores[a]])}")


if __name__ == "__main__":
    main()
