#!/usr/bin/env python3
"""Checks between the stages of second_model.sh. CPU only. Exit code 0 = passed, 3 = failed, 1 = could not be checked.

  probe    can this model learn from these problems? Answers of the untrained model (sampled_eval.py, 4 per question):
           accuracy 0.25-0.75, at least 35% of questions with different rewards, at most 10% of answers cut off, at most 10% of
           finished logic answers without a readable role
  shift    INT4 weights close enough to BF16: mean KL per token at most 0.10 (dist_shift.py analyze)
  trainer  the trainer agrees with vLLM on BF16 rollouts: rollout_corr/kl below 0.01 in every step
  policy   Tail-W4 would use INT4: at least 20% of BF16 rollout time after its switch (policy_check.py output)
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

ACCURACY, MIN_MIXED, MAX_CUT, MAX_UNREADABLE = (0.25, 0.75), 0.35, 0.10, 0.10
MAX_KL_INT4, MAX_KL_TRAINER, MIN_AFTER_SWITCH = 0.10, 0.01, 0.20


def unreadable(text: str, gold: dict) -> bool:
    import logic_rewards as logic

    answer = logic.final_answer(text)
    return answer is None or not any(logic.right(answer, {"roles": gold["roles"], "people": {name: role}})
                                     for name in gold["people"] for role in gold["roles"])


def probe(args) -> dict:
    rows = [json.loads(line) for line in args.answers.read_text(encoding="utf-8").splitlines()]
    groups: dict[int, list[float]] = {}
    for r in rows:
        groups.setdefault(r["row_index"], []).append(r["reward"])
    if len(groups) != args.questions or any(len(g) != args.n for g in groups.values()):
        raise SystemExit(f"{args.answers}: incomplete")
    tokens = sorted(r["tokens"] for r in rows)
    finished = [r for r in rows if r["finish_reason"] != "length"]
    out = {"accuracy": statistics.fmean(r["reward"] for r in rows), "mixed": sum(len(set(g)) > 1 for g in groups.values()) / len(groups),
           "all_right": sum(min(g) > 0 for g in groups.values()) / len(groups), "all_wrong": sum(max(g) == 0 for g in groups.values()) / len(groups),
           "cut_off": 1 - len(finished) / len(rows), "mean_tokens": statistics.fmean(tokens), "median_tokens": tokens[len(tokens) // 2],
           "unreadable": 0.0}
    import pandas as pd

    frame = pd.read_parquet(args.data)
    if frame["data_source"].iloc[0] == "knights_knaves":
        golds = [json.loads(g["ground_truth"]) for g in frame["reward_model"].iloc[: args.questions]]
        out["unreadable"] = sum(unreadable(r["answer"], golds[r["row_index"]]) for r in finished) / max(len(finished), 1)
    out["passed"] = (ACCURACY[0] <= out["accuracy"] <= ACCURACY[1] and out["mixed"] >= MIN_MIXED and out["cut_off"] <= MAX_CUT
                     and out["unreadable"] <= MAX_UNREADABLE)
    return out


def shift(args) -> dict:
    kl = json.loads(args.summary.read_text())["w4"]["all"]["kl"]
    return {"kl": kl, "passed": kl[0] <= MAX_KL_INT4}


def trainer(args) -> dict:
    files = sorted((args.run / "metrics").glob("*/*.jsonl"))
    rows = [json.loads(line) for f in files for line in f.read_text().splitlines()]
    kl = [r["data"]["rollout_corr/kl"] for r in rows if "rollout_corr/kl" in r.get("data", {})]
    if len(kl) < args.steps:
        raise SystemExit(f"{args.run}: {len(kl)} steps with rollout_corr/kl, need {args.steps}")
    seconds = [r["data"]["timing_s/step"] for r in rows if "timing_s/step" in r.get("data", {})]
    return {"kl": kl, "step_seconds": seconds, "passed": max(kl) < MAX_KL_TRAINER}


def policy(args) -> dict:
    found = re.findall(r"^policy, measured: .*?BF16 time after the switch ([\d.]+)%", args.output.read_text(), re.MULTILINE)
    if len(found) != 1:
        raise SystemExit(f"{args.output}: no single 'policy, measured' line")
    share = float(found[0]) / 100
    return {"after_switch": share, "passed": share >= MIN_AFTER_SWITCH}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--save", type=Path, required=True, help="write the numbers and the verdict here")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--answers", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--questions", type=int, default=64)
    p.add_argument("--n", type=int, default=4)
    p.set_defaults(func=probe)
    p = sub.add_parser("shift")
    p.add_argument("--summary", type=Path, required=True)
    p.set_defaults(func=shift)
    p = sub.add_parser("trainer")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--steps", type=int, default=2)
    p.set_defaults(func=trainer)
    p = sub.add_parser("policy")
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=policy)
    args = ap.parse_args()
    result = args.func(args)
    args.save.write_text(json.dumps(result, indent=2) + "\n")
    print(f"{args.command} {'PASSED' if result['passed'] else 'FAILED'}: {json.dumps(result)}", flush=True)
    sys.exit(0 if result["passed"] else 3)


if __name__ == "__main__":
    main()
