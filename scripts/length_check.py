#!/usr/bin/env python3
"""Do longer answers explain an arm's higher accuracy, and what do they cost? Existing files only, CPU, standard library.

    python scripts/length_check.py --eval OUT --names bf16_1e4,tail_1e4,uniform_1e4 [--start start] [--skip-rows I,J]
    python scripts/length_check.py --runs EXPERIMENT_DIR --steps 200

--eval reads sampled_eval.py's answers. "Within L tokens" counts an answer as right only if it ended within L tokens: if an
arm leads only at large L, its extra tokens go together with its lead. This does not prove that they cause it, and
a model asked to be brief might do better than its long answers cut short. Differences are paired by question.
--runs reads the training metrics: answer length and time by block of steps. Compare times only between arms that ran
under the same load.
"""

from __future__ import annotations

import argparse
import itertools
import statistics
from pathlib import Path

from main_results import ARMS, paired, read, seconds, steps_of

LIMITS = (1000, 2000, 3000, 4000, 6000, 8000, 12000, 24576)


def evaluation(args) -> None:
    skip = {int(x) for x in args.skip_rows.split(",")} if args.skip_rows else set()
    names = args.names.split(",")
    answers: dict[str, dict[int, list[dict]]] = {}
    for name in dict.fromkeys([args.start, *names]):
        for r in read(args.eval / f"{name}.jsonl"):
            if r["row_index"] not in skip:
                answers.setdefault(name, {}).setdefault(r["row_index"], []).append(r)
    questions = set(answers[args.start])
    if any(set(a) != questions for a in answers.values()):
        raise SystemExit("the checkpoints cover different questions")

    def score(name: str, limit: int) -> dict[int, float]:
        return {q: statistics.fmean(r["reward"] * (r["tokens"] <= limit) for r in g) for q, g in answers[name].items()}

    def text(d: dict) -> str:
        return f"{d['difference']:+.4f} ({d['low']:+.4f} to {d['high']:+.4f})"

    print(f"{len(questions)} questions\ntokens per answer")
    for name, a in answers.items():
        rows = [r for g in a.values() for r in g]
        lengths = sorted(r["tokens"] for r in rows)
        at = lambda q: lengths[int(q * (len(lengths) - 1))]  # noqa: E731
        right = sum(r["reward"] for r in rows)
        print(f"  {name:12} mean {statistics.fmean(lengths):.0f}, 10/50/90/99% {at(.1)}/{at(.5)}/{at(.9)}/{at(.99)}, "
              f"right answers {statistics.fmean(r['tokens'] for r in rows if r['reward'] > 0):.0f}, "
              f"wrong {statistics.fmean(r['tokens'] for r in rows if r['reward'] <= 0):.0f}, tokens spent per right answer {sum(lengths) / right:.0f}")
    base, others = names[0], names[1:]
    tokens = {name: {q: statistics.fmean(r["tokens"] for r in g) for q, g in answers[name].items()} for name in names}
    print("\ndifference in tokens per answer, in percent of the second one's mean (95% interval)")
    for a, b in itertools.combinations(reversed(names), 2):
        d, mean = paired(tokens[a], tokens[b]), statistics.fmean(tokens[b].values())
        print(f"  {a} - {b}: {d['difference'] / mean:+.1%} ({d['low'] / mean:+.1%} to {d['high'] / mean:+.1%})")
    print(f"\naccuracy within L tokens, and the difference to {base} (95% interval)")
    for limit in LIMITS:
        s = {name: score(name, limit) for name in names}
        print(f"  L={limit:<6}" + "  ".join(f"{n} {statistics.fmean(s[n].values()):.4f}" for n in names)
              + "".join(f"\n{'':10}{n} - {base}: {text(paired(s[n], s[base]))}" for n in others))
    print(f"\nquestions grouped by right answers of {args.start}: accuracy (tokens per answer)")
    n = len(next(iter(answers[args.start].values())))
    count = {q: sum(r["reward"] > 0 for r in g) for q, g in answers[args.start].items()}
    for label, low, high in ((f"0 of {n}", 0, 0), (f"1-{n - 1} of {n}", 1, n - 1), (f"{n} of {n}", n, n)):
        group = [q for q in questions if low <= count[q] <= high]
        if group:
            cells = [f"{name} {statistics.fmean(r['reward'] for q in group for r in answers[name][q]):.3f} "
                     f"({statistics.fmean(r['tokens'] for q in group for r in answers[name][q]):.0f})" for name in names]
            print(f"  {label:9} {len(group):4} questions: " + ", ".join(cells))


def training(args) -> None:
    steps = {arm: steps_of(args.runs / "runs" / arm / f"seed{args.seed}") for arm in ARMS}
    steps = {arm: rows for arm, rows in steps.items() if rows}
    print("training rollouts: tokens per answer / rollout s / step s, by block of steps")
    for low in range(1, args.steps + 1, args.block):
        cells = []
        for arm, rows in steps.items():
            part = [rows[s] for s in range(low, low + args.block) if s in rows]
            if part:
                cells.append(f"{arm} {statistics.fmean(r['response_length/mean'] for r in part):.0f} / "
                             f"{statistics.fmean(r['timing_s/gen'] for r in part):.0f} / {statistics.fmean(map(seconds, part)):.0f}")
        print(f"  {low:3}-{low + args.block - 1:<3}  " + "   ".join(cells))
    for arm, rows in steps.items():
        print(f"  {arm}: {len(rows)} steps, {sum(map(seconds, rows.values())) / 3600:.2f} GPU-hours without checkpoint saves and preparation")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", type=Path, help="--out folder of sampled_eval.py")
    ap.add_argument("--names", help="checkpoints to compare, the first one is the reference")
    ap.add_argument("--start", default="start")
    ap.add_argument("--skip-rows")
    ap.add_argument("--runs", type=Path, help="experiment folder with runs/<arm>/seed<seed>/metrics")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--block", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.eval:
        evaluation(args)
    if args.runs:
        training(args)


if __name__ == "__main__":
    main()
