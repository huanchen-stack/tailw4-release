"""Does GRPO get a learning signal from these rollouts? Cap hits, rewards and mixed prompt groups of one run directory.

A prompt group teaches GRPO something only if its answers got different rewards. Standard library only.

usage: python reward_signal.py RUN_DIR [--cap 24576]
RUN_DIR holds rollouts/<step>.jsonl and traces/request_lifetimes_*.jsonl (runs/<arm>/seed42, calib/tail_w4/bf16).
The trace must hold each rollout once: a failed attempt left in it shifts the answer lengths.
"""

import argparse
import collections
import glob
import json
import os
import statistics


def read(path):
    with open(path) as handle:
        for line in handle:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                pass


def mean(values):
    return statistics.mean(values) if values else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--cap", type=int, default=24576)
    args = ap.parse_args()

    # trace id -> its lengths, one per rollout, in rollout order
    lengths = collections.defaultdict(list)
    for path in sorted(glob.glob(os.path.join(args.run_dir, "traces", "request_lifetimes_*.jsonl"))):
        started = {}
        rows = list(read(path))
        for row in rows:
            if row.get("event") == "finish":
                started[row["request_id"]] = row["generation_tokens"]
        for row in rows:
            if row.get("event") == "start" and row["request_id"] in started:
                lengths[row.get("trace_request_id", row["request_id"])].append(started[row["request_id"]])

    dumps = glob.glob(os.path.join(args.run_dir, "rollouts", "*.jsonl"))
    dumps = sorted(dumps, key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))
    answers, groups = [], []
    print("step  answers  mean_len  at_cap  reward  mixed_groups")
    for index, path in enumerate(dumps):
        step_answers, step_groups = [], collections.defaultdict(list)
        for row in read(path):
            tid = row["uid"].rsplit("_", 1)[0]
            seen = lengths.get(tid, [])
            step_answers.append((seen[index] if index < len(seen) else None, float(row["score"])))
            step_groups[tid.rsplit("_", 1)[0]].append(float(row["score"]))
        known = [n for n, _ in step_answers if n is not None]
        multi = [g for g in step_groups.values() if len(g) > 1]
        mixed = f"{sum(len(set(g)) > 1 for g in multi)}/{len(multi)}" if multi else "-"
        print(f"{os.path.splitext(os.path.basename(path))[0]:>4}  {len(step_answers):7}  {mean(known):8.0f}  "
              f"{mean([n >= args.cap for n in known]):6.1%}  {mean([s for _, s in step_answers]):6.3f}  {mixed}")
        answers += step_answers
        groups += multi
    known = [(n, s) for n, s in answers if n is not None]
    capped = [s for n, s in known if n >= args.cap]
    finished = [(n, s) for n, s in known if n < args.cap]
    print(f"\nall: {len(answers)} answers, mean reward {mean([s for _, s in answers]):.3f}, "
          f"at cap {len(capped)}/{len(known)} (reward {mean(capped):.3f}), "
          f"finished {len(finished)} (reward {mean([s for _, s in finished]):.3f}, mean length {mean([n for n, _ in finished]):.0f})")
    if groups:
        print(f"groups with mixed rewards: {sum(len(set(g)) > 1 for g in groups)}/{len(groups)}; "
              f"all right {sum(min(g) > 0 for g in groups)}, all wrong {sum(max(g) == 0 for g in groups)}")


if __name__ == "__main__":
    main()
