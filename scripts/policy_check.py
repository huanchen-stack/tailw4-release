#!/usr/bin/env python3
"""How much can Tail-W4 save, before any arm trains? Predicted from answer lengths and the measured heatmap (CPU only).

Replays BF16 rollouts of 32 answers token by token, using the heatmap's time per token for the number of answers still
running, and switches them to W4 at different points. Prints, per switch point, the rollout speedup and the share of BF16
rollout time that lies after the switch. With --policy it also replays the policy the scheduler would start from.

    $PY scripts/policy_check.py --heatmap HEATMAP.json --lengths ANSWERS_OR_TRACE.jsonl
        [--w4-cont-trace TRACE] [--policy policy_static.json]

--lengths takes setup_probe answers.jsonl or a request-lifetime trace. W4 answers tend to run longer: --w4-cont-trace
measures by how much (tokens after the cut, W4 over BF16); without it the table shows 0% and 20% as examples.
The replay is an estimate: it ignores prefill, the switch itself and downstream training time.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(os.environ.get("TAILW4_VERL", ROOT / "third_party" / "verl")).resolve()))
STEP = 250


def read_lengths(path: Path, cap: int) -> list[tuple[int, int]]:
    """(prompt tokens, answer tokens) in file order."""
    from verl.experimental.precision_scheduler.traces import read_jsonl

    rows = read_jsonl(path)
    if "response_tokens" in rows[0]:
        return [(150, min(r["response_tokens"], cap)) for r in rows]  # setup_probe does not store prompt lengths
    finish = {r["request_id"]: r["generation_tokens"] for r in rows if r.get("event") == "finish"}
    return [(r["prompt_tokens"], min(finish[r["request_id"]], cap)) for r in rows
            if r.get("event") == "start" and r["request_id"] in finish]


def inflation(cont: Path, lengths: list[tuple[int, int]], cap: int) -> dict[int, tuple[float, int]]:
    """cut -> (tokens after the cut under W4 / under BF16, for the same requests; how many of them hit the cap)."""
    from verl.experimental.precision_scheduler.traces import continuation_lengths

    by_cut: dict[int, list[int]] = {}
    for cut, final in continuation_lengths(cont, cap=cap):
        by_cut.setdefault(cut, []).append(final)
    out = {}
    for cut, finals in sorted(by_cut.items()):
        bf16 = [n for _, n in lengths if n >= cut]
        out[cut] = (statistics.mean(f - cut for f in finals) / max(statistics.mean(n - cut for n in bf16), 1.0),
                    sum(f >= cap for f in finals))
    return out


def replay(tpot, rollout, cap: int, switch, factor: float) -> tuple[float, float, int | None]:
    """Seconds of one rollout, seconds after the switch, and the switch point. ``switch(frontier, live, prompt)`` -> bool."""
    remaining = [n for _, n in rollout]
    prompt = statistics.mean(p for p, _ in rollout)
    total = after = 0.0
    switched = None
    at = 0
    while any(n > at for n in remaining):
        live = sum(n > at for n in remaining)
        if switched is None and at and switch(at, live, prompt):
            switched = at
            remaining = [n if n <= at else min(cap, at + round((n - at) * factor)) for n in remaining]
        # finish times inside the bin change the live count, so split the bin there
        end = min([n for n in remaining if n > at] + [(at // STEP + 1) * STEP])
        seconds = (end - at) * tpot.get("bf16" if switched is None else "w4", prompt + at, live) / 1000
        total += seconds
        after += seconds if switched is not None else 0.0
        at = end
    return total, after, switched


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--heatmap", type=Path, required=True)
    ap.add_argument("--lengths", type=Path, required=True)
    ap.add_argument("--w4-cont-trace", type=Path)
    ap.add_argument("--policy", type=Path)
    ap.add_argument("--cap", type=int, default=24576)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--rollouts", type=int, default=64, help="random groups of --batch answers to replay")
    args = ap.parse_args()
    from verl.experimental.precision_scheduler.tpot_grid import TpotGrid

    tpot = TpotGrid.from_heatmap_json(args.heatmap)
    lengths = read_lengths(args.lengths, args.cap)
    rng = random.Random(0)
    rollouts = [[rng.choice(lengths) for _ in range(args.batch)] for _ in range(args.rollouts)]
    ordered = sorted(n for _, n in lengths)
    print(f"{len(lengths)} answers, median {ordered[len(ordered) // 2]}, at cap {sum(n >= args.cap for n in ordered) / len(ordered):.1%}")

    factors = {"0% longer": 1.0, "20% longer": 1.2}
    if args.w4_cont_trace:
        measured = inflation(args.w4_cont_trace, lengths, args.cap)
        for cut, (ratio, capped) in measured.items():
            print(f"cut {cut}: W4 writes {ratio:.2f}x the BF16 tokens after it ({capped} at the cap)")
    never = lambda *_: False  # noqa: E731
    base = [replay(tpot, r, args.cap, never, 1.0)[0] for r in rollouts]
    print(f"BF16 rollout: {statistics.mean(base):.0f} s\n")

    def factor_at(cut: int) -> float:
        below = [c for c in measured if c <= cut]
        return measured[max(below) if below else min(measured)][0]

    names = ["measured"] if args.w4_cont_trace else list(factors)
    print("switch at  running  BF16 time after it  " + "  ".join(f"speedup, {n}" for n in names))
    for cut in [250, 500, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 10000, 12000, 16000, 20000]:
        if cut >= args.cap:
            continue
        tail = statistics.mean(total - replay_prefix(tpot, r, cut) for total, r in zip(base, rollouts))
        running = statistics.mean(sum(n > cut for _, n in r) for r in rollouts)
        cells = []
        for name in names:
            factor = factor_at(cut) if name == "measured" else factors[name]
            new = [replay(tpot, r, args.cap, lambda f, *_, c=cut: f >= c, factor)[0] for r in rollouts]
            cells.append(f"{sum(base) / sum(new):.3f}".rjust(len(f"speedup, {name}")))
        print(f"{cut:9}  {running:7.1f}  {tail / statistics.mean(base):18.1%}  " + "  ".join(cells))

    if args.policy:
        policy = json.loads(args.policy.read_text())
        table = policy["lookup_table"]
        values, start, step = table["committed_frontiers"], table["frontier_start"], table["frontier_step"]
        prompts, lives = table["prompt_bucket_count"], table["live_batch_count"]

        def switch(frontier: int, live: int, prompt: float) -> bool:
            if (frontier - start) % step or not 0 <= (frontier - start) // step < table["frontier_count"]:
                return False
            bucket = min(prompts - 1, math.ceil((prompt - table["prompt_bucket_start"]) / table["prompt_bucket_step"]))
            committed = values[((frontier - start) // step * prompts + bucket) * lives + min(live, lives) - 1]
            return 0 < committed <= frontier

        for name in names:
            new, points, share = [], [], []
            for r, bf16 in zip(rollouts, base):
                _, _, at = replay(tpot, r, args.cap, switch, 1.0)
                factor = 1.0 if at is None else factor_at(at) if name == "measured" else factors[name]
                total, _, _ = replay(tpot, r, args.cap, switch, factor)
                new.append(total)
                points.append(at)
                share.append(0.0 if at is None else 1 - replay_prefix(tpot, r, at) / bf16)
            hit = sorted(p for p in points if p is not None)
            print(f"\npolicy, {name}: speedup {sum(base) / sum(new):.3f}, BF16 time after the switch {statistics.mean(share):.1%}, "
                  f"switches in {len(hit)}/{len(points)} rollouts" + (f", at {hit[0]}..{hit[-1]} (median {hit[len(hit) // 2]})" if hit else ""))
        print(f"earliest switch the policy may choose: {policy['offline_cost_model'].get('min_switch_frontier')}")


def replay_prefix(tpot, rollout, cut: int) -> float:
    """BF16 seconds up to ``cut``."""
    return replay(tpot, [(p, min(n, cut)) for p, n in rollout], cut, lambda *_: False, 1.0)[0]


if __name__ == "__main__":
    main()
