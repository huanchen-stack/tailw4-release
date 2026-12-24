#!/usr/bin/env python3
"""How much can Tail-W4 save, before any arm trains? Predicted from answer lengths and the measured heatmap (CPU only).

Replays BF16 rollouts of 32 answers token by token, using the heatmap's time per token for the number of answers still
running, and switches them to W4 at different points. Prints, per switch point, the rollout speedup and the share of BF16
rollout time that lies after the switch. With --policy it also replays the policy the scheduler would start from.

    $PY scripts/policy_check.py --heatmap HEATMAP.json --lengths ANSWERS_OR_TRACE.jsonl
        [--w4-cont-trace TRACE] [--policy policy_static.json] [--slope downstream_slope.json]

--lengths takes setup_probe answers.jsonl or a request-lifetime trace. W4 answers tend to run longer: --w4-cont-trace
measures by how much (tokens after the cut, W4 over BF16; --lengths must then be the calibration's BF16 trace); without it the table shows 0% and 20% as examples.
With --slope it also prints the speedup of rollout plus training: training costs `slope` seconds per answer token, so
longer W4 answers make it slower. The replay is an estimate: it ignores prefill, the switch itself and fixed per-step work.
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


def inflation(bf16_trace: Path, cont: Path, cap: int) -> dict[int, tuple[float, float, float, int, int]]:
    """cut -> tokens after the cut under W4 / under BF16 for the same answers (ratio, 90% interval), answers, how many hit the cap.

    The interval resamples prompts, since answers to one prompt have related lengths.
    """
    from verl.experimental.precision_scheduler import tail_w4_calibration as tw
    from verl.experimental.precision_scheduler.traces import read_jsonl

    bf16 = {r["trace_request_id"]: r["length"] for r in tw.unique_trace_ids(tw.bf16_requests(bf16_trace, cap=cap))}
    by_cut: dict[int, dict[str, list[tuple[int, int]]]] = {}
    for row in read_jsonl(cont):
        if row.get("event") == "finish" and "generation_tokens" in row:
            tid, cut = tw.split_request_id(str(row["request_id"]))
            pair = (min(row["generation_tokens"], cap - cut), bf16[tid] - cut)
            by_cut.setdefault(cut, {}).setdefault(tid.split("_")[0], []).append(pair)
    rng = random.Random(0)

    def ratio(groups) -> float:
        pairs = [p for g in groups for p in g]
        return sum(w for w, _ in pairs) / max(sum(b for _, b in pairs), 1)

    out = {}
    for cut, prompts in sorted(by_cut.items()):
        groups = list(prompts.values())
        boot = sorted(ratio(rng.choices(groups, k=len(groups))) for _ in range(1000))
        w4 = [w for g in groups for w, _ in g]
        out[cut] = (ratio(groups), boot[50], boot[949], len(w4), sum(w >= cap - cut for w in w4))
    return out


def replay(tpot, rollout, cap: int, switch, factor: float) -> tuple[float, int, int | None]:
    """Seconds of one rollout, answer tokens, and the switch point. ``switch(frontier, live, prompt)`` -> bool."""
    remaining = [n for _, n in rollout]
    prompt = statistics.mean(p for p, _ in rollout)
    total = 0.0
    switched = None
    at = 0
    while any(n > at for n in remaining):
        live = sum(n > at for n in remaining)
        if switched is None and at and switch(at, live, prompt):
            switched = at
            remaining = [n if n <= at else min(cap, at + round((n - at) * factor)) for n in remaining]
        # finish times inside the bin change the live count, so split the bin there
        end = min([n for n in remaining if n > at] + [(at // STEP + 1) * STEP])
        total += (end - at) * tpot.get("bf16" if switched is None else "w4", prompt + at, live) / 1000
        at = end
    return total, sum(remaining), switched


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--heatmap", type=Path, required=True)
    ap.add_argument("--lengths", type=Path, required=True)
    ap.add_argument("--w4-cont-trace", type=Path)
    ap.add_argument("--policy", type=Path)
    ap.add_argument("--slope", type=Path, help="calib/downstream_slope.json: training seconds per answer token")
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
        measured = inflation(args.lengths, args.w4_cont_trace, args.cap)
        for cut, (ratio, low, high, count, capped) in measured.items():
            print(f"cut {cut}: W4 writes {ratio:.2f}x the BF16 tokens after it (90% interval {low:.2f}-{high:.2f}, "
                  f"{count} answers, {capped} at the cap)")
    never = lambda *_: False  # noqa: E731
    base = [replay(tpot, r, args.cap, never, 1.0)[0] for r in rollouts]
    slope = json.loads(args.slope.read_text())["inline_slope_seconds_per_token"] if args.slope else 0.0
    base_step = sum(base) + slope * sum(n for r in rollouts for _, n in r)
    print(f"BF16 rollout: {statistics.mean(base):.0f} s" + (f", training: {(base_step - sum(base)) / len(base):.0f} s" if slope else "") + "\n")

    def speedup(runs) -> str:
        """Rollout speedup and, with --slope, the speedup of rollout plus training."""
        seconds, tokens = sum(run[0] for run in runs), sum(run[1] for run in runs)
        return f"{sum(base) / seconds:.3f}" + (f" / {base_step / (seconds + slope * tokens):.3f}" if slope else "")

    def factor_at(cut: int) -> float:
        below = [c for c in measured if c <= cut]
        return measured[max(below) if below else min(measured)][0]

    names = ["measured"] if args.w4_cont_trace else list(factors)
    print("switch at  running  BF16 time after it  " + "  ".join(f"speedup, {n}".rjust(20) for n in names)
          + ("   (rollout / rollout + training)" if slope else ""))
    for cut in [250, 500, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 10000, 12000, 16000, 20000]:
        if cut >= args.cap:
            continue
        tail = statistics.mean(total - replay_prefix(tpot, r, cut) for total, r in zip(base, rollouts))
        running = statistics.mean(sum(n > cut for _, n in r) for r in rollouts)
        cells = []
        for name in names:
            factor = factor_at(cut) if name == "measured" else factors[name]
            new = [replay(tpot, r, args.cap, lambda f, *_, c=cut: f >= c, factor) for r in rollouts]
            cells.append(speedup(new).rjust(20))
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
                new.append(replay(tpot, r, args.cap, switch, factor))
                points.append(at)
                share.append(0.0 if at is None else 1 - replay_prefix(tpot, r, at) / bf16)
            hit = sorted(p for p in points if p is not None)
            print(f"\npolicy, {name}: speedup {speedup(new)}, BF16 time after the switch {statistics.mean(share):.1%}, "
                  f"switches in {len(hit)}/{len(points)} rollouts" + (f", at {hit[0]}..{hit[-1]} (median {hit[len(hit) // 2]})" if hit else ""))
        print(f"earliest switch the policy may choose: {policy['offline_cost_model'].get('min_switch_frontier')}")


def replay_prefix(tpot, rollout, cut: int) -> float:
    """BF16 seconds up to ``cut``."""
    return replay(tpot, [(p, min(n, cut)) for p, n in rollout], cut, lambda *_: False, 1.0)[0]


if __name__ == "__main__":
    main()
