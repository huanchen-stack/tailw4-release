#!/usr/bin/env python3
"""What would the step speedups be if training took Megatron's time? A projection, not a measurement.

    python scripts/engine_projection.py EXPERIMENT_DIR --steps 100 --out OUT_DIR

Keeps each arm's measured rollout times and token counts and replaces only the time outside rollout. Megatron numbers are the
old paper's, Qwen3.5-4B on one A100-80GB: the fit 0.494 s per 1,000 response tokens + 4.6 s (section A.6, without the
reference pass; its batch size is not given) and 93.4 s against 51.7 s with FSDP (Table 4). That ratio is applied once to all
time outside rollout and once only to the part that grows with tokens, since fixed work may not depend on the engine. Also fits this run's own time outside rollout against its
tokens, and draws both lines. Writes OUT_DIR/training_time.{pdf,png}.
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

from main_results import ARMS, COLORS, HAIR, INK, INK2, seconds, steps_of

SLOPE, INTERCEPT = 0.494, 4.6  # s per 1,000 response tokens, s
RATIO = 93.4 / 51.7
ANSWERS = 32  # per step


def fit(points: list[tuple[float, float]]) -> tuple[float, float, float]:
    """slope, intercept, r2"""
    mx, my = (statistics.fmean(p[i] for p in points) for i in (0, 1))
    slope = sum((x - mx) * (y - my) for x, y in points) / sum((x - mx) ** 2 for x, _ in points)
    icpt = my - slope * mx
    return slope, icpt, 1 - sum((y - icpt - slope * x) ** 2 for x, y in points) / sum((y - my) ** 2 for _, y in points)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", type=Path)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    data = {}  # arm -> (rollout s, thousand response tokens, other s) per step
    for arm in ARMS:
        rows = steps_of(args.experiment / "runs" / arm / f"seed{args.seed}")
        if set(rows) != set(range(1, args.steps + 1)):
            raise SystemExit(f"{arm}: {len(rows)} steps, expected 1-{args.steps}")
        data[arm] = [(r["timing_s/gen"], ANSWERS * r["response_length/mean"] / 1000, seconds(r) - r["timing_s/gen"]) for r in rows.values()]
    points = [(k, t) for rows in data.values() for _, k, t in rows]
    slope, icpt, r2 = fit(points)
    print(f"time outside rollout, this run, {len(points)} steps: {slope:.3f} s per 1,000 response tokens + {icpt:.1f} s, r2 {r2:.3f}")
    for arm, rows in data.items():
        print(f"  {arm:11} rollout {statistics.fmean(r[0] for r in rows):.0f} s, {statistics.fmean(r[1] for r in rows):.1f}k tokens per step, "
              f"outside rollout {statistics.fmean(r[2] for r in rows):.0f} s, alone: slope %.3f, intercept %.1f, r2 %.3f" % fit([(k, t) for _, k, t in rows]))
    models = {"measured": lambda k, t: t,
              "old Megatron fit": lambda k, t: INTERCEPT + SLOPE * k,
              f"measured x {RATIO:.2f}": lambda k, t: RATIO * t,
              f"token part x {RATIO:.2f}": lambda k, t: t + (RATIO - 1) * slope * k}
    print("\nstep speedup (only the first row is measured)")
    for name, model in models.items():
        total = {arm: sum(g + model(k, t) for g, k, t in rows) for arm, rows in data.items()}
        other = statistics.fmean(model(k, t) for _, k, t in data["bf16"])
        print(f"  {name:24} BF16 outside rollout {other:4.0f} s: Tail-W4 over BF16 {total['bf16'] / total['tail_w4']:.3f}, "
              f"INT4 over BF16 {total['bf16'] / total['uniform_w4']:.3f}, Tail-W4 over INT4 {total['uniform_w4'] / total['tail_w4']:.3f}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.edgecolor": HAIR, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(4.6, 3.0), layout="constrained")
    ax.grid(color=HAIR, lw=0.6)
    ax.set_axisbelow(True)
    for arm, rows in data.items():
        ax.scatter([r[1] for r in rows], [r[2] for r in rows], s=14, color=COLORS[arm], edgecolor="white", linewidth=0.4, label=f"{ARMS[arm]} (measured)")
    ends = [min(p[0] for p in points), max(p[0] for p in points)]
    ax.plot(ends, [icpt + slope * x for x in ends], color=INK, lw=1.6, label=f"FSDP2 fit: {slope:.2f} s per 1k tokens + {icpt:.0f} s\n(4B, A100 40GB, batch 32, r2 {r2:.2f})")
    ax.plot(ends, [INTERCEPT + SLOPE * x for x in ends], color=INK2, lw=1.6, ls="--", label=f"old Megatron fit: {SLOPE:.2f} s per 1k tokens + {INTERCEPT:.0f} s\n(4B, A100 80GB, batch not given, no reference pass)")
    ax.set(xlabel="response tokens per step (thousands)", ylabel="time outside rollout (s)")
    ax.set_ylim(bottom=0)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=7, loc="outside upper left", ncol=2)
    args.out.mkdir(parents=True, exist_ok=True)
    for kind in ("pdf", "png"):
        fig.savefig(args.out / f"training_time.{kind}", dpi=300)


if __name__ == "__main__":
    main()
