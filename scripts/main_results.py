#!/usr/bin/env python3
"""Numbers and the three-panel figure of the main run: BF16 vs Tail-W4 vs INT4 rollouts, from measured files only.

    python scripts/main_results.py EXPERIMENT_DIR --out OUT_DIR [--heatmap-hours H] [--timing-only]

EXPERIMENT_DIR is experiments/<name> (runs/, eval/, calib/, .done/). Writes OUT_DIR/results.json, prints the tables, and
writes OUT_DIR/main_figure.pdf and .png once every arm has all steps and its step-100 evaluation.
--timing-only leaves out rewards and accuracy: use it until the machine for the main result is chosen.
--heatmap-hours: heatmap time when calib/heatmap was copied from another experiment (its marker holds only the last rerun).

Step time is timing_s/step without checkpoint saving. GPU-hours of Tail-W4 also count its preparation (heatmap,
calibration rollouts, slope probe, policy). Steps 1-32 use the prompts of the calibration, so the speedup of the steps
after them is printed separately. Intervals of the accuracy resample questions: they say nothing about training noise.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from pathlib import Path

ARMS = {"bf16": "BF16", "tail_w4": "Tail-W4", "uniform_w4": "INT4 rollouts"}
COLORS = {"bf16": "#257de0", "tail_w4": "#f47230", "uniform_w4": "#00b894"}
INK, INK2, HAIR = "#191919", "#666666", "#e7e7e7"
CALIBRATION_STEPS = 32


def read(path: Path) -> list[dict]:
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").split("\n"):  # splitlines() also cuts at characters inside answers
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:  # the last line may still be being written
                pass
    return rows


def steps_of(run: Path) -> dict[int, dict]:
    """step -> metrics. A step logged twice (trained again after a resume) counts once, with its last row."""
    files = sorted((run / "metrics").glob("*/*.jsonl"))
    if len(files) > 1:
        raise SystemExit(f"{run}: more than one metrics file: {[str(f) for f in files]}")
    return {r["step"]: r["data"] for f in files for r in read(f) if "timing_s/step" in r.get("data", {})}


def seconds(row: dict) -> float:
    return row["timing_s/step"] - row.get("timing_s/save_checkpoint", 0.0)


def tail_share(run: Path) -> dict:
    """Which part of Tail-W4's answer tokens was written in W4, and where rollouts switched."""
    traces = sorted((run / "traces").glob("request_lifetimes_*.jsonl"))
    finish = {r["request_id"]: r["generation_tokens"] for t in traces for r in read(t)
              if r.get("event") == "finish" and "generation_tokens" in r}
    w4 = unresolved = 0
    points = []
    for cohort in read(run / "switch_observations.jsonl"):
        if cohort.get("event") != "switch_cohort":
            continue
        points.append(cohort["trigger"]["applied_response_tokens"])
        for request in cohort["requests"]:
            rid = request["request_id"]
            if rid not in finish:  # the engine appends "-<8 hex>" to the trace's id
                rid = rid.rpartition("-")[0]
            if rid in finish:
                w4 += max(finish[rid] - request["entry_output_tokens"], 0)
            else:
                unresolved += 1
    return {"w4_token_share": w4 / max(sum(finish.values()), 1), "switched_rollouts": len(points),
            "median_switch": statistics.median(points) if points else None, "unresolved_requests": unresolved}


def wilson(successes: int, count: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% interval, the same formula as the evaluator's."""
    p, d = successes / count, 1 + z * z / count
    center, radius = (p + z * z / (2 * count)) / d, z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / d
    return center - radius, center + radius


def paired(a: dict[tuple, float], b: dict[tuple, float]) -> dict:
    """Accuracy of a minus accuracy of b on the same questions, with a 95% interval over questions."""
    if set(a) != set(b):
        raise SystemExit(f"evaluations cover different questions: {len(set(a) ^ set(b))} do not match")
    diff = [a[k] - b[k] for k in a]
    rng = random.Random(0)
    boot = sorted(statistics.fmean(rng.choices(diff, k=len(diff))) for _ in range(5000))
    return {"difference": statistics.fmean(diff), "low": boot[124], "high": boot[4874],
            "only_first_right": sum(d > 0 for d in diff), "only_second_right": sum(d < 0 for d in diff)}


def boot_text(interval: list[float]) -> str:
    return f"{interval[0]:.3f}-{interval[1]:.3f}"


def figure(result: dict, steps: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "axes.edgecolor": HAIR, "text.color": INK,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 8.5,
                         "axes.titlelocation": "left", "axes.axisbelow": True, "hatch.linewidth": 0.6})
    fig, (left, mid, right) = plt.subplots(1, 3, figsize=(7.2, 2.3), width_ratios=[1.15, 0.9, 1.35], layout="constrained")
    names = list(ARMS)
    ys = range(len(names) - 1, -1, -1)
    for y, arm in zip(ys, names):
        r = result["arms"][arm]
        length, share = r["mean_answer_tokens"], r["w4_token_share"]
        bf16 = length * (1 - share)
        if bf16:
            left.barh(y, bf16, 0.42, color=INK2, edgecolor="white", linewidth=1)
        if share:
            left.barh(y, length - bf16, 0.42, left=bf16, color="#d9d9d9", hatch="////", edgecolor="white", linewidth=1)
        left.text(length, y, f" {length:,.0f}", va="center", color=INK)
    left.set(yticks=list(ys), yticklabels=[ARMS[a] for a in names], xlabel="mean answer length (tokens)", title="(a) Rollout precision")
    left.set_xlim(0, 1.25 * max(result["arms"][a]["mean_answer_tokens"] for a in names))
    left.set_ylim(-0.5, len(names) - 0.1)
    from matplotlib.patches import Patch
    left.legend(handles=[Patch(color=INK2, label="BF16"), Patch(facecolor="#d9d9d9", hatch="////", edgecolor="white", label="INT4")],
                ncol=2, frameon=False, loc="upper right", borderaxespad=0, handlelength=1.4, columnspacing=1)

    start = result["start_accuracy"]
    for x, arm in enumerate(names):
        e = result["arms"][arm]["accuracy"]
        mid.errorbar(x, 100 * e["accuracy"], yerr=[[100 * (e["accuracy"] - e["low"])], [100 * (e["high"] - e["accuracy"])]],
                     fmt="o", ms=6, color=COLORS[arm], elinewidth=1.5, capsize=3)
        mid.text(x + 0.16, 100 * e["accuracy"], f"{100 * e['accuracy']:.1f}", va="center", color=INK)
    mid.axhline(100 * start["accuracy"], color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=1)
    low, high = mid.get_ylim()
    low -= 0.16 * (high - low)  # free strip below the error bars, so the label crosses none of them
    mid.set_ylim(low, high)
    mid.text(0.5, 0.02, f"- - before training {100 * start['accuracy']:.1f}", transform=mid.transAxes, ha="center", va="bottom", color=INK2, fontsize=7)
    mid.set(xticks=range(len(names)), xticklabels=[ARMS[a].replace(" ", "\n") for a in names], xlim=(-0.5, len(names) - 0.35),
            ylabel="held-out accuracy (%)", title="(b) After 100 steps")

    window = 10
    for arm in names:
        rows = [steps[arm][s] for s in sorted(steps[arm])]
        hours, at = [], result["arms"][arm]["preparation_hours"]
        for row in rows:
            at += seconds(row) / 3600
            hours.append(at)
        reward = [row["critic/rewards/mean"] for row in rows]
        smooth = [statistics.fmean(reward[max(0, i - window + 1): i + 1]) for i in range(len(reward))]
        right.plot(hours[window - 1:], smooth[window - 1:], color=COLORS[arm], lw=1.8, solid_capstyle="round", label=ARMS[arm])
        right.plot(hours[-1], smooth[-1], "o", ms=5, color=COLORS[arm], mec="white", mew=1)
    right.set(xlabel="GPU-hours, preparation included", ylabel=f"training reward ({window}-step mean)", title="(c) Reward over training cost")
    right.set_xlim(left=0)
    low, high = right.get_ylim()
    right.set_ylim(low, high + 0.35 * (high - low))  # room for the legend above the curves
    right.legend(frameon=False, handlelength=1.4, loc="upper left")
    for ax in (mid, right):
        ax.grid(axis="y", color=HAIR, lw=0.7)
    left.grid(axis="x", color=HAIR, lw=0.7)
    for ax in (left, mid, right):
        ax.tick_params(length=0)
    fig.savefig(out / "main_figure.pdf")
    fig.savefig(out / "main_figure.png", dpi=300)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--questions", type=int, default=1024, help="size of the held-out evaluation")
    ap.add_argument("--first-step", type=int, default=1, help="also print the speedup from this step on (9: the paper's Table 1)")
    ap.add_argument("--heatmap-hours", type=float)
    ap.add_argument("--timing-only", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    prep = {}
    for marker in sorted((args.experiment / ".done").glob("calibrate__*.done")):
        prep[marker.stem.removeprefix("calibrate__")] = json.loads(marker.read_text())["seconds"] / 3600
    if args.heatmap_hours is not None:
        prep["heatmap"] = args.heatmap_hours

    steps = {arm: steps_of(args.experiment / "runs" / arm / f"seed{args.seed}") for arm in ARMS}
    steps = {arm: {s: r for s, r in rows.items() if 1 <= s <= args.steps} for arm, rows in steps.items() if rows}
    result: dict = {"experiment": args.experiment.name, "preparation_hours": prep, "arms": {}}
    print("preparation, GPU-hours: " + ", ".join(f"{k} {v:.2f}" for k, v in prep.items()) + f"; total {sum(prep.values()):.2f}")
    print("\narm            steps  s/step  rollout  training  tokens/answer  W4 tokens  GPU-hours (with preparation)")
    for arm, rows in steps.items():
        missing = sorted(set(range(1, max(rows) + 1)) - set(rows))
        if missing:
            print(f"warning: {arm} lacks steps {missing}")
        mean = lambda key: statistics.fmean(r[key] for r in rows.values())  # noqa: E731
        train = statistics.fmean(seconds(r) - r["timing_s/gen"] for r in rows.values())
        info = {"steps": len(rows), "missing_steps": missing, "step_seconds": statistics.fmean(map(seconds, rows.values())),
                "rollout_seconds": mean("timing_s/gen"), "other_seconds": train, "mean_answer_tokens": mean("response_length/mean"),
                "w4_token_share": {"bf16": 0.0, "uniform_w4": 1.0}.get(arm),
                "preparation_hours": sum(prep.values()) if arm == "tail_w4" else 0.0,
                "training_hours": sum(map(seconds, rows.values())) / 3600}
        if arm == "tail_w4":
            info.update(tail_share(args.experiment / "runs" / arm / f"seed{args.seed}"))
        result["arms"][arm] = info
        print(f"{ARMS[arm]:14} {len(rows):5}  {info['step_seconds']:6.0f}  {info['rollout_seconds']:7.0f}  {train:8.0f}  "
              f"{info['mean_answer_tokens']:13.0f}  {info['w4_token_share']:9.1%}  "
              f"{info['training_hours']:9.2f} ({info['training_hours'] + info['preparation_hours']:.2f})")
    if "tail_w4" in steps:
        t = result["arms"]["tail_w4"]
        print(f"Tail-W4 switched in {t['switched_rollouts']} rollouts, median at {t['median_switch']} tokens"
              + (f"; {t['unresolved_requests']} switched requests not found in the trace" if t["unresolved_requests"] else ""))

    windows = [("all steps", 1), (f"steps {CALIBRATION_STEPS + 1}+", CALIBRATION_STEPS + 1)]
    if args.first_step > 1:
        windows.append((f"steps {args.first_step}+", args.first_step))
    result["speedup"] = {}
    rng = random.Random(0)
    for base, arm in (("bf16", "tail_w4"), ("bf16", "uniform_w4"), ("uniform_w4", "tail_w4")):
        if base not in steps or arm not in steps:
            continue
        print(f"\nspeedup of {ARMS[arm]} over {ARMS[base]}, same steps in both arms (95% interval over steps)")
        for label, low in windows:
            both = [s for s in steps[arm] if s in steps[base] and s >= low]
            if not both:
                continue
            entry = {"steps": len(both)}
            for name, f in (("step", seconds), ("rollout", lambda r: r["timing_s/gen"])):
                pairs = [(f(steps[base][s]), f(steps[arm][s])) for s in both]
                ratio = lambda ps: sum(a for a, _ in ps) / sum(b for _, b in ps)  # noqa: E731
                boot = sorted(ratio(rng.choices(pairs, k=len(pairs))) for _ in range(5000))
                entry[name], entry[f"{name}_interval"] = ratio(pairs), [boot[124], boot[4874]]
            tokens = [sum(steps[a][s]["response_length/mean"] for s in both) for a in (arm, base)]
            entry["tokens"] = tokens[0] / tokens[1]
            result["speedup"].setdefault(arm if base == "bf16" else f"{arm} over {base}", {})[label] = entry
            print(f"  {label:10} ({len(both)} steps): step {entry['step']:.3f} ({boot_text(entry['step_interval'])}), "
                  f"rollout {entry['rollout']:.3f} ({boot_text(entry['rollout_interval'])}), tokens {entry['tokens'] - 1:+.1%}")

    if "all steps" in result["speedup"].get("tail_w4", {}):
        both = [s for s in steps["tail_w4"] if s in steps["bf16"]]
        saved = statistics.fmean(seconds(steps["bf16"][s]) - seconds(steps["tail_w4"][s]) for s in both)
        result["break_even_steps"] = sum(prep.values()) * 3600 / saved if saved > 0 else None
        print(f"Tail-W4 saves {saved:.0f} s per step; its preparation is paid back after "
              + (f"{result['break_even_steps']:.0f} steps" if saved > 0 else "no number of steps"))

    if not args.timing_only:
        answers = {}
        for arm in ("start", *ARMS):
            path = args.experiment / "eval" / arm / ("step0" if arm == "start" else f"seed{args.seed}/step{args.steps}")
            # The driver's done marker overwrites the evaluator's <step>.summary.json, so its accuracy is recomputed from the
            # answers. The marker appears only after the evaluation finished.
            if not path.with_suffix(".summary.json").exists():
                continue
            rows = read(path.with_suffix(".jsonl"))
            answers[arm] = {(r["row_index"], r["source_index"]): r["reward"] for r in rows}
            if not len(rows) == len(answers[arm]) == args.questions:
                raise SystemExit(f"{path}.jsonl: {len(rows)} rows, {len(answers[arm])} different questions, expected {args.questions}")
            right = sum(r["reward"] for r in rows)
            if any(r["reward"] not in (0, 1) for r in rows):
                raise SystemExit(f"{path}.jsonl has rewards other than 0 and 1")
            low, high = wilson(int(right), len(rows))
            entry = {"accuracy": right / len(rows), "right": int(right), "low": low, "high": high, "questions": len(rows),
                     "mean_answer_tokens": statistics.fmean(r["response_tokens"] for r in rows),
                     "unfinished": sum(r["finish_reason"] == "length" for r in rows)}
            if arm == "start":
                result["start_accuracy"] = entry
            elif arm in result["arms"]:
                result["arms"][arm]["accuracy"] = entry
            print(f"\n{'before training' if arm == 'start' else ARMS[arm]}: accuracy {entry['accuracy']:.4f} "
                  f"({entry['low']:.4f}-{entry['high']:.4f}), {entry['right']} of {entry['questions']} questions, "
                  f"{entry['mean_answer_tokens']:.0f} tokens per answer, {entry['unfinished']} unfinished", end="")
        print()
        result["paired"] = {}
        for a, b in (("tail_w4", "bf16"), ("uniform_w4", "bf16"), ("tail_w4", "uniform_w4"), *((x, "start") for x in ARMS)):
            if a in answers and b in answers:
                p = result["paired"][f"{a} - {b}"] = paired(answers[a], answers[b])
                print(f"{a} - {b}: {p['difference']:+.4f} (95% interval {p['low']:+.4f} to {p['high']:+.4f}); right only in the "
                      f"first {p['only_first_right']}, only in the second {p['only_second_right']}")
    (args.out / "results.json").write_text(json.dumps(result, indent=2) + "\n")

    complete = set(steps) == set(ARMS) and all(len(r) == args.steps for r in steps.values())
    if args.timing_only or not complete or "start_accuracy" not in result or any("accuracy" not in a for a in result["arms"].values()):
        print("\nno figure: it needs all steps and the final evaluation of every arm")
    else:
        figure(result, steps, args.out)
        print(f"\nwrote {args.out}/main_figure.pdf")


if __name__ == "__main__":
    main()
