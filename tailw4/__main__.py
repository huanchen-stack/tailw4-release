"""tailw4: run one Tail-W4 experiment end to end from a YAML config.

    python -m tailw4 plan  configs/accuracy_qwen35_4b_gsm8k.yaml            # print every job and its exact command
    python -m tailw4 run   configs/accuracy_qwen35_4b_gsm8k.yaml --gpus 0,1,2,3
    python -m tailw4 run   configs/... --only calibrate                        # one stage (deps must be done)
    python -m tailw4 check configs/...                                          # protocol check + manifest, no GPU
    python -m tailw4 run   configs/... --set train.steps=4 --set seeds=[42]     # override any key

Re-running `run` resumes: finished jobs are skipped (markers under experiments/<name>/.done/).
The output is raw run data plus experiments/<name>/manifest.json; nothing is aggregated here.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

from . import config as cfgmod
from . import protocol
from .plan import Paths, Planner
from .runner import Runner, detect_gpus

ROOT = Path(__file__).resolve().parent.parent


def resolve_paths(args) -> Paths:
    verl = Path(os.environ.get("TAILW4_VERL", ROOT / "third_party" / "verl")).resolve()
    vllm = Path(os.environ.get("TAILW4_VLLM", ROOT / "third_party" / "vllm")).resolve()
    work = Path(args.workdir or os.environ.get("TAILW4_WORK", ROOT / "work")).resolve()
    python = os.environ.get("TAILW4_PYTHON") or (str(ROOT / ".venv" / "bin" / "python") if (ROOT / ".venv" / "bin" / "python").exists() else sys.executable)
    return Paths(root=ROOT, verl=verl, vllm=vllm, work=work, python=python)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tailw4", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("plan", "run", "check"))
    ap.add_argument("config", type=Path)
    ap.add_argument("--gpus", help="comma-separated GPU indices to use (default: all visible)")
    ap.add_argument("--workdir", help="data / experiment root (default $TAILW4_WORK or ./work)")
    ap.add_argument("--only", choices=("data", "assets", "calibrate", "train", "eval"), help="run one stage")
    ap.add_argument("--arms", help="comma-separated subset of arms (train/eval stages)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config key")
    ap.add_argument("--allow-dirty", action="store_true", help="allow uncommitted changes in the forks (recorded)")
    args = ap.parse_args(argv)

    try:
        exp = cfgmod.load(args.config, cfgmod.parse_set(args.set))
    except cfgmod.ConfigError as e:
        print(e, file=sys.stderr)
        return 2
    paths = resolve_paths(args)
    planner = Planner(exp, paths)
    jobs = planner.build()
    if args.arms:
        keep = set(args.arms.split(","))
        unknown = keep - {a.name for a in exp.arms}
        if unknown:
            print(f"unknown arms {sorted(unknown)}", file=sys.stderr)
            return 2
        drop = {f"{s}/{a.name}/" for a in exp.arms if a.name not in keep for s in ("train", "eval")}
        jobs = [j for j in jobs if not any(j.name.startswith(d) for d in drop)]
    gpus = args.gpus.split(",") if args.gpus else detect_gpus()
    out = planner.out
    run_gpu = paths.verl / "scripts" / "precision_scheduler" / "env" / "run_gpu.sh"

    if args.command == "plan":
        print(f"# experiment {exp.name} ({exp.track}), config digest {exp.digest()}, workdir {paths.work}")
        Runner(jobs, gpus, run_gpu, out / "calib" / "timing.json", dry_run=True).print_plan()
        return 0

    if args.command == "check":
        return write_manifest(exp, planner, gpus, facts=None)

    facts, errors = protocol.preflight(exp, planner, gpus, args.allow_dirty)
    if errors:
        print("preflight failed:\n  - " + "\n  - ".join(errors), file=sys.stderr)
        return 3
    out.mkdir(parents=True, exist_ok=True)
    resolved = out / "config.resolved.json"
    if resolved.exists():
        prev = json.loads(resolved.read_text())
        if prev.get("digest") != exp.digest():
            print(f"{resolved} was written by a different config (digest {prev.get('digest')} != {exp.digest()}).\n"
                  "Use a new experiment name, or delete the experiment directory to start over.", file=sys.stderr)
            return 3
    else:
        resolved.write_text(json.dumps({"digest": exp.digest(), "config": exp.to_dict(), "source": str(args.config)}, indent=2) + "\n")
        shutil.copy(args.config, out / "config.yaml")
    (out / "preflight.json").write_text(json.dumps({**facts, "time": time.time()}, indent=2) + "\n")
    if args.only:
        selected = [j for j in jobs if j.stage == args.only]
        names = {j.name for j in selected}
        by_name = {j.name: j for j in jobs}
        missing = sorted({d for j in selected for d in j.deps
                          if d not in names and not (by_name[d].done and by_name[d].done.exists())})
        if missing:
            print(f"--only {args.only}: these earlier jobs are not done yet: {missing}", file=sys.stderr)
            return 3
        for j in selected:
            j.deps = [d for d in j.deps if d in names]
        jobs = selected
    rc = Runner(jobs, gpus, run_gpu, out / "calib" / "timing.json", timeline_file=out / "timeline.jsonl").run()
    write_manifest(exp, planner, gpus, facts)
    return rc


def write_manifest(exp, planner: Planner, gpus, facts) -> int:
    runs, violations = protocol.check_runs(exp, planner)
    jobs = []
    for j in planner.build():
        rec = {"name": j.name, "stage": j.stage, "done": bool(j.done and j.done.exists()), "log": str(j.log)}
        if rec["done"]:
            try:
                rec.update(json.loads(j.done.read_text()))
            except (json.JSONDecodeError, OSError):
                pass
        jobs.append(rec)
    timing = planner.out / "calib" / "timing.json"
    manifest = {
        "experiment": exp.name, "track": exp.track, "config_digest": exp.digest(),
        "preflight": facts or (json.loads((planner.out / "preflight.json").read_text()) if (planner.out / "preflight.json").exists() else None),
        "calibration_seconds": json.loads(timing.read_text()) if timing.exists() else None,
        "timeline": str(planner.out / "timeline.jsonl"),
        "jobs": jobs, "runs": runs, "protocol_violations": violations,
        "written": time.time(),
    }
    planner.out.mkdir(parents=True, exist_ok=True)
    (planner.out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    n_done = sum(r["done"] for r in jobs)
    print(f"manifest: {planner.out / 'manifest.json'}  ({n_done}/{len(jobs)} jobs done, {len(violations)} protocol violation(s))")
    for v in violations:
        print(f"  - {v}")
    return 0 if not violations else 1


if __name__ == "__main__":
    sys.exit(main())
