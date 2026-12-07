"""Execute a job DAG: dependency order, a GPU pool, resumable via per-job done markers, one log per job.

GPU jobs run under the verl fork's scripts/precision_scheduler/env/run_gpu.sh (own process group, private Ray
temp dir, refuses busy GPUs, checks for leftovers). CPU jobs run directly. A failed job stops everything that
depends on it; independent jobs keep going. Re-running the same command skips every job whose marker exists.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .plan import Job


def _log(msg: str) -> None:
    print(f"[tailw4 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Runner:
    def __init__(self, jobs: list[Job], gpus: list[str], run_gpu: Path, timing_file: Path, dry_run: bool = False,
                 timeline_file: Path | None = None):
        self.jobs = {j.name: j for j in jobs}
        if len(self.jobs) != len(jobs):
            raise ValueError("duplicate job names")
        for j in jobs:
            missing = [d for d in j.deps if d not in self.jobs]
            if missing:
                raise ValueError(f"{j.name}: unknown deps {missing}")
            if j.gpus > len(gpus) and not dry_run:
                raise ValueError(f"{j.name} needs {j.gpus} GPUs, only {len(gpus)} given (--gpus)")
        self.gpus, self.run_gpu, self.timing_file, self.dry_run = gpus, run_gpu, timing_file, dry_run
        # One JSON line per finished/failed/skipped job (wall-clock start/end, GPUs held): what happened when.
        self.timeline_file = timeline_file

    def _timeline(self, job: Job, event: str, t0: float | None, t1: float, gpus: list[str], rc: int | None) -> None:
        if self.timeline_file is None:
            return
        self.timeline_file.parent.mkdir(parents=True, exist_ok=True)
        rec = {"job": job.name, "stage": job.stage, "event": event, "start": t0, "end": t1, "gpus": gpus, "rc": rc}
        with open(self.timeline_file, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def is_done(self, job: Job) -> bool:
        return job.done is not None and job.done.exists()

    def order(self) -> list[Job]:
        seen: dict[str, int] = {}
        out: list[Job] = []

        def visit(name: str) -> None:
            state = seen.get(name)
            if state == 2:
                return
            if state == 1:
                raise ValueError(f"dependency cycle at {name}")
            seen[name] = 1
            for d in self.jobs[name].deps:
                visit(d)
            seen[name] = 2
            out.append(self.jobs[name])

        for name in self.jobs:
            visit(name)
        return out

    def print_plan(self) -> None:
        for j in self.order():
            state = "done" if self.is_done(j) else "todo"
            print(f"## {j.name}  [{j.stage}, gpus={j.gpus}, {state}]" + (f"  after: {', '.join(j.deps)}" if j.deps else ""))
            print(f"   {j.shell()}")

    # ------------------------------------------------------------------ run
    def run(self) -> int:
        pending = [j for j in self.order() if not self.is_done(j)]
        if not pending:
            _log("nothing to do: every job is done")
            return 0
        free = list(self.gpus)
        running: dict[str, tuple[subprocess.Popen, list[str], float]] = {}
        failed: set[str] = set()
        done = {n for n, j in self.jobs.items() if self.is_done(j)}

        while pending or running:
            # reap
            for name, (proc, held, t0) in list(running.items()):
                rc = proc.poll()
                if rc is None:
                    continue
                del running[name]
                free.extend(held)
                job = self.jobs[name]
                elapsed = time.time() - t0
                self._timeline(job, "done" if rc == 0 else "failed", t0, t0 + elapsed, held, rc)
                if rc == 0:
                    job.done.parent.mkdir(parents=True, exist_ok=True)
                    job.done.write_text(json.dumps({"seconds": round(elapsed, 1), "gpus": held, "finished": time.time()}) + "\n")
                    done.add(name)
                    if job.timed:
                        self._record_time(name, elapsed, held)
                    _log(f"DONE  {name} ({elapsed / 60:.1f} min)")
                else:
                    failed.add(name)
                    _log(f"FAIL  {name} rc={rc}; log: {job.log}")
            # skip jobs whose deps failed
            for job in list(pending):
                if any(d in failed for d in job.deps):
                    pending.remove(job)
                    failed.add(job.name)
                    self._timeline(job, "skipped", None, time.time(), [], None)
                    _log(f"SKIP  {job.name} (a dependency failed)")
            # launch everything ready that fits
            for job in list(pending):
                if not all(d in done for d in job.deps):
                    continue
                if job.gpus > len(free):
                    continue
                held = [free.pop(0) for _ in range(job.gpus)]
                running[job.name] = (self._launch(job, held), held, time.time())
                pending.remove(job)
                _log(f"START {job.name}" + (f" on GPU {','.join(held)}" if held else "") + f"; log: {job.log}")
            if running:
                time.sleep(1)
            elif pending:  # nothing running, nothing launchable
                blocked = [j.name for j in pending]
                _log(f"blocked: {blocked}")
                break
        if failed:
            _log(f"{len(failed)} job(s) failed or skipped: {sorted(failed)}")
            return 1
        return 0

    def _launch(self, job: Job, gpus: list[str]) -> subprocess.Popen:
        job.log.parent.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, **job.env}
        cmd = list(job.cmd)
        if job.gpus:
            cmd = ["bash", str(self.run_gpu), "--gpus", ",".join(gpus), "--", *cmd]
        else:
            env["CUDA_VISIBLE_DEVICES"] = ""
        handle = open(job.log, "a")
        handle.write(f"\n### {time.strftime('%Y-%m-%dT%H:%M:%S')} {job.shell()}\n")
        handle.flush()
        return subprocess.Popen(cmd, env=env, cwd=job.cwd, stdout=handle, stderr=subprocess.STDOUT)

    def _record_time(self, name: str, seconds: float, gpus: list[str]) -> None:
        data = json.loads(self.timing_file.read_text()) if self.timing_file.exists() else {}
        data[name] = {"seconds": round(seconds, 1), "gpus": len(gpus)}
        self.timing_file.parent.mkdir(parents=True, exist_ok=True)
        self.timing_file.write_text(json.dumps(data, indent=2) + "\n")


def detect_gpus() -> list[str]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True, text=True, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return []
    return [l.strip() for l in out.stdout.splitlines() if l.strip()]


if __name__ == "__main__":  # pragma: no cover
    sys.exit("use: python -m tailw4")
