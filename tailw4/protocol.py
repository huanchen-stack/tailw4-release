"""Protocol checks. Pre-run: code and hardware are what the manifest will claim. Post-run: every arm of an
experiment really ran with the same data, sampling, batch, steps and starting adapter (read back from each run's
own run_config.json, not from our config), and every arm used the policy it is named for.

Lessons baked in from the ICLR rebuttal: the BF16 baseline runs on the same dual-precision engine as the W4 arms
(policy "bf16" = fixed_k100000000; the stock-vLLM BF16 is only the separately named "bf16_plain"); identical prompt
order and step-0 adapter across arms; calibration wall clock is recorded (timing.json) so it can be charged to the
method; nothing is silently skipped (a missing run is a violation, not an absent row).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from .config import Experiment
from .plan import Planner

SUPPORTED_CC = ("8.0", "8.6", "8.9", "9.0")  # Ampere / Ada / Hopper; others run but are flagged


def git_state(repo: Path) -> dict:
    def g(*args: str) -> str:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True).stdout.strip()

    return {"path": str(repo), "commit": g("rev-parse", "HEAD"), "branch": g("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(g("status", "--porcelain", "--untracked-files=no"))}


def gpu_info(gpus: list[str]) -> list[dict]:
    if not gpus:
        return []
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,compute_cap,memory.total,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True)
    rows = []
    for line in out.stdout.splitlines():
        idx, name, cc, mem, drv = [x.strip() for x in line.split(",")]
        if idx in gpus:
            rows.append({"index": idx, "name": name, "compute_cap": cc, "memory": mem, "driver": drv})
    return rows


def preflight(exp: Experiment, planner: Planner, gpus: list[str], allow_dirty: bool) -> tuple[dict, list[str]]:
    """Returns (facts for the manifest, list of blocking errors)."""
    errors: list[str] = []
    code = {"verl": git_state(planner.p.verl), "vllm": git_state(planner.p.vllm), "release": git_state(planner.p.root)}
    for name, st in code.items():
        if not st["commit"]:
            errors.append(f"{name}: {st['path']} is not a git checkout (run setup.sh)")
        elif st["dirty"] and not allow_dirty:
            errors.append(f"{name}: uncommitted changes in {st['path']} (commit them, or --allow-dirty; the manifest records it)")
    hw = gpu_info(gpus)
    names = {g["name"] for g in hw}
    if len(names) > 1:
        errors.append(f"mixed GPU types {sorted(names)}: timings would not be comparable; pass --gpus with one type")
    if exp.train.backend == "megatron":
        probe = subprocess.run([planner.p.python, "-c", "import torch, transformer_engine.pytorch, megatron.core, megatron.bridge"],
                               capture_output=True, text=True)
        if probe.returncode != 0:
            errors.append("train.backend=megatron but the Megatron stack is not installed: run ./setup.sh --megatron "
                          f"({probe.stderr.strip().splitlines()[-1] if probe.stderr.strip() else 'import failed'})")
    free_gb = shutil.disk_usage("/tmp").free / 2**30  # Ray's session dir lives under /tmp (run_gpu.sh)
    if free_gb < 10:
        errors.append(f"/tmp has only {free_gb:.1f} GB free; Ray needs room for its session files (free up /tmp)")
    flagged = [g for g in hw if g["compute_cap"] not in SUPPORTED_CC]
    facts = {"code": code, "gpus": hw, "unsupported_compute_capability": [g["index"] for g in flagged]}
    if exp.train.backend == "megatron":
        # "unfused" = transformer-engine's cuDNN attention unusable on this host (see Planner.base_env)
        facts["megatron_attention_backend"] = planner.base_env().get("ATTENTION_BACKEND", "auto")
    return facts, errors


# ---------------------------------------------------------------------- post-run
MUST_MATCH = ("backend", "model_key", "model_path", "steps", "train_batch_size", "rollout_n", "requests_per_step",
              "response_cap", "prompt_cap", "max_model_len", "data_dir", "actor_lr", "use_kl_loss", "lora_rank")


def check_runs(exp: Experiment, planner: Planner) -> tuple[list[dict], list[str]]:
    runs, violations = [], []
    reference: dict | None = None
    for arm in exp.arms:
        for seed in exp.seeds:
            d = planner.run_dir(arm, seed)
            cfg_path = d / "run_config.json"
            row = {"arm": arm.name, "policy": arm.policy, "seed": seed, "dir": str(d),
                   "complete": (d / "COMPLETE").exists(), "failed": (d / "FAILED").exists()}
            if not cfg_path.exists():
                violations.append(f"{arm.name}/seed{seed}: no run_config.json (never started)")
                runs.append(row)
                continue
            cfg = json.loads(cfg_path.read_text())
            row["run_config"] = cfg
            if not row["complete"]:
                violations.append(f"{arm.name}/seed{seed}: not COMPLETE")
            if int(cfg.get("rollout_seed", -1)) != seed:
                violations.append(f"{arm.name}/seed{seed}: rollout_seed {cfg.get('rollout_seed')} != {seed}")
            expected = planner.policy_spec(arm) if arm.policy != "tail_w4_online" else str(d / "policy.json")
            if str(cfg.get("policy")) != expected:
                violations.append(f"{arm.name}/seed{seed}: ran policy {cfg.get('policy')!r}, expected {expected!r}")
            lp = planner.low_precision_path(arm)
            if lp and cfg.get("int4_model_path") != lp:
                violations.append(f"{arm.name}/seed{seed}: low-precision checkpoint {cfg.get('int4_model_path')!r} != {lp!r}")
            if reference is None:
                reference = {k: cfg.get(k) for k in MUST_MATCH}
            else:
                diff = {k: (reference[k], cfg.get(k)) for k in MUST_MATCH if cfg.get(k) != reference[k]}
                if diff:
                    violations.append(f"{arm.name}/seed{seed}: differs from the first run in {diff}")
            row["efficiency_records"] = efficiency_records(arm, d, exp.name, cfg)
            missing = [k for k, v in row["efficiency_records"].items() if v is None]
            if row["complete"] and missing:
                violations.append(f"{arm.name}/seed{seed}: missing efficiency records {missing}")
            runs.append(row)
    return runs, violations


def efficiency_records(arm, d: Path, project: str, cfg: dict) -> dict:
    """Both tracks keep the same efficiency data (accuracy runs are timed exactly like efficiency runs): per-step
    metrics incl. timing, per-request lifetimes (when each request switched precision), and for the online arm the
    policy-update history (one line per EMA update, so policy drift with the length distribution is visible)."""
    metrics = d / "metrics" / project / f"{cfg.get('experiment_name', d.parent.name + '_' + d.name)}.jsonl"
    if not metrics.exists():
        found = sorted((d / "metrics").glob("*/*.jsonl")) if (d / "metrics").exists() else []
        metrics = found[0] if found else None
    trace = d / "traces" / "request_lifetimes_replica000_node000.jsonl"
    rec = {"step_metrics": str(metrics) if metrics else None, "request_trace": str(trace) if trace.exists() else None}
    if arm.policy == "tail_w4_online":
        hist = d / "online_ema_history.jsonl"
        rec["policy_update_history"] = str(hist) if hist.exists() else None
    return rec
