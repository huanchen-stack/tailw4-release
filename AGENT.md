# AGENT.md — End-to-End Experiment Runbook

You are executing Tail-W4 experiments from this repository on a Linux machine with NVIDIA **A100** or **H100** GPUs. Follow this runbook strictly from top to bottom.

---

## Hard Rules (Read First)

1. **Do NOT modify code or pins.** Never edit any file under `third_party/`, `tailw4/`, `env/`, `setup.sh`, or `run.sh`. Do not work around version pins, and do not pass `--allow-dirty` to mask code changes.
2. **Fix environment problems only.** If a job fails, diagnose from its log file and resolve **only** environment/infrastructure issues (disk space, busy GPU, transient network/Hugging Face download error, missing `uv`, or build-time OOM). If a failure is caused by a code, CUDA kernel, or model bug, **stop and report it** instead of patching the repo.
3. **Never delete runs or edit a started config.** Never delete a run directory to hide a failure. Never modify a YAML config for an experiment that has already started (the driver rejects config-digest mismatches; if a different config is requested, use a new `name`).
4. **Hand back complete raw outputs — do NOT summarize or cherry-pick.** Return the entire `work/experiments/<name>/` directory and the verbatim output of `./run.sh check configs/<name>.yaml`. Do not compute summary tables, interpret winners, or omit any run.

---

## Step 0: Preflight Machine Check

Before installing or running anything, verify the host:

```bash
nvidia-smi --query-gpu=index,name,compute_cap,memory.total,memory.free,driver_version --format=csv
df -h . "${TAILW4_WORK:-./work}" "${HF_HOME:-$HOME/.cache/huggingface}" 2>/dev/null || df -h .
```

Confirm:
- GPUs are NVIDIA A100 (`8.0`) or H100 (`9.0`), and the GPUs you plan to pass to `--gpus` are **all the same model** and currently **idle** (free memory near total).
- NVIDIA driver version is **>= 580**.
- Sufficient free disk space is available for Hugging Face checkpoints, datasets, and experiment logs/checkpoints (set `export TAILW4_WORK=/path/to/large/disk` if the repo partition is small).

---

## Step 1: Set Up the Environment

Run `./setup.sh` from the repository root:

```bash
./setup.sh
```

- If your target config includes a `uniform_w8` (`low_precision: w8a16`) arm — e.g. `configs/efficiency_qwen35_4b.yaml` — run `./setup.sh --with-quant` instead so `.venv-quant` is created.
- **Success criterion**: the script finishes with `environment check OK`.
- **If `flash-attn` fails due to build-time OOM**: retry once with `MAX_JOBS=8 ./setup.sh` (or `--with-quant`).
- **If `setup.sh` stops with "need a CUDA 13 toolkit"**: this is an environment problem you may fix. Point `CUDA_HOME` at a CUDA 13.0 toolkit (no root: `mamba create -n cuda130 -c nvidia -c conda-forge cuda-toolkit=13.0.3`) and rerun `CUDA_HOME=<path> ./setup.sh`.
- **If setup fails for any other reason**: stop immediately and report the last 50 lines of output. Do not alter dependency versions or skip failing packages.

---

## Step 2: Run the Smoke Test (Mandatory on Every New Machine)

Validate the full pipeline on one free GPU before launching any real experiment (~1 GPU-hour; numbers are meaningless):

```bash
./run.sh plan configs/smoke.yaml
./run.sh run  configs/smoke.yaml --gpus <ONE_FREE_GPU>
./run.sh check configs/smoke.yaml
```

**Success criteria** (both required before Step 3):
- Every job in `configs/smoke.yaml` ends with `DONE`.
- `./run.sh check configs/smoke.yaml` prints `0 protocol violation(s)` and exits `0`.

If the smoke test fails due to a non-environment issue, stop and report it rather than proceeding to real experiments.

---

## Step 3: Plan and Launch the Target Experiment

1. Inspect the job list and exact commands without executing:
   ```bash
   ./run.sh plan configs/<experiment>.yaml
   ```
2. Launch the experiment inside `tmux`, `screen`, or your cluster job scheduler using only **idle, homogeneous** GPUs:
   ```bash
   ./run.sh run configs/<experiment>.yaml --gpus <FREE_GPUS>
   ```
   - To sweep calibration budgets in `configs/ablation_calibration.yaml`, pass distinct experiment names via `--set`, e.g.:
     ```bash
     ./run.sh run configs/ablation_calibration.yaml --gpus <FREE_GPUS> --set name=abl_calib_r4 --set calibration.rollout_steps=4
     ```
   - Never mix different GPU models in `--gpus`.

---

## Step 4: Monitor and Recover

The runner prints `START`, `DONE`, `FAIL`, and `SKIP` lines with timestamps and per-job log paths.

If the runner is interrupted or a job prints `FAIL <job> rc=<code>; log: <path>`:
1. Read the tail of `<path>` to identify the cause.
2. **Environment/infrastructure cause** (full disk, another process occupied a GPU, transient Hugging Face/network error, node preemption):
   - Resolve the environment issue (e.g., free disk space, pick idle GPUs of the **same model**, or wait for network recovery).
   - Re-run the **exact same** `./run.sh run configs/<experiment>.yaml --gpus <FREE_GPUS>` command. Already completed jobs have `.done/` markers and are skipped automatically.
3. **Code, CUDA, or model bug**:
   - Do **not** patch `third_party/` or `tailw4/`.
   - Stop and report: the exact command, the failing job name and exit code, GPU model/driver, and the last 80 lines of `<path>`.

---

## Step 5: Verify and Hand Back Outputs

Once all jobs finish:

1. Run the protocol check (no GPU needed):
   ```bash
   ./run.sh check configs/<experiment>.yaml
   ```
   Confirm it reports all jobs `done` and `0 protocol violation(s)`. (If any violation is reported, include the verbatim output in your report — do not hide or delete runs.)
2. Package and return the **entire** experiment directory:
   ```text
   work/experiments/<name>/
   ├── config.yaml
   ├── config.resolved.json
   ├── preflight.json
   ├── manifest.json
   ├── calib/
   ├── runs/
   ├── eval/          # present on accuracy track
   └── logs/
   ```
   (Substitute `$TAILW4_WORK` if you used a custom `--workdir`.)
3. In your final hand-back message, include **only**:
   - The path or archive location of `work/experiments/<name>/`.
   - The verbatim stdout of `./run.sh check configs/<experiment>.yaml`.
   - Any environment issues encountered and how they were resolved (if applicable).

Do **not** aggregate metrics, construct comparison tables, rank arms, or select a subset of runs.
