# tailw4-release

Single entry point for running **Tail-W4** RL experiments (rollout precision scheduling: BF16 prefix, INT4 tail) end to end on NVIDIA Ampere (A100) and Hopper (H100) GPUs.

> Running this repository with an automated coding agent? Start with [`AGENT.md`](AGENT.md).
>
> What Tail-W4 changes in verl and vLLM, where, and why: [`docs/CHANGES.md`](docs/CHANGES.md). Fork branches: [huanchen-stack/verl @ tailw4-release](https://github.com/huanchen-stack/verl/tree/tailw4-release), [huanchen-stack/vllm @ tailw4-release](https://github.com/huanchen-stack/vllm/tree/tailw4-release) (the `third_party/` submodules pin a tested commit of these branches).

---

## Prerequisites

- **Hardware**: Linux machine with NVIDIA **A100 (`sm80`)** or **H100 (`sm90`)** GPUs. Every `--gpus` list passed to a run must contain a **single GPU model** (mixed GPU types are rejected at preflight).
- **Driver**: NVIDIA driver **>= 580** (required for CUDA 13 / `cu130` wheels).
- **No compilation, no root**: `setup.sh` installs only prebuilt wheels (no CUDA toolkit needed). If a CUDA 13 `nvcc` is present (`$CUDA_HOME`, default `/usr/local/cuda`) it is used for optional flashinfer JIT kernels.
- **Tools**: `git`, [`uv`](https://docs.astral.sh/uv/), and internet access to PyPI, PyTorch, GitHub, and Hugging Face (no root required).

---

## Quick Start

```bash
git clone --recursive <repo-url> && cd tailw4-release

# 1. Build .venv with pinned torch and the vLLM/verl forks (prebuilt wheels only).
#    Add --with-quant if you will run a config with a uniform_w8 (w8a16) arm.
#    Add --megatron to also install the Megatron engine (paper setting; set `train.backend: megatron` in the config). Default engine is FSDP2.
./setup.sh                    # must end with: environment check OK

# 2. Inspect the job DAG and exact commands (dry run; executes nothing).
./run.sh plan configs/smoke.yaml

# 3. Run the end-to-end smoke test (~1 GPU-hour on one A100/H100; numbers are throwaway).
./run.sh run configs/smoke.yaml --gpus 0
./run.sh check configs/smoke.yaml   # must report 0 protocol violation(s)

# 4. Run a real experiment (resumable; use tmux/screen or a job scheduler).
./run.sh run configs/accuracy_qwen35_4b_gsm8k.yaml --gpus 0,1,2,3
```

### Common CLI Options

`./run.sh` wraps `python -m tailw4` and supports three subcommands: `plan`, `run`, and `check`.

| Flag | Purpose |
|---|---|
| `--gpus 0,1,2,3` | Comma-separated GPU indices to allocate from (default: all visible GPUs). |
| `--workdir <path>` | Root directory for datasets, assets, and experiment outputs (default: `$TAILW4_WORK` or `./work`). |
| `--only <stage>` | Run a single stage (`data`, `assets`, `calibrate`, `train`, or `eval`); upstream stages must already be done. |
| `--arms a,b` | Restrict `train` and `eval` stages to a comma-separated subset of arm names. |
| `--set key=value` | Override any YAML config field (repeatable, e.g. `--set name=abl_calib_r4 --set calibration.rollout_steps=4`). |
| `--allow-dirty` | Bypass clean-checkout check on modified repos (still recorded in `manifest.json`). |

Re-running `./run.sh run ...` after any interruption automatically skips completed jobs (tracked via `.done/` markers under `work/experiments/<name>/`).

---

## Repository Layout

| Path | Description |
|---|---|
| `run.sh`, `tailw4/` | Thin Python driver (~800 lines): YAML config validation (`config.py`), job DAG planner (`plan.py`), GPU pool runner with resumable `.done/` markers (`runner.py`), and pre/post-run protocol audits (`protocol.py`). |
| `configs/` | Self-contained YAML definitions — one file per experiment (`smoke`, `accuracy_*`, `efficiency_*`, `ablation_*`). |
| `setup.sh`, `env/` | Reproducible environment builder (`env/VERSIONS.md`, `env/requirements.lock.txt`). Optional `--with-quant` creates `.venv-quant` (`llmcompressor==0.14.0`) for building W8A16 control checkpoints. Optional `--megatron` adds transformer-engine (our prebuilt wheel in `env/wheels/`), Megatron-Core and Megatron-Bridge for `train.backend: megatron`. |
| `third_party/vllm` | Pinned vLLM fork (`tailw4-release` branch): dual-precision engine (`vllm/model_executor/dual_precision/`), per-request BF16→W4 switching (`vllm/v1/core/sched/precision_{policy,switch}.py`), shared-adapter LoRA fast path (`vllm/lora/`), and TPOT profiler (`tools/precision_scheduler/`). |
| `third_party/verl` | Pinned verl fork (`tailw4-release` branch): calibration, policy builder, online EMA updater (`verl/experimental/precision_scheduler/`), FSDP2 training/eval recipes (`examples/precision_scheduler/`), and GPU wrapper (`scripts/precision_scheduler/env/run_gpu.sh`). |
| `work/` | Default output root (`$TAILW4_WORK`): prepared datasets, shared step-0 LoRA assets, and per-experiment directories (`work/experiments/<name>/`). |

---

## Experiment Catalog (`configs/`)

**Accuracy** and **Efficiency** are intentionally decoupled into two separate tracks:
- **`accuracy`** trains for full RL steps and evaluates held-out accuracy at selected checkpoints; it does **not** need to run on the same hardware as efficiency benchmarks. Every accuracy run still records the same efficiency data as an efficiency run: per-step timing metrics, the per-request trace (when each request switched precision), and, for the online Tail-W4 arm, the policy-update history (`online_ema_history.jsonl`, one entry per update, showing how the policy follows the changing length distribution during training).
- **`efficiency`** runs short full-step timing jobs (rollout + log-prob + update + weight sync) on a single homogeneous GPU type with no checkpointing or evals.

| Config | Track | Model & Data | Seeds / Steps | Arms | Notes |
|---|---|---|---|---|---|
| `configs/smoke.yaml` | `accuracy` | `qwen3_5_4b` / GSM8K (96 train, 16 eval) | 1 seed / 2 steps | `bf16`, `uniform_w4`, `tail_w4` | ~1 GPU-hour sanity check; run first on every new machine |
| `configs/accuracy_qwen35_4b_gsm8k.yaml` | `accuracy` | `qwen3_5_4b` / GSM8K → GSM8K test | 2 seeds / 100 steps | `bf16`, `tail_w4`, `uniform_w4` | Held-out eval at steps 0, 50, 100 |
| `configs/accuracy_qwen35_9b_bigmath.yaml` | `accuracy` | `qwen3_5_9b` / Big-Math → val split | 2 seeds / 100 steps | `bf16`, `tail_w4`, `uniform_w4` | Harder math at 9B scale; eval at steps 0, 50, 100 |
| `configs/e2e_qwen35_4b_bigmath.yaml` | `accuracy` | `qwen3_5_4b` / Big-Math hard band → val split | 1 seed / 100 steps | `bf16`, `tail_w4` (+ optional `uniform_w4`) | Recycle main e2e run: LoRA lr 2e-5, token TIS on every arm, Tail-W4 with a BF16 probe rollout every 8 steps; eval at 0/100 |
| `configs/e2e_qwen35_4b_bigmath_gh200.yaml` | `accuracy` | same | same | `bf16`, `tail_w4`, `uniform_w4` | Same experiment for a 96GB GH200: trainer stays on the GPU, vLLM at 50%; one 1-GPU job per arm |
| `configs/efficiency_qwen35_4b.yaml` | `efficiency` | `qwen3_5_4b` / GSM8K | 2 seeds / 16 steps | `bf16`, `bf16_plain`, `uniform_w4`, `uniform_w8`, `tail_w4` | Requires `./setup.sh --with-quant` for `uniform_w8` (`w8a16`) |
| `configs/ablation_policy.yaml` | `efficiency` | `qwen3_5_4b` / GSM8K | 2 seeds / 16 steps | `bf16`, `uniform_w4`, `fixed_k{3000,5000,8000}`, `tail_w4_static`, `tail_w4` | Scheduler vs fixed switch points vs uniform W4; static vs online |
| `configs/ablation_fastpath.yaml` | `efficiency` | `qwen3_5_4b` / GSM8K | 2 seeds / 16 steps | `bf16_plain`, `bf16`, `tail_w4_nofast`, `tail_w4` | Isolates LoRA fast path vs precision scheduling |
| `configs/ablation_calibration.yaml` | `efficiency` | `qwen3_5_4b` / GSM8K | 1 seed / 16 steps | `bf16`, `tail_w4` | Sweep budget with `--set name=abl_calib_r4 --set calibration.rollout_steps=4` (or `16`) |

---

## Pipeline Stages

Every `./run.sh run <config>` executes up to six stages in dependency order:

1. **`data`**: Prepares train parquet (GSM8K / Big-Math / Eurus) and held-out eval parquet (GSM8K test / MATH-500 / Big-Math validation / Eurus).
2. **`assets`**: Builds the shared step-0 LoRA adapter used identically by every arm and seed, a zero LoRA for profiling, and (if any arm uses `low_precision: w8a16`) the W8A16 checkpoint.
3. **`calibrate`** *(Tail-W4 arms only)*: Measures the decode TPOT heatmap, runs BF16 and tail-W4 calibration rollouts, fits the trainer-cost slope, and builds the initial static policy. Wall-clock preparation time is recorded in `calib/timing.json`.
4. **`train`**: Runs `arms × seeds` with the verl FSDP2 trainer under `run_gpu.sh` (isolated process group, private Ray temp dir, busy-GPU refusal, leftover checks).
5. **`eval`** *(`accuracy` track only)*: Evaluates greedy held-out accuracy at every checkpoint listed under `eval.steps`.
6. **`manifest`**: Runs post-run protocol verification and writes `work/experiments/<name>/manifest.json`.

---

## Arm Policies & Enforced Protocol Checks

### Arm Policies

| `policy` | Meaning |
|---|---|
| `bf16` | **Fair BF16 baseline**: BF16 on the same dual-precision engine with LoRA fast path enabled (never switches; `fixed_k100000000`). |
| `bf16_plain` | Stock vLLM LoRA path (reference arm only). |
| `uniform_w4` | Every decode token runs in low precision (`INT4` by default, or `W8A16` when `low_precision: w8a16` is set). |
| `fixed_k` | Switches every request from BF16 to W4 at `k` response tokens. |
| `tail_w4_static` | Calibrated Tail-W4 policy held fixed throughout training. |
| `tail_w4_online` | **Tail-W4 method**: calibrated policy updated online via EMA after every rollout. With `calibration.online.bf16_probe_every: K`, every K-th rollout stays BF16 so the scheduler also sees the uncensored BF16 tail. |
| `train.rollout_is` | `token` / `sequence` turns on verl rollout correction (TIS, `train.rollout_is_threshold`) for every arm alike. |
| `fast_path: false` | Arm-level flag disabling the shared-adapter LoRA fast path (used in `ablation_fastpath.yaml`). |

### Protocol Guarantees (`tailw4/protocol.py`)

- **Preflight**: Refuses to start if `tailw4-release`, `third_party/verl`, or `third_party/vllm` has uncommitted tracked changes (unless `--allow-dirty`), or if `--gpus` mixes GPU models.
- **Immutable config per experiment name**: Once `work/experiments/<name>/config.resolved.json` exists, changing any config value under the same `name` is rejected (pick a new `name` instead).
- **Post-run audit (`./run.sh check`)**: Reads back each run's own `run_config.json` and flags any mismatch across arms in `model_key`, `model_path`, `steps`, `train_batch_size`, `rollout_n`, `requests_per_step`, `response_cap`, `prompt_cap`, `max_model_len`, `data_dir`, `actor_lr`, `use_kl_loss`, `lora_rank`, seed, policy, or low-precision checkpoint, as well as any missing or incomplete run, and any completed run missing its efficiency records (step metrics, request trace, and the policy-update history for online Tail-W4 arms; on both tracks).
- **Preparation time accounting**: Calibration wall-clock time is logged in `calib/timing.json` and linked into `manifest.json`.

---

## Outputs

Each experiment writes all artifacts under `work/experiments/<name>/`:

- `config.yaml`, `config.resolved.json`, `preflight.json` — exact resolved config and hardware/git metadata.
- `calib/` — calibration traces, TPOT heatmap, initial policy, and `timing.json`.
- `runs/` — raw per-arm, per-seed training outputs (`run_config.json`, `COMPLETE`/`FAILED` markers, per-step metrics, request traces, `online_ema_history.jsonl` for online Tail-W4 arms, checkpoints). `manifest.json` lists these paths per run under `efficiency_records`.
- `eval/` — raw held-out checkpoint evaluation outputs (`accuracy` track).
- `logs/` — one log file per job.
- `timeline.jsonl` — one line per job (start/end wall-clock time, GPUs held, done/failed/skipped): what ran when, on which GPU.
- `manifest.json` — complete machine-readable record of git commits, GPUs, job status/durations, per-run configs, and protocol violations.

This repository intentionally produces **raw run outputs and `manifest.json` only**; cross-arm aggregation and paper tables are generated separately from the returned experiment directory.
