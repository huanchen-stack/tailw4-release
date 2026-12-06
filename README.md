# tailw4-release

One entry point for the Tail-W4 RL experiments (rollout precision scheduling: BF16 rollout prefix, INT4 tail).
Technical draft (Ralph); the reader-facing version is written by 嗖金帕.

## Quick start (A100 / H100, Linux, driver >= 580)

```bash
git clone --recursive <this repo> && cd tailw4-release
./setup.sh                                   # .venv with the forks + Megatron stack; prints "environment check OK"
./run.sh plan configs/smoke.yaml             # every job and its exact command, nothing runs
./run.sh run  configs/smoke.yaml --gpus 0    # ~1 GPU-hour end to end; numbers mean nothing
./run.sh run  configs/accuracy_qwen35_4b_gsm8k.yaml --gpus 0,1,2,3
```

`run` resumes after any interruption (finished jobs are skipped). `--only <stage>`, `--arms a,b`, `--set key=value`.

## What is where

| Path | What |
|---|---|
| `run.sh`, `tailw4/` | driver: config -> job DAG -> GPU pool runner -> `manifest.json` (~800 lines) |
| `configs/` | one YAML per experiment: `smoke`, `accuracy_*`, `efficiency_*`, `ablation_*` |
| `setup.sh`, `env/` | environment (pinned versions in `env/VERSIONS.md`, `env/requirements.lock.txt`) |
| `third_party/vllm` | vLLM fork: dual-precision engine (`vllm/model_executor/dual_precision/`), per-request BF16->W4 switch (`vllm/v1/core/sched/precision_{policy,switch}.py`), LoRA fast path (`vllm/lora/`), TPOT profiler (`tools/precision_scheduler/`) |
| `third_party/verl` | verl fork: calibration, policy builder, online update (`verl/experimental/precision_scheduler/`), recipes (`examples/precision_scheduler/`) |

## Pipeline (per experiment)

1. **data**: train set (GSM8K / Big-Math / Eurus) and a held-out set (GSM8K test / MATH-500 / Big-Math validation / Eurus).
2. **assets**: shared step-0 LoRA adapter (every arm and seed starts from it); zero LoRA for profiling; optional W8A16 checkpoint.
3. **calibrate** (Tail-W4 arms only, wall clock recorded in `calib/timing.json`): decode TPOT heatmap, BF16 + tail-W4
   calibration rollouts, trainer-cost slope, static policy.
4. **train**: arms x seeds, Megatron trainer, identical data / sampling / batch / steps across arms.
5. **eval** (accuracy track): greedy held-out accuracy at the listed checkpoints.
6. **manifest**: `work/experiments/<name>/manifest.json` (code commits, GPUs, job status, per-run config, protocol violations).

Two tracks, reported separately: `accuracy` (trains to N steps, evaluates checkpoints) and `efficiency` (short runs, step wall clock).

## Arm policies

| `policy` | Meaning |
|---|---|
| `bf16` | BF16 on the same dual-precision engine (LoRA fast path on, never switches): the baseline |
| `bf16_plain` | stock vLLM LoRA path (reference only) |
| `uniform_w4` | every token in W4 (`low_precision: w8a16` = the uniform-W8 control) |
| `fixed_k` | switch every request at `k` response tokens |
| `tail_w4_static` | calibrated policy, fixed for the run |
| `tail_w4_online` | the method: calibrated policy updated online after every rollout |
| arm `fast_path: false` | LoRA fast path off (ablation) |
