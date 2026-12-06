# AGENT.md: run a Tail-W4 experiment end to end (technical draft; final wording by 嗖金帕)

You are running experiments with this repository on a Linux machine with NVIDIA A100 or H100 GPUs.
Do not modify anything under `third_party/` or `tailw4/`. Your job is to run, watch, recover and hand back the outputs.

1. Environment: `./setup.sh`. It must end with `environment check OK`. If it fails, report the last 50 lines; do not
   work around version pins.
2. Smoke: `./run.sh run configs/smoke.yaml --gpus <one free GPU>`. Every job must end `DONE`. Then
   `./run.sh check configs/smoke.yaml` must report 0 protocol violations.
3. Real experiment: `./run.sh plan configs/<name>.yaml` (read the job list), then
   `./run.sh run configs/<name>.yaml --gpus <free GPUs>`. Long: run it in tmux/screen or a job scheduler.
4. If interrupted or a job fails: read its log (path printed in the FAIL line), fix only environment problems
   (disk, a busy GPU, a network hiccup), then re-run the same command; finished jobs are skipped. Never delete a run
   directory to make a failure disappear; never edit a config of an experiment that already started (the driver
   refuses; use a new `name`).
5. Hand back: the whole `work/experiments/<name>/` directory (runs, eval, calib, logs, manifest.json), plus the
   output of `./run.sh check configs/<name>.yaml`. Do not summarize or pick results; send everything.
