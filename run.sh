#!/usr/bin/env bash
# run.sh -- the one entry point:  ./run.sh {plan|run|check} configs/<experiment>.yaml [--gpus 0,1] [--set key=value ...]
# See README.md. Uses .venv from setup.sh; data and results go to $TAILW4_WORK (default ./work).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${TAILW4_PYTHON:-$ROOT/.venv/bin/python}"
[[ -x "$PY" ]] || { echo "run.sh: $PY not found; run ./setup.sh first (or set TAILW4_PYTHON)" >&2; exit 1; }
# The CUDA 13 toolkit setup.sh built against (flashinfer JIT-compiles kernels with it at run time).
if [[ -z "${CUDA_HOME:-}" && -f "$(dirname "$PY")/../tailw4_cuda_home" ]]; then CUDA_HOME="$(cat "$(dirname "$PY")/../tailw4_cuda_home")"; fi
[[ -n "${CUDA_HOME:-}" ]] && export CUDA_HOME PATH="$CUDA_HOME/bin:$PATH"
export TAILW4_PYTHON="$PY" PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
# verl sets WARN unless this is set; INFO adds the KV cache size (number of blocks) to the run logs.
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-INFO}"
exec "$PY" -m tailw4 "$@"
