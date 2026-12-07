#!/usr/bin/env bash
# setup.sh -- build the Python environment for tailw4 on an Ampere (A100) or Hopper (H100) Linux box.
#
#   ./setup.sh                 # .venv with torch / vLLM fork / verl fork (FSDP trainer), then checks
#   ./setup.sh --with-quant    # also .venv-quant (llm-compressor) for building the W8A16 control checkpoint
#
# Needs: NVIDIA driver >= 580 (CUDA 13 wheels), git, uv (https://docs.astral.sh/uv/), internet (PyPI, PyTorch,
# GitHub, Hugging Face). No root, no CUDA toolkit, nothing compiled: every package is a prebuilt wheel. Re-running is safe. Versions are the ones the paper's runs used
# (env/VERSIONS.md); env/requirements.lock.txt pins everything else.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$ROOT"
WITH_QUANT=0; [[ "${1:-}" == "--with-quant" ]] && WITH_QUANT=1
say() { printf '\n== %s\n' "$*"; }
die() { printf 'setup.sh: %s\n' "$*" >&2; exit 1; }

command -v uv >/dev/null || die "uv not found: curl -LsSf https://astral.sh/uv/install.sh | sh"
command -v nvidia-smi >/dev/null || die "nvidia-smi not found (need an NVIDIA GPU box)"
drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1); drv_major=${drv%%.*}
(( drv_major >= 580 )) || die "driver ${drv} < 580: the CUDA 13 (cu130) wheels below need a newer driver"
cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | sort -u | tr '\n' ' ')
say "GPUs: $(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c | tr '\n' ' ') (compute capability ${cc})"
case " ${cc} " in *" 8.0 "*|*" 9.0 "*) ;; *) echo "WARNING: tested targets are sm80 (A100) and sm90 (H100); found ${cc}";; esac

# Optional: a CUDA 13 toolkit lets flashinfer JIT-compile kernels missing from flashinfer-jit-cache. Not required; if
# CUDA_HOME (or /usr/local/cuda) has nvcc 13 it is recorded and run.sh exports it.
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
nvcc_major=$("$CUDA_HOME/bin/nvcc" --version 2>/dev/null | sed -n 's/.*release \([0-9]*\)\..*/\1/p' || true)

say "code: fork submodules at the pinned commits"
git submodule update --init --recursive
git submodule status

say "python env: .venv (CPython 3.12)"
[[ -x .venv/bin/python ]] || uv venv .venv --python 3.12
PY="$ROOT/.venv/bin/python"
export UV_PYTHON="$PY" VIRTUAL_ENV="$ROOT/.venv"
uv pip install --index-url https://download.pytorch.org/whl/cu130 "torch==2.11.0" "torchvision==0.26.0" "torchaudio==2.11.0"
if [[ "$nvcc_major" == 13 ]]; then echo "$CUDA_HOME" > .venv/tailw4_cuda_home; else rm -f .venv/tailw4_cuda_home; fi
# Packaging tools the editable vLLM install below needs (no compiler involved: kernels come precompiled).
uv pip install -r third_party/vllm/requirements/build/cuda.txt
# vLLM fork: Python-only changes on top of upstream 6bdabbad, so the upstream precompiled kernels for that commit apply.
VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_COMMIT=6bdabbad5bce747865fd3a249658518a4269cc22 \
  uv pip install --no-build-isolation -e third_party/vllm
uv pip install -r env/requirements.lock.txt
uv pip install --extra-index-url https://flashinfer.ai/whl/cu130 "flashinfer-jit-cache==0.6.11.post2"
# Trainer: verl's FSDP2 engine (pure PyTorch). No Megatron / transformer-engine, which would need a source build.
# No flash-attn package: verl only needs its padding helpers and falls back to a pure-PyTorch copy; vLLM ships its own
# flash-attention kernels.
uv pip install --no-deps -e third_party/verl

if (( WITH_QUANT )); then
  say "quantization env: .venv-quant (llm-compressor, separate because it pins its own transformers)"
  [[ -x .venv-quant/bin/python ]] || uv venv .venv-quant --python 3.12
  VIRTUAL_ENV="$ROOT/.venv-quant" UV_PYTHON="$ROOT/.venv-quant/bin/python" uv pip install "llmcompressor==0.14.0" "datasets"
fi

say "checks"
"$PY" - <<'PY'
import importlib, pathlib, sys
root = pathlib.Path.cwd()
bad = []
for mod, sub in (("vllm", "third_party/vllm"), ("verl", "third_party/verl")):
    m = importlib.import_module(mod)
    if not pathlib.Path(m.__file__).resolve().is_relative_to(root / sub):
        bad.append(f"{mod} resolves to {m.__file__}, expected {root / sub}")
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpus", torch.cuda.device_count())
for mod in ("math_verify", "peft", "fla",
            "vllm.model_executor.dual_precision", "verl.experimental.precision_scheduler"):
    try:
        importlib.import_module(mod)
    except Exception as e:  # noqa: BLE001
        bad.append(f"import {mod}: {e}")
if bad:
    sys.exit("environment check FAILED:\n  " + "\n  ".join(bad))
print("environment check OK")
PY
say "done. Next: ./run.sh plan configs/smoke.yaml   then   ./run.sh run configs/smoke.yaml --gpus 0"
