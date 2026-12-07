#!/usr/bin/env bash
# setup.sh -- build the Python environment for tailw4 on an Ampere (A100) or Hopper (H100) Linux box.
#
#   ./setup.sh                 # .venv with torch / vLLM fork / verl fork / Megatron stack, then checks
#   ./setup.sh --with-quant    # also .venv-quant (llm-compressor) for building the W8A16 control checkpoint
#
# Needs: NVIDIA driver >= 580 (CUDA 13 wheels), a CUDA 13.0 toolkit (nvcc; CUDA_HOME, default /usr/local/cuda), git, uv (https://docs.astral.sh/uv/), internet (PyPI, PyTorch,
# GitHub, Hugging Face). No root. Re-running is safe. Versions are the ones the paper's runs used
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

# CUDA 13 toolkit: transformer-engine and flash-attn compile against it, and vLLM's flashinfer JIT-compiles with it at run
# time. It must match torch's cu130. No root? mamba create -n cuda130 -c nvidia -c conda-forge cuda-toolkit=13.0.3
# and then CUDA_HOME=<that env> ./setup.sh. run.sh re-exports the CUDA_HOME recorded here.
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
nvcc_major=$("$CUDA_HOME/bin/nvcc" --version 2>/dev/null | sed -n 's/.*release \([0-9]*\)\..*/\1/p')
[[ "$nvcc_major" == 13 ]] || die "need a CUDA 13 toolkit: $CUDA_HOME/bin/nvcc is ${nvcc_major:+CUDA $nvcc_major}${nvcc_major:-missing}. Set CUDA_HOME (see the comment above this check)"
[[ -f "$CUDA_HOME/include/cuda_runtime.h" ]] || die "$CUDA_HOME/include/cuda_runtime.h missing (conda toolkits: symlink targets/x86_64-linux/include/* into include/)"
export CUDA_HOME PATH="$CUDA_HOME/bin:$PATH"
# Compile kernels only for the GPUs on this box (e.g. 80 or 90), not every architecture.
ARCHS=$(echo "$cc" | tr ' ' '\n' | grep . | tr -d . | sort -u | paste -sd';')
export NVTE_CUDA_ARCHS="$ARCHS" FLASH_ATTN_CUDA_ARCHS="$ARCHS" TORCH_CUDA_ARCH_LIST="$(echo "$cc" | xargs | tr ' ' ';')"
say "CUDA toolkit: $CUDA_HOME (nvcc $nvcc_major), building for sm ${ARCHS}"

say "code: fork submodules at the pinned commits"
git submodule update --init --recursive
git submodule status

say "python env: .venv (CPython 3.12)"
[[ -x .venv/bin/python ]] || uv venv .venv --python 3.12
PY="$ROOT/.venv/bin/python"
export UV_PYTHON="$PY" VIRTUAL_ENV="$ROOT/.venv"
uv pip install --index-url https://download.pytorch.org/whl/cu130 "torch==2.11.0" "torchvision==0.26.0" "torchaudio==2.11.0"
# cuDNN headers for the transformer-engine build come from torch's nvidia-cudnn-cu13 wheel.
export CUDNN_PATH="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/nvidia/cudnn"
[[ -f "$CUDNN_PATH/include/cudnn.h" ]] || die "cudnn.h not found under $CUDNN_PATH"
echo "$CUDA_HOME" > .venv/tailw4_cuda_home
# Build tools for the --no-build-isolation installs below (vLLM, transformer-engine, flash-attn); same list vLLM pins.
uv pip install -r third_party/vllm/requirements/build/cuda.txt
# vLLM fork: Python-only changes on top of upstream 6bdabbad, so the upstream precompiled kernels for that commit apply.
VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_COMMIT=6bdabbad5bce747865fd3a249658518a4269cc22 \
  uv pip install --no-build-isolation -e third_party/vllm
uv pip install -r env/requirements.lock.txt
uv pip install --extra-index-url https://flashinfer.ai/whl/cu130 "flashinfer-jit-cache==0.6.11.post2"
# Megatron stack (the reporting trainer): Megatron-Core and mbridge at the commits the paper used.
uv pip install --no-build-isolation "transformer-engine[pytorch]==2.16.1"
uv pip install --no-deps "megatron-core @ git+https://github.com/NVIDIA/Megatron-LM.git@ba7b5ebce12af60627a80985792a1449ce45f46c" \
  "mbridge @ git+https://github.com/ISEEKYAN/mbridge.git@641a5a01de71080b2200d10e369090e40c9a351c" "megatron-bridge==0.5.2"
# flash-attn: a prebuilt wheel for torch 2.11 / cu13 when one exists, otherwise a source build (~30-60 min).
uv pip install --no-build-isolation "flash-attn==2.8.3" || die "flash-attn build failed (see above); MAX_JOBS=8 ./setup.sh retries with less memory"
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
for mod in ("megatron.core", "megatron.bridge", "transformer_engine.pytorch", "flash_attn", "math_verify",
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
