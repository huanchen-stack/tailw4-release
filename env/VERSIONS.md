# Pinned versions (what the paper's runs used; setup.sh installs these)

| Component | Version | Notes |
|---|---|---|
| Python | 3.12 | uv-managed |
| torch / torchvision / torchaudio | 2.11.0 / 0.26.0 / 2.11.0 (cu130) | needs NVIDIA driver >= 580 |
| vLLM | fork `huanchen-stack/vllm@tailw4-release` on upstream `6bdabbad` (0.22.1rc1.dev23) | Python-only changes; upstream precompiled kernels |
| verl | fork `huanchen-stack/verl@tailw4-release` (0.10.0.dev) | |
| Megatron-Core | NVIDIA/Megatron-LM@ba7b5ebc (0.18.0) | reporting trainer |
| Megatron-Bridge / mbridge | 0.5.2 = NVIDIA-NeMo/Megatron-Bridge@6263e8a3 (not on PyPI) / ISEEKYAN/mbridge@641a5a01 | LoRA through the bridge |
| Transformer Engine | 2.16.1 | |
| flash-attn | 2.8.3 | |
| flashinfer | 0.6.11.post2 (+ jit cache cu130) | |
| transformers | 5.9.0 | |
| ray | 2.55.1 | |
| math-verify | 0.9.0 | rewards for MATH-500 / Eurus / Big-Math |
| llm-compressor (quant env only) | 0.14.0 | builds the W8A16 control checkpoint |

Models (Hugging Face): Qwen/Qwen3.5-4B + Intel/Qwen3.5-4B-int4-AutoRound; Qwen/Qwen3.5-9B + Intel/Qwen3.5-9B-int4-AutoRound;
microsoft/Phi-4-mini-reasoning + its GPTQ W4A16 shadow (see third_party/verl/examples/precision_scheduler/models/).

The original environment was built on an RTX PRO 6000 (Blackwell, sm120) with a locally built Transformer Engine.
On A100 / H100 the same versions install from wheels; the first GPU round confirms it.

- `apex` (NVIDIA, built from source on the original box) is not in the lock: nothing in the main path imports it, and Megatron-Core/Transformer-Engine fall back without it.
