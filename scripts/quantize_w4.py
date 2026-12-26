#!/usr/bin/env python3
"""Make an INT4 (W4A16) checkpoint of a text-only model with llm-compressor GPTQ, for the low-precision slot of Tail-W4.

Every linear layer except lm_head is quantized: 4-bit symmetric weights in groups of 128, BF16 activations. This is the
layout of the community Phi-4-mini checkpoint the paper used, so vLLM loads it the same way. Calibration text: the untrained
BF16 model's own answers from scripts/sampled_eval.py (first --max-seq-length tokens of prompt + answer).

    ./setup.sh --with-quant     # once: .venv-quant
    CUDA_VISIBLE_DEVICES=0 .venv-quant/bin/python scripts/quantize_w4.py --model MODEL_DIR --data train.parquet \
        --answers PROBE_OUT/start.jsonl --out OUT_DIR
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True, help="local BF16 checkpoint (for Phi: the copy of phi_long_rope.py)")
    ap.add_argument("--data", type=Path, required=True, help="the parquet file the questions came from")
    ap.add_argument("--answers", type=Path, required=True, help="sampled_eval.py output of the plain model")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--max-seq-length", type=int, default=2048)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")

    import pandas as pd
    import torch
    from datasets import Dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import GPTQModifier
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompts = pd.read_parquet(args.data)["prompt"]
    # Finished answers only, in file order.
    answers = [json.loads(line) for line in args.answers.read_text(encoding="utf-8").splitlines()]
    answers = [a for a in answers if a["finish_reason"] == "stop"][: args.samples]
    if len(answers) < args.samples:
        raise SystemExit(f"only {len(answers)} finished answers in {args.answers}, need {args.samples}")
    rows = []
    for a in answers:
        text = tokenizer.apply_chat_template([dict(m) for m in prompts.iloc[a["row_index"]]], tokenize=False, add_generation_prompt=True)
        ids = tokenizer(text + a["answer"], add_special_tokens=False)["input_ids"][: args.max_seq_length]
        rows.append({"input_ids": ids, "attention_mask": [1] * len(ids)})
    tokens = sum(len(r["input_ids"]) for r in rows)
    print(f"{len(rows)} answers, {tokens} tokens", flush=True)

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map=args.device)
    oneshot(model=model, processor=tokenizer, dataset=Dataset.from_list(rows), max_seq_length=args.max_seq_length,
            num_calibration_samples=len(rows), output_dir=str(args.out), save_compressed=True,
            recipe=GPTQModifier(targets=["Linear"], ignore=["lm_head"], scheme="W4A16"))
    tokenizer.save_pretrained(args.out)
    for path in args.model.glob("*.py"):  # config.json may still name the repository's own model code
        if not (args.out / path.name).exists():
            shutil.copy(path, args.out / path.name)

    from safetensors import safe_open

    names = []
    for path in args.out.glob("*.safetensors"):
        with safe_open(path, framework="pt") as stream:
            names += list(stream.keys())
    packed = {n.removesuffix(".weight_packed") for n in names if n.endswith(".weight_packed")}
    linear = {n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n != "lm_head"}
    if packed != linear:
        raise SystemExit(f"not quantized: {sorted(linear - packed)[:5]}, unexpected: {sorted(packed - linear)[:5]}")
    (args.out / "QUANTIZATION_MANIFEST.json").write_text(json.dumps({
        "base_model": str(args.model.resolve()), "scheme": "W4A16", "modifier": "GPTQModifier", "ignore": ["lm_head"],
        "calibration": {"answers": str(args.answers.resolve()), "samples": len(rows), "tokens": tokens,
                        "max_seq_length": args.max_seq_length}, "quantized_layers": len(packed)}, indent=2) + "\n")
    print(f"{len(packed)} layers quantized -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
