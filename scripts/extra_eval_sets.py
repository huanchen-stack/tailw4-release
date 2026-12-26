#!/usr/bin/env python3
"""Extra held-out question sets for sampled_eval.py, and the near-copies of training questions in them (CPU, needs the HF hub).

    $PY scripts/extra_eval_sets.py build   --out DIR            # math500, gsm8k500, aime60, mmlu500 .parquet, one file each
    $PY scripts/extra_eval_sets.py overlap --train train.parquet DIR/*.parquet     # rows to pass to `compare --skip-rows`

  math500   HuggingFaceH4/MATH-500, all 500: competition math, the task closest to training
  gsm8k500  500 random questions of the GSM8K test split: easy math, would show forgetting
  aime60    AIME 2025 and 2026, all 60 (MathArena): hard math, too few questions for small differences
  mmlu500   500 random non-math questions of the MMLU-Pro test split: knowledge and reasoning outside the training task
The random picks use a fixed seed. Answers are graded with rewards.py, except mmlu500 (the letter in the last \\boxed{}).
"""

from __future__ import annotations

import argparse
import random
import re
from pathlib import Path

MATH = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
CHOICE = "\n\nPlease reason step by step, and put the letter of the correct option within \\boxed{}."
SEED = 20261226


def row(question: str, answer: str, source: str, index: int, **extra) -> dict:
    return {"data_source": source, "prompt": [{"role": "user", "content": question}], "ability": source,
            "reward_model": {"style": "rule", "ground_truth": str(answer)}, "extra_info": {"index": index, **extra}}


def build(out: Path) -> None:
    import pandas as pd
    from datasets import load_dataset

    sets = {}
    sets["math500"] = [row(r["problem"].strip() + MATH, r["answer"], "math_verify", i)
                       for i, r in enumerate(load_dataset("HuggingFaceH4/MATH-500", split="test"))]
    data = load_dataset("openai/gsm8k", "main", split="test")
    sets["gsm8k500"] = [row(data[i]["question"].strip() + MATH, data[i]["answer"].split("####")[-1].strip().replace(",", ""), "math_verify", i)
                        for i in sorted(random.Random(SEED).sample(range(len(data)), 500))]
    sets["aime60"] = [row(r["problem"].strip() + MATH, r["answer"], "math_verify", 1000 * year + int(r["problem_idx"]))
                      for year in (2025, 2026) for r in load_dataset(f"MathArena/aime_{year}", split="train")]
    data = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    pick = sorted(random.Random(SEED).sample([i for i, c in enumerate(data["category"]) if c != "math"], 500))
    sets["mmlu500"] = [row(data[i]["question"].strip() + "\n\n" + "\n".join(f"{'ABCDEFGHIJ'[k]}. {o}" for k, o in enumerate(data[i]["options"])) + CHOICE,
                           data[i]["answer"], "choice_letter", i, category=data[i]["category"]) for i in pick]
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in sets.items():
        want = 60 if name == "aime60" else 500
        if len(rows) != want or len({r["extra_info"]["index"] for r in rows}) != want:
            raise SystemExit(f"{name}: {len(rows)} questions, expected {want} different ones")
        pd.DataFrame(rows).to_parquet(out / f"{name}.parquet")
        print(f"{name}: {len(rows)} questions")


def words(prompt) -> set[str]:
    text = " ".join(m["content"] for m in prompt if m["role"] == "user").replace(MATH, "").replace(CHOICE, "")
    return set(re.findall(r"[a-z]+|\d+", text.lower()))


def overlap(train: Path, files: list[Path], limit: float) -> None:
    import pandas as pd

    known = [words(p) for p in pd.read_parquet(train)["prompt"]]
    where: dict[str, list[int]] = {}
    for i, item in enumerate(known):
        for w in item:
            where.setdefault(w, []).append(i)
    for path in files:
        skip = []
        for i, prompt in enumerate(pd.read_parquet(path)["prompt"]):
            item, common = words(prompt), {}
            for w in item:
                for j in where.get(w, []):
                    common[j] = common.get(j, 0) + 1
            if any(n >= limit * max(len(item), len(known[j])) for j, n in common.items()):
                skip.append(i)
        print(f"{path.stem}: {len(skip)} near-copies of {len(known)} training questions; --skip-rows {','.join(map(str, skip)) or '(none)'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("build")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("overlap")
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--limit", type=float, default=0.9, help="shared words over the words of the longer question")
    p.add_argument("files", type=Path, nargs="+")
    args = ap.parse_args()
    build(args.out) if args.command == "build" else overlap(args.train, args.files, args.limit)


if __name__ == "__main__":
    main()
