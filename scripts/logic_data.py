#!/usr/bin/env python3
"""Knights-and-Knaves puzzles for training and held-out evaluation, in verl's parquet format.

The generator is reasoning-gym 0.1.25 (its version of the puzzles of Xie et al., arXiv 2410.23123, also used by Logic-RL,
arXiv 2502.14768). Every puzzle has one solution. A level is a range of group sizes, all equally frequent; 3-7 people is the
training mix of Logic-RL. Puzzles are never repeated, within a file or between train and validation.

    uv venv .venv-logic && VIRTUAL_ENV=.venv-logic uv pip install reasoning-gym==0.1.25 pandas pyarrow
    .venv-logic/bin/python scripts/logic_data.py --people 3-7 --out data/knights_knaves/p3-7
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from importlib.metadata import version
from pathlib import Path

SYSTEM = ("Solve the following logic puzzle step by step. Enclose the reasoning in <think>...</think> and the final answer "
          "in <answer>...</answer>.")
SEEDS = {"train": 20261226, "validation": 720261226}


def shape(statements, n: int):
    """The puzzle without names: two puzzles with the same statements are the same puzzle."""
    return n, json.dumps(statements)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--people", required=True, help="FIRST-LAST, sizes of the groups")
    ap.add_argument("--train", type=int, default=4096)
    ap.add_argument("--validation", type=int, default=1024)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    import pandas as pd
    from reasoning_gym.logic.knights_knaves import KnightsKnavesConfig, KnightsKnavesDataset

    first, last = (int(x) for x in args.people.split("-"))
    sizes = list(range(first, last + 1))
    args.out.mkdir(parents=True, exist_ok=True)
    seen: set = set()
    manifest = {"generator": f"reasoning-gym {version('reasoning-gym')}", "people": sizes, "system_prompt": SYSTEM, "files": {}}
    for split, size in (("validation", args.validation), ("train", args.train)):
        # Validation first, so it doesn't depend on how many training puzzles are asked for.
        sources = {n: KnightsKnavesDataset(KnightsKnavesConfig(n_people=n, seed=SEEDS[split] + 10**7 * n, size=10**7)) for n in sizes}
        at = dict.fromkeys(sizes, 0)
        rows = []
        for k in range(size):
            n = sizes[k % len(sizes)]
            while True:
                item = sources[n][at[n]]
                at[n] += 1
                meta = item["metadata"]
                key = shape(meta["statements"], n)
                if key not in seen:
                    seen.add(key)
                    break
            terms = meta["knight_knave_terms"]
            roles = [terms["knight"], terms["knave"]]
            people = {str(name): roles[0] if honest else roles[1] for name, honest in zip(meta["names"], meta["solution"], strict=True)}
            rows.append({
                "data_source": "knights_knaves",
                "prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": item["question"]}],
                "ability": "logic",
                "reward_model": {"style": "rule", "ground_truth": json.dumps({"roles": roles, "people": people})},
                "extra_info": {"split": split, "people": n, "source_index": at[n] - 1},
            })
        random.Random(SEEDS[split]).shuffle(rows)
        path = args.out / f"{split}.parquet"
        pd.DataFrame(rows).to_parquet(path, index=False)
        manifest["files"][split] = {"rows": len(rows), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                    "skipped_repeats": sum(at.values()) - len(rows)}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
