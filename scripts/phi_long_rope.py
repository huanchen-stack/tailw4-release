#!/usr/bin/env python3
"""Make a local copy of a Phi-3/Phi-4-mini checkpoint that uses the long LongRoPE factors at every length.

vLLM picks the long factors once max_model_len exceeds the original context (4,096), for every request. The transformers
model in the FSDP2 trainer picks them per batch: a batch whose positions stay within 4,096 gets the short factors. The
trainer would then score short answers with a slightly different model from the one that sampled them. In the copy both
lists are the long one, so the trainer agrees with vLLM. The weights are linked, not copied.

    python scripts/phi_long_rope.py SNAPSHOT_DIR OUT_DIR
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    source, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    config = json.loads((source / "config.json").read_text())
    scaling = config.get("rope_scaling") or config.get("rope_parameters") or {}
    if scaling.get("type", scaling.get("rope_type")) != "longrope":
        raise SystemExit(f"{source}: not a longrope model")
    different = sum(a != b for a, b in zip(scaling["short_factor"], scaling["long_factor"], strict=True))
    scaling["short_factor"] = list(scaling["long_factor"])
    out.mkdir(parents=True)  # refuses an existing copy
    for path in source.iterdir():
        if path.name != "config.json":
            (out / path.name).symlink_to(path.resolve())
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"{out}: {different} of {len(scaling['long_factor'])} short factors replaced")


if __name__ == "__main__":
    main()
