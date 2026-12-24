"""Could vLLM have preempted requests? Replays each rollout of a request trace against the KV cache size.

The run's vLLM does not record preemptions. Requests of one rollout decode in lockstep, so at response position f a live
request holds 3 state blocks plus ceil((prompt + f) / 528) attention blocks (Qwen3.5-4B). If the sum over live requests
stays below the pool, nothing was preempted; above it, vLLM had to preempt.

usage: python scripts/kv_check.py TRACE.jsonl --concurrency 16.2 [--batch 32] [--context 26624]
--concurrency is vLLM's own log line "Maximum concurrency for <context> tokens per request", from the log of the run
being checked: the training arms keep INT4 weights resident and have less KV cache than a plain BF16 engine.
"""

import argparse
import json
import math
import statistics

STATE_BLOCKS, BLOCK_TOKENS = 3, 528


def blocks(tokens: int) -> int:
    return STATE_BLOCKS + math.ceil(tokens / BLOCK_TOKENS)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--concurrency", type=float, required=True)
    ap.add_argument("--context", type=int, default=26624)
    args = ap.parse_args()
    pool = int(args.concurrency * blocks(args.context))

    prompt, length, order = {}, {}, []
    for line in open(args.trace):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row["event"] == "start":
            prompt[row["request_id"]] = row["prompt_tokens"]
            order.append(row["request_id"])
        elif row["event"] == "finish":
            length[row["request_id"]] = row["generation_tokens"]

    print(f"pool {pool} blocks")
    over_steps = 0
    rollouts = [order[i : i + args.batch] for i in range(0, len(order), args.batch)]
    for step, ids in enumerate(rollouts, 1):
        if len(ids) < args.batch or any(i not in length for i in ids):
            print(f"rollout {step}: incomplete, skipped")
            continue
        lengths = [length[i] for i in ids]
        need = {
            f: sum(blocks(prompt[i] + f) for i in ids if length[i] >= f)
            for f in range(BLOCK_TOKENS // 4, max(lengths) + 1, BLOCK_TOKENS // 4)
        }
        peak_at = max(need, key=need.get) if need else 0
        over = [f for f, n in need.items() if n > pool]
        over_steps += bool(over)
        note = f"  OVER from {min(over)} to {max(over)} tokens" if over else ""
        print(f"rollout {step}: mean {statistics.mean(lengths):.0f} max {max(lengths)} tokens, "
              f"peak {need.get(peak_at, 0)} blocks at {peak_at} ({need.get(peak_at, 0) / pool:.0%}){note}")
    print(f"{over_steps} of {len(rollouts)} rollouts exceeded the pool")


if __name__ == "__main__":
    main()
