"""Reward for Knights-and-Knaves puzzles (data_source ``knights_knaves``), used in training and evaluation.

An answer scores 1 if it gives every person exactly the right role, otherwise 0. As for Big-Math, only a finished answer
counts: what follows ``</think>``, or a text that ends with its ``<answer>`` tag. There is no partial or format credit.

    export REWARD_FN=$PWD/scripts/logic_rewards.py     # picked up by the training recipes in the verl fork
"""

from __future__ import annotations

import json
import re

SOURCE = "knights_knaves"


def final_answer(text: str) -> str | None:
    """Same rule as ``final_answer`` in the verl fork's rewards.py, without the LaTeX box."""
    _, thought, tail = text.rpartition("</think>")
    if not thought and not tail.rstrip().lower().endswith("</answer>"):
        return None
    lowered = tail.lower()
    end = lowered.rfind("</answer>")
    start = lowered.rfind("<answer>", 0, end) if end >= 0 else -1
    if start >= 0:
        return tail[start + len("<answer>") : end]
    return tail if thought else None


def right(answer: str, gold: dict) -> bool:
    """``gold`` = {"roles": [truthful, lying], "people": {name: role}}."""
    roles = "|".join(re.escape(r) for r in gold["roles"])
    text = re.sub(r"[*_`]", "", answer)
    for name, role in gold["people"].items():
        # "Emma is a knight", "Emma: knight", "Emma = knight"; a copied "knight/knave" or "knight or knave" doesn't count
        said = re.findall(rf"\b{re.escape(name)}\b\s*(?:is\b|:|=|-|→|->)?\s*(?:an?\b|the\b)?\s*({roles})\b(?!\s*(?:/|or\b))",
                          text, re.IGNORECASE)
        if not said or any(s.lower() != role for s in said):
            return False
    return True


def compute_score(data_source: str, solution_str: str, ground_truth: str, extra_info: dict | None = None) -> dict[str, float]:
    del extra_info
    if data_source != SOURCE:
        raise ValueError(f"logic_rewards.py only grades {SOURCE}, got {data_source}")
    answer = final_answer(solution_str)
    score = float(answer is not None and right(answer, json.loads(ground_truth)))
    return {"score": score, "accuracy": score}
