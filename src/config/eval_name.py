"""Held-out eval names derived from the training checkpoint's basename."""

import re
from pathlib import Path


def is_snapshot(checkpoint: str) -> bool:
    return Path(checkpoint).suffix == ".snapshot"


def eval_name(checkpoint: str | None) -> str:
    if checkpoint is None:  # inspecting the eval config before choosing one
        return "eval"
    suffix = "eval" if is_snapshot(checkpoint) else "final_eval"
    return f"{Path(checkpoint).stem}_{suffix}"


def check_eval_name(checkpoint: str, name: str) -> None:
    if is_snapshot(checkpoint) and re.search(r"_seed\d+_final_eval$", name):
        raise ValueError(
            f"name={name} is reserved for final policy results; use "
            f"name={eval_name(checkpoint)} for this snapshot (the default)"
        )
