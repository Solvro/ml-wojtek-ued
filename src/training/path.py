"""PATH (Liu & Chen 2026, "Active Curriculum Refinement for Reinforcement
Learning", arXiv 2608.26469; their BipedalWalker `run_warm` / `run_accel`).
Stage 1 (PATH:Random) grows paths of ever harder levels from easy sources
in a FIFO of path heads; stage 2 (PATH:Active, from `mode.path_switch` of
the budget) is ACCEL on the heads, editing only mastered levels."""

import math

import numpy as np

from config.schema import TrainConfig
from training.budget import iteration_steps

# a `PathHeads`' arrays with one entry per head
PER_HEAD = (
    "levels",
    "level_ids",
    "parent_ids",
    "visits",
    "depth",
    "last_return",
)


def switch_iteration(cfg: TrainConfig) -> int:
    """Stage 2's first iteration: the first that starts at or past
    `mode.path_switch` of the budget."""
    share = cfg.mode.path_switch * cfg.num_timesteps
    return math.ceil(share / iteration_steps(cfg))


def easiest(mastered: np.ndarray, ease: np.ndarray) -> np.ndarray:
    """Stage 2's edit bases (the authors' `base_levels=easy`), one per
    lane: the mastered lanes highest in `ease`, at most a quarter of the
    lanes (their 4 of 16 envs), repeated over the lanes; none when no lane
    is mastered."""
    lanes = np.flatnonzero(mastered)
    if not len(lanes):
        return lanes
    k = min(len(lanes), max(1, len(mastered) // 4))
    order = np.argsort(ease[lanes], kind="stable")
    return np.resize(lanes[order[-k:]], len(mastered))


class PathHeads:
    """Stage 1's FIFO of path heads: each one's run-unique level ID, its
    parent's (-1: a source), its replays since it entered, its forward
    edits from its source and its mean episodic return on its latest visit
    (NaN: none)."""

    def __init__(self, capacity: int, shape: tuple[int, ...]) -> None:
        self.capacity = capacity
        self.levels = np.zeros((0, *shape))
        self.level_ids = np.empty(0, dtype=np.int64)
        self.parent_ids = np.empty(0, dtype=np.int64)
        self.visits = np.empty(0, dtype=np.int64)
        self.depth = np.empty(0, dtype=np.int64)
        self.last_return = np.empty(0)

    def __len__(self) -> int:
        return len(self.levels)

    def push(
        self,
        levels: np.ndarray,
        ids: np.ndarray,
        parent_ids: np.ndarray,
        depth: np.ndarray,
        returns: np.ndarray | None = None,
    ) -> None:
        """Append new heads at the tail; past `capacity` the oldest
        leave."""
        n = len(levels)
        new = {
            "levels": levels,
            "level_ids": ids,
            "parent_ids": parent_ids,
            "visits": np.zeros(n, dtype=np.int64),
            "depth": depth,
            "last_return": np.full(n, np.nan) if returns is None else returns,
        }
        for name, values in new.items():
            joined = np.concatenate([getattr(self, name), values])
            setattr(self, name, joined[-self.capacity :])

    def drop(self, idx: np.ndarray) -> None:
        """Remove the heads at `idx`."""
        keep = np.ones(len(self), dtype=bool)
        keep[idx] = False
        for name in PER_HEAD:
            setattr(self, name, getattr(self, name)[keep])

    def record(
        self,
        idx: np.ndarray,
        returns: np.ndarray,
        mastered: np.ndarray,
        patience: int,
    ) -> np.ndarray:
        """Count a replay of the distinct heads at `idx` and keep their
        returns; which of them are stuck: not mastered after `patience`
        replays."""
        self.visits[idx] += 1
        self.last_return[idx] = returns
        return ~mastered & (self.visits[idx] >= patience)

    def stats(self) -> dict[str, float]:
        if not len(self):
            return {}
        return {
            "path_heads": float(len(self)),
            "path_depth_mean": float(self.depth.mean()),
            "path_depth_max": float(np.max(self.depth)),
        }
