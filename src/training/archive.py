"""QD's capability-axis MAP-Elites archive (`mode=qd`): a level's cell is
its dominant capability axis (`AXES`), that axis' magnitude bin and a
background bin of the other axes' summed magnitudes; each cell keeps up to
`cell_size` levels by learnability on the stored success. Children:
stepping stones one bin up an axis, crossovers of two mastered levels.
A learned descriptor (`training/descriptor.py`) maps levels to the same
layout, a latent slot in the place of an axis."""

from typing import TYPE_CHECKING

import numpy as np

from hfield.level_space import AXES, PARAMS, SHAPE_PARAMS, ParamSpace
from training.buffer import rank_weights, with_staleness

if TYPE_CHECKING:
    from training.descriptor import LearnedDescriptor

FLAT = np.array([p.flat for p in PARAMS])
AXIS_INDEX = np.array([index for _, index, _ in AXES])
AXIS_END = np.array([end for _, _, end in AXES])
SHAPE_INDEX = np.array(
    [i for i, p in enumerate(PARAMS) if p.name in SHAPE_PARAMS]
)
# background bins: summed magnitude of the other axes in [0, 1/3), [1/3,
# 2/3), [2/3, ...)
BACKGROUND = 3
# float error must not drop a child stepped from a bin edge back a bin
EDGE = 1e-9


def magnitudes(levels: np.ndarray) -> np.ndarray:
    """(n, len(AXES)): each axis' distance from flat on its parameter, as
    the share of the way to the face its `axis/<name>` eval ramp ends at,
    0 on the parameter's other side."""
    genome = levels[:, AXIS_INDEX]
    flat = FLAT[AXIS_INDEX]
    return np.clip((genome - flat) / (AXIS_END - flat), 0.0, 1.0)


def describe(levels: np.ndarray, bins: int) -> np.ndarray:
    """Each level's cell: (axis x bins + magnitude bin) x BACKGROUND +
    background bin."""
    m = magnitudes(levels)
    axis = m.argmax(axis=1)
    own = m[np.arange(len(m)), axis]
    magnitude = np.minimum(np.floor(own * bins + EDGE), bins - 1)
    rest = np.floor((m.sum(axis=1) - own) * BACKGROUND)
    rest = np.minimum(rest, BACKGROUND - 1)
    return ((axis * bins + magnitude) * BACKGROUND + rest).astype(np.int64)


def stepping_stone(
    space: ParamSpace,
    level: np.ndarray,
    axis: int,
    bins: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """`level` one magnitude bin further from flat on `axis`, plus a
    U(-edit_scale, edit_scale) edit of one shape parameter."""
    child = level.copy()
    index = AXIS_INDEX[axis]
    child[index] += (AXIS_END[axis] - FLAT[index]) / bins
    shape = rng.choice(SHAPE_INDEX)
    child[shape] += rng.uniform(-space.edit_scale, space.edit_scale)
    child[: len(PARAMS)] = np.clip(child[: len(PARAMS)], 0.0, 1.0)
    return child


def crossover(
    a: np.ndarray, b: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Per feature parameter the parent's value that is further from flat
    (both parents' hardest features), shape parameters from a random parent,
    the noise seed of `a`."""
    m = magnitudes(np.stack([a, b]))
    strength = np.zeros((2, len(PARAMS)))
    # a signed parameter's two axes: only one side is non-zero
    np.add.at(strength.T, AXIS_INDEX, m.T)
    child = a.copy()
    take_b = strength[1] > strength[0]
    if rng.random() < 0.5:
        take_b[SHAPE_INDEX] = True
    child[: len(PARAMS)][take_b] = b[: len(PARAMS)][take_b]
    return child


def uniform_crossover(
    a: np.ndarray, b: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Each parameter from a random parent, the noise seed of `a`."""
    child = a.copy()
    take_b = rng.random(len(PARAMS)) < 0.5
    child[: len(PARAMS)][take_b] = b[: len(PARAMS)][take_b]
    return child


class Archive:
    """`len(AXES) x bins x BACKGROUND` cells of `cell_size` slots; a slot's
    cell is `slot // cell_size`. Per level: its run-unique ID, its parent's
    (-1: fresh), its latest success p (fitness p(1 - p)), visits and latest
    visit iteration. Cells come from `describe` without a learned
    descriptor."""

    # an archive pickled before learned descriptors has none
    descriptor: "LearnedDescriptor | None" = None

    def __init__(
        self,
        bins: int,
        cell_size: int,
        descriptor: "LearnedDescriptor | None" = None,
    ) -> None:
        self.bins = bins
        self.cell_size = cell_size
        self.descriptor = descriptor
        self.clear()

    def clear(self) -> None:
        slots = len(AXES) * self.bins * BACKGROUND * self.cell_size
        self.levels = np.zeros((slots, len(PARAMS) + 1))
        self.filled = np.zeros(slots, dtype=bool)
        self.level_ids = np.full(slots, -1, dtype=np.int64)
        self.parent_ids = np.full(slots, -1, dtype=np.int64)
        self.success = np.zeros(slots)
        self.visits = np.zeros(slots, dtype=np.int64)
        self.last_seen = np.zeros(slots)

    def __len__(self) -> int:
        return int(self.filled.sum())

    @property
    def fitness(self) -> np.ndarray:
        return self.success * (1.0 - self.success)

    def cells(self, slots: np.ndarray) -> np.ndarray:
        return slots // self.cell_size

    def axes(self, slots: np.ndarray) -> np.ndarray:
        return self.cells(slots) // (self.bins * BACKGROUND)

    def describe(self, levels: np.ndarray) -> np.ndarray:
        if self.descriptor is None:
            return describe(levels, self.bins)
        return self.descriptor.describe(levels)

    def rebuild(self) -> None:
        """Re-describe every level; each cell keeps its `cell_size`
        fittest, with their IDs, success and visits."""
        filled = np.flatnonzero(self.filled)
        cells = self.describe(self.levels[filled])
        order = np.lexsort((-self.fitness[filled], cells))
        old, cells = filled[order], cells[order]
        rank = np.arange(len(cells)) - np.searchsorted(cells, cells)
        keep = rank < self.cell_size
        new = cells[keep] * self.cell_size + rank[keep]
        names = (
            "levels",
            "filled",
            "level_ids",
            "parent_ids",
            "success",
            "visits",
            "last_seen",
        )
        kept = {name: getattr(self, name)[old[keep]] for name in names}
        self.clear()
        for name, values in kept.items():
            getattr(self, name)[new] = values

    def add(
        self,
        levels: np.ndarray,
        success: np.ndarray,
        ids: np.ndarray,
        parent_ids: np.ndarray,
        now: int,
    ) -> int:
        """Insert scored levels in turn: into a free slot of their cell, else
        over its lowest-fitness level when fitter. Returns how many went in."""
        inserted = 0
        for i, cell in enumerate(self.describe(levels)):
            first = cell * self.cell_size
            slots = np.arange(first, first + self.cell_size)
            free = slots[~self.filled[slots]]
            if len(free):
                slot = free[0]
            else:
                slot = slots[np.argmin(self.fitness[slots])]
                if success[i] * (1 - success[i]) <= self.fitness[slot]:
                    continue
            self.levels[slot] = levels[i]
            self.filled[slot] = True
            self.level_ids[slot] = ids[i]
            self.parent_ids[slot] = parent_ids[i]
            self.success[slot] = success[i]
            self.visits[slot] = 1
            self.last_seen[slot] = now
            inserted += 1
        return inserted

    def update(self, slots: np.ndarray, success: np.ndarray, now: int) -> None:
        """A replay's visits refresh each level's success."""
        self.success[slots] = success
        self.last_seen[slots] = now
        np.add.at(self.visits, slots, 1)

    def replay_p(
        self, slots: np.ndarray, now: int, temperature: float, staleness: float
    ) -> np.ndarray:
        """The level buffer's rule over `slots`: fitness rank weights mixed
        with staleness."""
        score_p = rank_weights(self.fitness[slots], temperature)
        return with_staleness(score_p, self.last_seen[slots], now, staleness)

    def sample(
        self,
        rng: np.random.Generator,
        n: int,
        now: int,
        temperature: float,
        staleness: float,
        balanced: bool,
    ) -> np.ndarray:
        """`n` slots with replacement. Balanced: each draw's axis uniform
        over `AXES` (an empty one: a uniform populated one), then by rank +
        staleness within that axis; else by rank + staleness over all."""
        filled = np.flatnonzero(self.filled)
        if not balanced:
            p = self.replay_p(filled, now, temperature, staleness)
            return rng.choice(filled, size=n, p=p)
        axes = self.axes(filled)
        populated = np.unique(axes)
        picked = rng.integers(len(AXES), size=n)
        empty = ~np.isin(picked, populated)
        picked[empty] = rng.choice(populated, size=int(empty.sum()))
        out = np.empty(n, dtype=np.int64)
        for axis in populated:
            lanes = picked == axis
            members = filled[axes == axis]
            p = self.replay_p(members, now, temperature, staleness)
            out[lanes] = rng.choice(members, size=int(lanes.sum()), p=p)
        return out

    def bin_slots(self, axis: int, magnitude: int) -> np.ndarray:
        """Filled slots of the axis' magnitude bin, every background bin."""
        first = (axis * self.bins + magnitude) * BACKGROUND * self.cell_size
        slots = np.arange(first, first + BACKGROUND * self.cell_size)
        return slots[self.filled[slots]]

    def cross_parents(
        self, mastery: float, rng: np.random.Generator
    ) -> tuple[int, int] | None:
        """Two mastered slots (success >= `mastery`) whose dominant axes
        differ and sit on different parameters (slope_up and slope_down
        cannot compound; a learned descriptor's slots need only differ):
        axis A uniform over the mastered axes, B over the rest, a uniform
        level of each. None without such a pair."""
        slots = np.flatnonzero(self.filled & (self.success >= mastery))
        axes = self.axes(slots)
        mastered = np.unique(axes)
        if not len(mastered):
            return None
        a = rng.choice(mastered)
        if self.descriptor is None:
            others = mastered[AXIS_INDEX[mastered] != AXIS_INDEX[a]]
        else:
            others = mastered[mastered != a]
        if not len(others):
            return None
        b = rng.choice(others)
        return rng.choice(slots[axes == a]), rng.choice(slots[axes == b])

    def frontier(self, mastery: float) -> np.ndarray:
        """Per axis the lowest magnitude bin that is empty or whose levels'
        mean success is below `mastery`; `bins` when every bin is
        mastered."""
        out = np.full(len(AXES), self.bins)
        for axis in range(len(AXES)):
            for magnitude in range(self.bins):
                slots = self.bin_slots(axis, magnitude)
                if not len(slots) or self.success[slots].mean() < mastery:
                    out[axis] = magnitude
                    break
        return out

    def stats(self, mastery: float) -> dict[str, float]:
        filled = np.flatnonzero(self.filled)
        out = {
            "qd/levels": float(len(filled)),
            "qd/filled_cells": float(len(np.unique(self.cells(filled)))),
            "qd/fitness_mean": float(self.fitness[filled].mean())
            if len(filled)
            else 0.0,
        }
        frontier = self.frontier(mastery)
        for (name, _, _), magnitude in zip(AXES, frontier, strict=True):
            out[f"qd/frontier/{name}"] = float(magnitude)
        return out
