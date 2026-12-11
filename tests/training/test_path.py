from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from training.budget import run_iterations
from training.path import PathHeads, easiest, switch_iteration

Compose = Callable[..., Any]


def heads_of(n: int, capacity: int) -> PathHeads:
    heads = PathHeads(capacity, (2,))
    ids = np.arange(n, dtype=np.int64)
    levels = np.stack([ids, ids], axis=1).astype(float)
    heads.push(levels, ids, ids - 1, np.zeros(n, dtype=np.int64))
    return heads


def test_heads_push_drops_the_oldest_past_capacity() -> None:
    heads = heads_of(5, 3)
    np.testing.assert_array_equal(heads.level_ids, [2, 3, 4])
    np.testing.assert_array_equal(heads.parent_ids, [1, 2, 3])
    np.testing.assert_array_equal(heads.levels[:, 0], [2, 3, 4])
    assert np.isnan(heads.last_return).all() and len(heads) == 3
    heads.drop(np.array([0, 2]))
    np.testing.assert_array_equal(heads.level_ids, [3])


def test_heads_stuck_after_patience_replays_without_mastery() -> None:
    heads = heads_of(3, 3)
    idx = np.array([2, 0])
    mastered = np.array([False, True])
    stuck = heads.record(idx, np.array([1.0, 2.0]), mastered, 2)
    assert not stuck.any()
    stuck = heads.record(idx, np.array([3.0, 4.0]), mastered, 2)
    # a mastered head is never stuck; patience counts replays
    np.testing.assert_array_equal(stuck, [True, False])
    np.testing.assert_array_equal(heads.visits, [2, 0, 2])
    np.testing.assert_array_equal(heads.last_return[[0, 2]], [4.0, 3.0])


def test_heads_stats() -> None:
    assert PathHeads(4, (2,)).stats() == {}
    heads = heads_of(2, 4)
    heads.push(np.zeros((1, 2)), np.array([9]), np.array([0]), np.array([3]))
    assert heads.stats() == {
        "path_heads": 3.0,
        "path_depth_mean": 1.0,
        "path_depth_max": 3.0,
    }


def test_easiest_takes_a_quarter_of_the_lanes_from_the_mastered() -> None:
    mastered = np.array([1, 1, 1, 0, 1, 0, 0, 0], dtype=bool)
    ease = np.array([5.0, 9.0, 1.0, 99.0, 7.0, 0.0, 0.0, 0.0])
    # 8 lanes: two bases, the mastered lanes easiest by `ease`
    np.testing.assert_array_equal(
        easiest(mastered, ease), [4, 1, 4, 1, 4, 1, 4, 1]
    )
    one = np.array([0, 0, 1, 0], dtype=bool)
    np.testing.assert_array_equal(easiest(one, np.zeros(4)), [2, 2, 2, 2])
    assert easiest(np.zeros(4, dtype=bool), np.zeros(4)).size == 0


@pytest.mark.parametrize(
    ("switch", "expected"), [(0.0, 0), (0.4, 49), (1.0, None)]
)
def test_switch_iteration_is_a_share_of_the_budget(
    compose_cfg: Compose, switch: float, expected: int | None
) -> None:
    cfg = compose_cfg(
        "train", "mode=path", "name=t", f"mode.path_switch={switch}"
    )
    # Wojtek, 300M steps: 123 iterations of 256 x 32 x 300 steps
    assert run_iterations(cfg) == 123
    wanted = run_iterations(cfg) if expected is None else expected
    assert switch_iteration(cfg) == wanted
