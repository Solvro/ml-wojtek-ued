import numpy as np
import pytest

from config.hfield_config import HFieldConfig
from hfield.level_space import AXES, ParamSpace
from training.archive import (
    BACKGROUND,
    FLAT,
    Archive,
    crossover,
    describe,
    magnitudes,
    stepping_stone,
)

BINS = 10


def level(**magnitude: float) -> np.ndarray:
    """A flat level with each named axis at its magnitude, as the
    `axis/<name>` eval ramp builds it."""
    genome = np.append(FLAT, 0.5)
    for name, index, end in AXES:
        if name in magnitude:
            genome[index] = FLAT[index] + (end - FLAT[index]) * magnitude[name]
    return genome


def cell(axis: int, magnitude: int, background: int) -> int:
    return (axis * BINS + magnitude) * BACKGROUND + background


@pytest.mark.parametrize(
    ("features", "expected"),
    [
        ({}, cell(0, 0, 0)),
        *[({name: 0.55}, cell(a, 5, 0)) for a, (name, _, _) in enumerate(AXES)],
        ({"stairs_down": 1.0}, cell(4, BINS - 1, 0)),
        ({"rough": 0.9, "gaps": 0.5}, cell(0, 9, 1)),
        ({"blocks": 0.5, "slope_up": 0.4, "rough": 0.4}, cell(6, 5, 2)),
    ],
)
def test_describe_bins_dominant_axis_magnitude_and_background(
    features: dict[str, float], expected: int
) -> None:
    assert describe(level(**features)[None], BINS)[0] == expected


def test_full_cell_replaces_its_least_fit_level_only_when_fitter() -> None:
    archive = Archive(BINS, 2)
    same = np.stack([level(gaps=0.15)] * 4)
    ids, parents = np.arange(4), np.full(4, -1)
    added = archive.add(same[:2], np.array([0.5, 1.0]), ids[:2], parents, 0)
    assert added == 2
    # p = 0.9 is fitter than the mastered level, p = 0 is not
    added = archive.add(same[2:], np.array([0.9, 0.0]), ids[2:], parents, 1)
    assert added == 1
    assert sorted(archive.level_ids[archive.filled]) == [0, 2]


def test_balanced_replay_shares_lanes_over_populated_axes() -> None:
    archive = Archive(BINS, 4)
    levels = np.stack(
        [level(rough=0.05)] + [level(gaps=g) for g in 0.1 * np.arange(1, 7)]
    )
    success = np.array([1.0] + [0.5] * 6)
    archive.add(levels, success, np.arange(7), np.full(7, -1), 0)
    rng = np.random.default_rng(0)
    shares = {}
    for balanced in (True, False):
        slots = archive.sample(rng, 4000, 1, 0.3, 0.3, balanced)
        shares[balanced] = np.mean(archive.axes(slots) == 0)
    # balanced: the one mastered rough level gets half the lanes, unbalanced
    # its rank and staleness share only
    assert shares[True] == pytest.approx(0.5, abs=0.03)
    assert shares[False] < 0.1


@pytest.mark.parametrize("axis", range(len(AXES)))
def test_stepping_stone_moves_exactly_one_bin_further(axis: int) -> None:
    space = ParamSpace(
        HFieldConfig(amplitude=0.3, coarse_n=13, pad_radius=0.55, pad_taper=0.2)
    )
    rng = np.random.default_rng(axis)
    name = AXES[axis][0]
    # bin edges and interiors below the top bin, over a background feature
    starts = np.concatenate([np.arange(1, BINS - 1), np.arange(BINS - 1) + 0.6])
    other = "gaps" if name == "blocks" else "blocks"
    parents = [level(**{name: s / BINS, other: 0.04}) for s in starts]
    children = [stepping_stone(space, p, axis, BINS, rng) for p in parents]
    np.testing.assert_array_equal(
        describe(np.stack(children), BINS),
        describe(np.stack(parents), BINS) + BACKGROUND,
    )


def test_frontier_is_each_axis_lowest_unmastered_or_empty_bin() -> None:
    archive = Archive(BINS, 4)
    levels = np.stack([level(rough=0.05), level(rough=0.15), level(gaps=0.05)])
    success = np.array([0.9, 0.2, 0.3])
    archive.add(levels, success, np.arange(3), np.full(3, -1), 0)
    frontier = archive.frontier(0.5)
    assert frontier[0] == 1 and frontier[5] == 0 and frontier[1] == 0


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ({"stairs_up": 0.8, "slope_up": 0.1}, {"gaps": 0.6, "slope_down": 0.2}),
        ({"rough": 0.5, "blocks": 0.3}, {"blocks": 0.45, "rough": 0.2}),
    ],
)
def test_crossover_holds_both_parents_hardest_features(
    a: dict[str, float], b: dict[str, float]
) -> None:
    parents = np.stack([level(**a), level(**b)])
    parents[1, -1] = 0.9
    child = crossover(parents[0], parents[1], np.random.default_rng(0))
    m = magnitudes(np.vstack([parents, child]))
    # a signed parameter keeps its harder side only
    expected = m[:2].max(axis=0)
    slope_up, slope_down = 1, 2
    if m[:2, slope_up].max() < m[:2, slope_down].max():
        expected[slope_up] = 0.0
    np.testing.assert_allclose(m[2], expected)
    assert child[-1] == parents[0, -1]
    background = describe(np.vstack([parents, child]), BINS) % BACKGROUND
    assert background[2] >= background[:2].max()


def test_cross_parents_need_mastered_axes_on_different_parameters() -> None:
    rng = np.random.default_rng(0)
    archive = Archive(BINS, 4)
    levels = np.stack(
        [level(slope_up=0.3), level(slope_down=0.3), level(gaps=0.3)]
    )
    archive.add(
        levels, np.array([0.9, 0.9, 0.1]), np.arange(3), np.full(3, -1), 0
    )
    # gaps is unmastered, slope_up and slope_down share the slope parameter
    assert archive.cross_parents(0.5, rng) is None
    archive.update(np.flatnonzero(archive.filled), np.full(3, 0.9), 1)
    for _ in range(20):
        pair = archive.cross_parents(0.5, rng)
        assert pair is not None
        axes = {AXES[a][0] for a in archive.axes(np.array(pair))}
        assert "gaps" in axes and len(axes) == 2
