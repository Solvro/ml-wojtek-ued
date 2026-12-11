import numpy as np

from config.hfield_config import HFieldConfig
from hfield.level_space import (
    PARAMS,
    SHAPE_PARAMS,
    ParamSpace,
    make_level_space,
)


def test_grid_mutation_touches_at_most_n_edits_cells() -> None:
    space = make_level_space("grid", HFieldConfig(coarse_n=13), 3, 0.15)
    rng = np.random.default_rng(0)
    level = space.uniform(rng, 1)[0]
    child = space.mutate(level, rng, None)
    assert 0 < np.count_nonzero(child != level) <= 3
    assert np.abs(child - level).max() <= 0.15


def param_space() -> ParamSpace:
    space = make_level_space("param", HFieldConfig(), 2, 0.1)
    assert isinstance(space, ParamSpace)
    return space


def test_forward_edit_moves_difficulty_away_from_flat() -> None:
    space, rng = param_space(), np.random.default_rng(0)
    shape = np.array([p.name in SHAPE_PARAMS for p in PARAMS])
    flat = space.flat
    for level in space.uniform(rng, 200):
        child = space.forward(level, rng, 3)
        edited = child != level
        assert 0 < np.count_nonzero(edited) <= 3 and not edited[-1]
        genome, parent = child[: len(PARAMS)], level[: len(PARAMS)]
        assert np.all((genome >= 0) & (genome <= 1))
        assert np.abs(genome - parent).max() <= 0.1
        # a difficulty parameter only grows its distance from flat, on the
        # side it was on
        hard = ~shape
        assert np.all(
            np.abs(genome - flat)[hard] >= np.abs(parent - flat)[hard]
        )
        assert np.all((genome - flat)[hard] * (parent - flat)[hard] >= 0)


def test_forward_edit_leaves_flat_where_terrain_can_start() -> None:
    space, rng = param_space(), np.random.default_rng(1)
    level = np.append(space.flat, 0.5)
    moved = np.zeros(len(PARAMS), dtype=bool)
    either = np.zeros(len(PARAMS), dtype=bool)
    for _ in range(200):
        child = space.forward(level, rng, len(PARAMS))
        delta = child[: len(PARAMS)] - space.flat
        moved |= delta > 0
        either |= delta < 0
    # features absent at flat (roughness, gaps, blocks) only appear; an
    # interior flat (slope, step height) and the shapes go either way
    at_zero = space.flat == 0.0
    assert moved.all()
    assert not either[at_zero].any() and either[~at_zero].all()
