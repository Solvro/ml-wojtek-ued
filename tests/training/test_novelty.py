import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from brax.training import types
from brax.training.acme import running_statistics, specs

from config.schema import ModeConfig
from training.novelty import Coverage, sample_pairs


def coverage(window: int = 4) -> Coverage:
    mode = ModeConfig(novelty_window=window, novelty_components=[2, 3])
    return Coverage(mode)


def levels(centre: float, n: int = 2, seed: int = 0) -> jax.Array:
    rng = np.random.default_rng(seed)
    return jnp.asarray(centre + rng.normal(size=(n, 32, 3)), jnp.float32)


def test_the_first_call_seeds_the_window() -> None:
    cov = coverage()
    novelty = cov.score(levels(0.0), False, jax.random.key(0))
    assert novelty.shape == (2,)
    assert cov.pairs is not None and cov.pairs.shape == (2, 32, 3)
    assert 2 <= cov.components <= 3


def test_explored_levels_are_scored_but_not_added() -> None:
    cov = coverage()
    cov.score(levels(0.0), False, jax.random.key(0))
    near = cov.score(levels(0.0, seed=1), False, jax.random.key(1))
    far = cov.score(levels(10.0), False, jax.random.key(2))
    assert (far > near.max()).all()
    assert cov.pairs is not None and cov.pairs.shape[0] == 2


def test_trained_levels_are_scored_before_they_join_the_window() -> None:
    cov = coverage()
    cov.score(levels(0.0), False, jax.random.key(0))
    before = cov.score(levels(10.0), True, jax.random.key(1))
    after = cov.novelty(levels(10.0, seed=1))
    assert (after < before.min()).all()


def test_the_window_keeps_the_latest_levels() -> None:
    cov = coverage(window=3)
    batches = [levels(10.0 * i, seed=i) for i in range(3)]
    for i, batch in enumerate(batches):
        cov.add(batch, jax.random.key(i))
    assert cov.pairs is not None
    expected = jnp.concatenate(batches)[-3:]
    np.testing.assert_array_equal(cov.pairs, expected)


def test_novelty_needs_a_fit_window() -> None:
    with pytest.raises(ValueError, match="add levels first"):
        coverage().novelty(levels(0.0))


def test_pairs_come_from_their_own_lane_normalized() -> None:
    lanes, envs_per_lane, steps = 3, 4, 5
    lane = np.repeat(np.arange(lanes, dtype=np.float32), envs_per_lane)
    state = np.broadcast_to(lane[:, None, None], (len(lane), steps, 2))
    action = -np.broadcast_to(lane[:, None, None], (len(lane), steps, 1))
    observation = {"state": jnp.asarray(state)}
    data = types.Transition(
        observation=observation,  # ty: ignore[invalid-argument-type]
        action=jnp.asarray(action),
        reward=jnp.zeros((len(lane), steps)),
        discount=jnp.ones((len(lane), steps)),
        next_observation=observation,  # ty: ignore[invalid-argument-type]
    )
    spec = {"state": specs.Array((2,), jnp.dtype("float32"))}
    normalizer = running_statistics.init_state(spec)
    normalizer = dataclasses.replace(
        normalizer, mean={"state": jnp.ones(2)}, std={"state": 2 * jnp.ones(2)}
    )
    pairs = sample_pairs(
        jax.random.key(0), normalizer, data, lanes=lanes, per_lane=7
    )
    assert pairs.shape == (lanes, 7, 3)
    index = np.arange(lanes, dtype=np.float32)[:, None]
    np.testing.assert_allclose(
        pairs[..., 0], np.broadcast_to((index - 1) / 2, (3, 7))
    )
    np.testing.assert_allclose(pairs[..., 2], np.broadcast_to(-index, (3, 7)))
