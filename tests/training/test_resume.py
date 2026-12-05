import pickle
from collections.abc import Callable
from typing import Any

import jax
import numpy as np
import pytest

from config.schema import as_dict
from training.buffer import LevelBuffer
from training.build import train_space
from training.context import KeyStream, Streams
from training.state import is_fork, state_schedule
from training.terrain_cl import TerrainLanes


def test_training_state_defaults(compose_cfg: Callable[..., Any]) -> None:
    cfg = compose_cfg("train", "mode=dr", "name=t")
    assert cfg.state_fractions == [0.25, 0.5, 0.75]
    assert cfg.resume is None


def test_fraction_targets_cross_env_budget(
    compose_cfg: Callable[..., Any],
) -> None:
    cfg = compose_cfg(
        "train",
        "mode=dr",
        "name=t",
        "checkpoint_dir=here",
        "num_timesteps=105",
        "num_lanes=1",
        "envs_per_lane=1",
        "level_steps=20",
        "state_fractions=[1,.75,.5,.25,.25]",
    )
    assert state_schedule(cfg) == {2, 3, 4, 6}
    cfg.state_fractions = [float("nan")]
    with pytest.raises(ValueError, match="state_fractions"):
        state_schedule(cfg)


@pytest.mark.parametrize(
    ("override", "reason"),
    [
        ("robot=go1", "robot"),
        ("network.activation=tanh", "network"),
        ("arena.tiles=8", "arena"),
        ("level_space=grid", "level_space.kind"),
        ("num_lanes=4", "num_lanes"),
        ("envs_per_lane=2", "envs_per_lane"),
        ("level_steps=100", "level_steps"),
        ("mode=paired", "antagonist"),
    ],
)
def test_refused_forks(
    compose_cfg: Callable[..., Any], override: str, reason: str
) -> None:
    parent = compose_cfg("train", "mode=terrain_cl", "name=parent")
    child = compose_cfg("train", "mode=terrain_cl", "name=child", override)
    with pytest.raises(ValueError, match=reason):
        is_fork(as_dict(parent), child)


@pytest.mark.parametrize(
    "override",
    [
        "ppo.learning_rate=.001",
        "mode.student_entropy_coef=.02",
        "mode=cl_yoked",
        "mode=cl_matched",
        "mode=cl_static",
        "mode=cl_scheduled",
        "mode=dr",
    ],
)
def test_compatible_forks(
    compose_cfg: Callable[..., Any], override: str
) -> None:
    parent = compose_cfg("train", "mode=paired", "name=a")
    child = compose_cfg("train", "mode=paired", "name=b", override)
    assert is_fork(as_dict(parent), child)


def test_rng_round_trip() -> None:
    keys, rng = KeyStream(2), np.random.default_rng(42)
    keys()
    rng.uniform(size=7)
    saved = pickle.loads(pickle.dumps(Streams.capture(keys, rng)))
    fresh, other = KeyStream(999), np.random.default_rng(999)
    saved.restore(fresh, other)
    for _ in range(3):
        np.testing.assert_array_equal(
            jax.random.key_data(keys()), jax.random.key_data(fresh())
        )
        np.testing.assert_array_equal(
            rng.uniform(size=3), other.uniform(size=3)
        )


def test_buffer_round_trip_with_eviction() -> None:
    buffer = LevelBuffer(2)
    buffer.add(
        np.array([[0.2], [0.4], [0.9]]),
        np.array([3.0, 1.0, 2.0]),
        0,
        np.array([0.5, 0.2, 0.8]),
        np.array([10.0, 4.0, 7.0]),
        np.array([-1, 0, 0]),
    )
    restored = pickle.loads(pickle.dumps(buffer))
    a, b = np.random.default_rng(5), np.random.default_rng(5)
    np.testing.assert_equal(vars(restored), vars(buffer))
    np.testing.assert_array_equal(
        restored.sample(a, 2, 3), buffer.sample(b, 2, 3)
    )


def test_lane_round_trip(compose_cfg: Callable[..., Any]) -> None:
    cfg = compose_cfg("train", "mode=terrain_cl", "name=t")
    space = train_space(cfg)
    lanes = TerrainLanes(space, np.random.default_rng(1), 4)
    other = TerrainLanes(space, np.random.default_rng(2), 4)
    other.restore(pickle.loads(pickle.dumps(lanes.state())))
    np.testing.assert_array_equal(other.columns, lanes.columns)
    np.testing.assert_array_equal(other.rows, lanes.rows)
    np.testing.assert_array_equal(other.levels(), lanes.levels())


def test_adversary_state_continues_update(
    compose_cfg: Callable[..., Any],
) -> None:
    from training.adversary import Adversary

    cfg = compose_cfg("train", "mode=paired", "name=t")
    a, b = [Adversary(cfg.mode, (4,), jax.random.key(seed)) for seed in (1, 2)]
    z = jax.random.normal(jax.random.key(42), (2, a.latent_dim))
    keys = jax.random.split(jax.random.key(13), 2)
    theta, lp = a.sample(a.generator, z, keys)
    regret = jax.numpy.array([-0.5, 0.8])
    a.update(z, theta, lp, regret)
    b.restore(a.state())
    assert a.update(z, theta, lp, regret) == b.update(z, theta, lp, regret)
    assert a.state() == b.state()
