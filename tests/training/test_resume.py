import pickle
from collections.abc import Callable
from dataclasses import fields
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest

from config.schema import as_dict
from paper.runs import load_runs
from training.buffer import LevelBuffer
from training.build import train_space
from training.context import KeyStream, Streams, TrainContext
from training.controls import ControlLanes
from training.restart import check_request, replaces_curriculum
from training.state import TrainingState, state_schedule
from training.terrain_cl import TerrainLanes


def test_training_state_defaults(compose_cfg: Callable[..., Any]) -> None:
    cfg = compose_cfg("train", "mode=dr", "name=t")
    assert cfg.state_fractions == [0.25, 0.5, 0.75]
    assert cfg.resume is cfg.fork_from is None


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
        ("seed=13", "seed"),
        ("name=parent", "name"),
        ("name=ued_go1_terrain_cl_seed1", "_fork_<intervention>"),
    ],
)
def test_refused_forks(
    compose_cfg: Callable[..., Any], override: str, reason: str
) -> None:
    parent = compose_cfg("train", "mode=terrain_cl", "name=parent")
    child = compose_cfg(
        "train", "mode=terrain_cl", "name=child", "fork_from=state", override
    )
    with pytest.raises(ValueError, match=reason):
        check_request(as_dict(parent), child)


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
    child = compose_cfg(
        "train", "mode=paired", "name=b", "fork_from=state", override
    )
    check_request(as_dict(parent), child)
    assert replaces_curriculum(as_dict(parent), child) == override.startswith(
        "mode="
    )


def test_paper_skips_the_fork_evaluation(
    compose_cfg: Callable[..., Any], tmp_path: Path
) -> None:
    parent = compose_cfg(
        "train", "mode=terrain_cl", "name=ued_go1_terrain_cl_seed0"
    )
    fork = compose_cfg(
        "train",
        "mode=terrain_cl",
        f"name={parent.name}_fork_lower_lr",
        "fork_from=state",
    )
    check_request(as_dict(parent), fork)
    for name in (parent.name, fork.name):
        (tmp_path / f"{name}_final_eval.json").write_text("{}")
        np.savez(tmp_path / f"{name}_final_eval.npz")
    runs = load_runs(tmp_path, "go1", "ued_go1")
    assert [(run.method, run.seed) for run in runs] == [("terrain_cl", 0)]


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
    assert set(vars(a)) == {"generator", "opt_state"} | {
        "latent_dim",
        "optimizer",
        "entropy_coef",
        "sample",
        "step",
    }
    z = jax.random.normal(jax.random.key(42), (2, a.latent_dim))
    keys = jax.random.split(jax.random.key(13), 2)
    theta, lp = a.sample(a.generator, z, keys)
    regret = jax.numpy.array([-0.5, 0.8])
    a.update(z, theta, lp, regret)
    b.restore(a.state())
    assert a.update(z, theta, lp, regret) == b.update(z, theta, lp, regret)
    assert a.state() == b.state()


def test_strict_restart_reports_all_differences(
    compose_cfg: Callable[..., Any],
) -> None:
    parent = compose_cfg("train", "mode=terrain_cl", "name=parent")
    child = compose_cfg(
        "train",
        "mode=dr",
        "name=parent",
        "resume=state",
        "seed=3",
        "checkpoint_dir=other",
        "state_fractions=[]",
    )
    with pytest.raises(ValueError) as error:
        check_request(as_dict(parent), child)
    for difference in (
        "seed: 0 -> 3",
        "mode.curriculum: 'terrain_cl' -> 'dr'",
        "state_fractions: [0.25, 0.5, 0.75] -> []",
    ):
        assert difference in str(error.value)
    assert "checkpoint_dir" not in str(error.value)


def test_conflicting_requests_fail_before_reading(
    compose_cfg: Callable[..., Any],
) -> None:
    cfg = compose_cfg(
        "train", "mode=dr", "name=test", "resume=missing", "fork_from=other"
    )
    with pytest.raises(ValueError, match="only one"):
        TrainingState.read(cfg)


@pytest.mark.parametrize("data", [b"", b"foreign", pickle.dumps(42)])
def test_bad_state_names_path(
    compose_cfg: Callable[..., Any], tmp_path: Path, data: bytes
) -> None:
    path = tmp_path / "input.state"
    path.write_bytes(data)
    cfg = compose_cfg("train", "mode=dr", "name=t", f"resume={path}")
    with pytest.raises((TypeError, ValueError), match=f"resume={path}"):
        TrainingState.read(cfg)


def test_context_state_coverage(compose_cfg: Callable[..., Any]) -> None:
    """Classify every live field when adding a curriculum or stateful owner."""
    saved = {
        "student",
        "antagonist",
        "adversary",
        "rng",
        "next_key",
        "children",
        "child_parent_ids",
        "terrain",
        "control",
    }
    rebuilt = {
        "cfg",
        "env",
        "space",
        "layout",
        "assemble",
        "reset",
        "eval_reset",
        "unroll",
        "eval_unroll",
    }
    assert {field.name for field in fields(TrainContext)} == saved | rebuilt
    cfg = compose_cfg("train", "mode=cl_scheduled", "name=t")
    space, rng = train_space(cfg), np.random.default_rng(1)
    assert set(vars(KeyStream(0))) == {"_key"}
    assert set(vars(TerrainLanes(space, rng, 2))) == {"rows", "columns"} | {
        "space"
    }
    # The control rebuilds its runtime arrays and callable from state/config.
    assert set(vars(ControlLanes(cfg, space, rng))) == {"state"} | {
        "columns",
        "replayed",
        "replay",
        "space",
        "rule",
    }


@pytest.mark.parametrize(
    ("mode", "change", "replace"),
    [
        ("terrain_cl", "mode.buffer_size=3", False),
        ("cl_scheduled", "mode.schedule_start=.2", True),
        ("accel_lp", "mode.replay_prob=.2", True),
        ("accel_lp", "ppo.learning_rate=.001", False),
        ("accel_lp", "level_space.n_edits=8", True),
        ("paired", "mode.bc=bi", False),
        ("paired", "mode.gen_entropy_coef=.02", True),
    ],
)
def test_same_mode_curriculum_changes(
    compose_cfg: Callable[..., Any], mode: str, change: str, replace: bool
) -> None:
    parent = compose_cfg("train", f"mode={mode}", "name=parent")
    child = compose_cfg("train", f"mode={mode}", "name=child", change)
    assert replaces_curriculum(as_dict(parent), child) is replace
