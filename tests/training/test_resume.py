import pickle
from collections.abc import Callable
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from config.schema import as_dict
from paper.runs import load_runs
from training import train as train_module
from training.buffer import LevelBuffer
from training.build import train_space
from training.context import KeyStream, Streams, TrainContext
from training.controls import ControlLanes, ControlState, DonorReference
from training.doraemon import Doraemon
from training.gmm import GMM
from training.novelty import Coverage
from training.path import PathHeads
from training.restart import check_request, replaces_curriculum
from training.rsdr import Rsdr, to_box
from training.state import Counters, TrainingState, save_state, state_schedule
from training.summary import SummaryWindow
from training.terrain_cl import TerrainLanes
from training.transition import TransitionModel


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
    rebuilt = {"latent_dim", "optimizer", "entropy_coef", "sample", "step"}
    z = jax.random.normal(jax.random.key(42), (2, a.latent_dim))
    keys = jax.random.split(jax.random.key(13), 2)
    theta, lp = a.sample(a.generator, z, keys)
    regret = jax.numpy.array([-0.5, 0.8])
    a.update(z, theta, lp, regret)
    live = vars(a).keys() - rebuilt
    for name in live:
        assert not eqx.tree_equal(getattr(a, name), getattr(b, name)), name
    b.restore(a.state())
    for name in live:
        assert eqx.tree_equal(getattr(a, name), getattr(b, name)), name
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


class LearnerProbe:
    """Exercise all three learner slots without building an environment."""

    def __init__(self, value: str) -> None:
        self.params = SimpleNamespace(policy=value)

    def state(self) -> str:
        return self.params.policy

    def restore(self, value: str) -> None:
        self.params.policy = value


def live_state(ctx: TrainContext) -> dict[str, Any]:
    """Only exempt fields rebuilt from configuration or derived from state."""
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
    values = {k: v for k, v in vars(ctx).items() if k not in rebuilt}
    for learner in ("student", "antagonist", "adversary"):
        values[learner] = values[learner].params.policy
    # the transition model's predictor and optimizer state
    values["transition"] = values["transition"].state()
    values["rng"] = ctx.rng.bit_generator.state
    for name, exempt in (
        ("next_key", set()),
        ("terrain", {"space"}),
        ("control", {"space", "columns", "replayed", "replay", "rule"}),
        ("coverage", {"window", "k_min", "k_max"}),
        ("doraemon", {"low", "high", "kl_bound", "success"}),
        ("path", {"capacity"}),
        ("rsdr", {"beta"}),
    ):
        owner = values.pop(name)
        for key in vars(owner).keys() - exempt:
            values[f"{name}.{key}"] = getattr(owner, key)
    values["next_key._key"] = np.asarray(
        jax.random.key_data(values["next_key._key"])
    )
    values["coverage.gmm"] = jax.tree.map(np.asarray, values["coverage.gmm"])
    return values


def test_context_state_coverage(
    compose_cfg: Callable[..., Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = compose_cfg("train", "mode=cl_scheduled", "name=coverage")
    space = train_space(cfg)

    def context(
        seed: int, control_state: ControlState | DonorReference | None = None
    ) -> TrainContext:
        # New context fields also start with distinct source and target values.
        args: dict[str, Any] = {
            f.name: f"{f.name}-{seed}" for f in fields(TrainContext)
        }
        rng = np.random.default_rng(seed)
        args.update(
            cfg=cfg,
            space=space,
            rng=rng,
            next_key=KeyStream(seed),
            env=SimpleNamespace(base=SimpleNamespace(_backend="jax")),
            terrain=TerrainLanes(space, rng, 2),
            control=ControlLanes(cfg, space, rng, control_state),
            coverage=Coverage(cfg.mode),
            transition=TransitionModel(3, 2, jax.random.key(seed)),
            doraemon=Doraemon(100.0, 0.005, 0.5),
            path=PathHeads(4, space.shape),
            rsdr=Rsdr(-20.0, np.random.default_rng(seed)),
        )
        teacher = args["doraemon"]
        teacher.restore((teacher.a + seed, teacher.b + seed, seed == 1))
        ids = np.arange(2, dtype=np.int64) + 10 * seed
        levels = np.full((2, *space.shape), seed / 10)
        args["path"].push(levels, ids, ids - 1, ids % 3, ids / 7)
        args["path"].visits += seed
        sampler = args["rsdr"]
        z, comps = sampler.sample(np.random.default_rng(seed), 16)
        sampler.update(z, comps, to_box(z)[:, 0])
        # every field apart, the step sizes and regularizers included
        sampler.restore({k: v + seed for k, v in sampler.state().items()})
        window = np.full((1, 2, 3), seed)
        gmm = GMM(*(jnp.full(2, seed + i) for i in range(3)))
        args["coverage"].restore((window, gmm, seed, seed / 10))
        for name in ("student", "antagonist", "adversary"):
            args[name] = LearnerProbe(args[name])
        return TrainContext(**args)

    parent = context(1)
    expected, fresh = live_state(parent), live_state(context(2))
    for key in expected:
        # Equal defaults would hide an omitted restore.
        assert pickle.dumps(expected[key]) != pickle.dumps(fresh[key]), key
    provenance = {"git_commit": "test", "git_dirty": False}
    save_state(
        tmp_path,
        parent,
        LevelBuffer(2),
        Counters(),
        0.0,
        SummaryWindow(),
        None,
        provenance,
    )
    (state_file,) = tmp_path.glob("*.state")
    cfg.resume = str(state_file)
    monkeypatch.setattr(
        train_module,
        "build",
        lambda cfg, control_state, fork_streams: context(2, control_state),
    )
    monkeypatch.setattr(train_module, "run_provenance", lambda *_: provenance)
    session = train_module.start_session(cfg, None, TrainingState.read(cfg))
    restored = live_state(session.ctx)
    for key, value in expected.items():
        np.testing.assert_equal(restored[key], value, err_msg=key)


@pytest.mark.parametrize(
    ("mode", "change", "replace"),
    [
        ("terrain_cl", "mode.buffer_size=3", False),
        ("cl_scheduled", "mode.schedule_start=.2", True),
        ("cl_matched", "mode.shuffle_every=0", True),
        ("cl_matched", "ppo.learning_rate=.001", False),
        ("accel_lp", "mode.replay_prob=.2", True),
        ("accel_lp", "ppo.learning_rate=.001", False),
        ("accel_lp", "level_space.n_edits=8", True),
        ("paired", "mode.bc=bi", False),
        ("paired", "mode.gen_entropy_coef=.02", True),
        ("accel", "mode.novelty_coef=.5", True),
        ("accel", "mode.novelty_window=8", False),
        ("accel_cenie", "mode.novelty_window=8", True),
        ("accel_cenie", "mode.novelty_components=[2,4]", True),
        ("accel_cenie", "ppo.learning_rate=.001", False),
        ("accel", "mode.transition_coef=1.5", True),
        ("plr", "mode.colearn_coef=.6", True),
        ("traced", "mode.colearn_coef=0", True),
        ("traced", "ppo.learning_rate=.001", False),
        ("terrain_cl", "mode.transition_coef=1.5", False),
        ("sfl", "mode.ncc_lr=.1", True),
        ("ncc", "mode.ncc_lr=.05", True),
        ("ncc", "mode.ncc_entropy_coef=.1", True),
        ("ncc", "mode.ncc_floor=1e-6", True),
        ("ncc", "ppo.learning_rate=.001", False),
        # without the teacher its settings are unused
        ("sfl", "mode.ncc_entropy_coef=.1", False),
        ("terrain_cl", "mode.ncc_lr=.1", False),
        ("doraemon", "mode.doraemon_kl_bound=.01", True),
        ("doraemon", "mode.doraemon_success=.6", True),
        ("doraemon", "mode.doraemon_init=50", True),
        ("doraemon", "ppo.learning_rate=.001", False),
        # other curricula do not read its settings
        ("dr", "mode.doraemon_kl_bound=.01", False),
        ("accel", "mode.replay_staleness=.5", True),
        ("plr", "mode.replay_temperature=.1", True),
        ("terrain_cl", "mode.replay_temperature=.1", False),
        ("path", "mode.path_switch=.5", True),
        ("path", "mode.path_patience=10", True),
        ("path", "mode.path_mastery=.6", True),
        ("path", "mode.path_fifo=1000", True),
        ("path", "mode.path_edits=2", True),
        ("path", "mode.replay_temperature=.3", True),
        ("path", "mode.generator_scale=.2", True),
        ("path", "level_space.edit_scale=.2", True),
        # its edit count is mode.path_edits
        ("path", "level_space.n_edits=8", False),
        ("path", "ppo.learning_rate=.001", False),
        ("accel", "mode.path_switch=.5", False),
        ("rsdr", "mode.rsdr_beta=-10", True),
        ("rsdr", "ppo.learning_rate=.001", False),
        ("doraemon", "mode.rsdr_beta=-10", False),
    ],
)
def test_same_mode_curriculum_changes(
    compose_cfg: Callable[..., Any], mode: str, change: str, replace: bool
) -> None:
    parent = compose_cfg("train", f"mode={mode}", "name=parent")
    child = compose_cfg("train", f"mode={mode}", "name=child", change)
    assert replaces_curriculum(as_dict(parent), child) is replace


def test_a_parent_saved_before_cenie_ran_without_novelty(
    compose_cfg: Callable[..., Any],
) -> None:
    parent = as_dict(compose_cfg("train", "mode=accel", "name=parent"))
    for key in [k for k in parent["mode"] if k.startswith("novelty_")]:
        del parent["mode"][key]
    accel = compose_cfg("train", "mode=accel", "name=child")
    cenie = compose_cfg("train", "mode=accel_cenie", "name=child")
    assert not replaces_curriculum(parent, accel)
    assert replaces_curriculum(parent, cenie)


def test_a_parent_saved_before_traced_ran_without_it(
    compose_cfg: Callable[..., Any],
) -> None:
    parent = as_dict(compose_cfg("train", "mode=accel", "name=parent"))
    del parent["mode"]["transition_coef"], parent["mode"]["colearn_coef"]
    accel = compose_cfg("train", "mode=accel", "name=child")
    traced = compose_cfg("train", "mode=traced", "name=child")
    assert not replaces_curriculum(parent, accel)
    assert replaces_curriculum(parent, traced)


def test_a_parent_saved_before_ncc_ran_without_it(
    compose_cfg: Callable[..., Any],
) -> None:
    parent = as_dict(compose_cfg("train", "mode=sfl", "name=parent"))
    for key in [k for k in parent["mode"] if k.startswith("ncc_")]:
        del parent["mode"][key]
    sfl = compose_cfg("train", "mode=sfl", "name=child")
    ncc = compose_cfg("train", "mode=ncc", "name=child")
    assert not replaces_curriculum(parent, sfl)
    assert replaces_curriculum(parent, ncc)


def test_a_parent_saved_before_the_replay_settings_replayed_at_0_3(
    compose_cfg: Callable[..., Any],
) -> None:
    parent = as_dict(compose_cfg("train", "mode=accel", "name=parent"))
    del parent["mode"]["replay_temperature"], parent["mode"]["replay_staleness"]
    accel = compose_cfg("train", "mode=accel", "name=child")
    stale = compose_cfg(
        "train", "mode=accel", "name=child", "mode.replay_staleness=.5"
    )
    assert not replaces_curriculum(parent, accel)
    assert replaces_curriculum(parent, stale)


@pytest.mark.parametrize(
    ("every", "replace"), [(1, False), (0, True), (5, True)]
)
def test_a_fork_reads_a_missing_shuffle_every_as_1(
    compose_cfg: Callable[..., Any], every: int, replace: bool
) -> None:
    parent = as_dict(compose_cfg("train", "mode=cl_matched", "name=parent"))
    del parent["mode"]["shuffle_every"]
    fork = compose_cfg(
        "train",
        "mode=cl_matched",
        "name=child",
        "fork_from=state",
        f"mode.shuffle_every={every}",
    )
    check_request(parent, fork)
    assert replaces_curriculum(parent, fork) is replace


@pytest.mark.parametrize("mode", ["cl_matched", "dr"])
def test_a_resume_refuses_a_missing_shuffle_every(
    compose_cfg: Callable[..., Any], mode: str
) -> None:
    parent = as_dict(compose_cfg("train", f"mode={mode}", "name=parent"))
    child = compose_cfg("train", f"mode={mode}", "name=parent", "resume=state")
    check_request(parent, child)
    del parent["mode"]["shuffle_every"]
    with pytest.raises(
        ValueError, match=r"\(mode\.shuffle_every: '<missing>' -> 1\)"
    ):
        check_request(parent, child)
