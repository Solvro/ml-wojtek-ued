import json
import math
import pickle
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import numpy as np
import pytest

from config.schema import TrainConfig, as_dict
from evaluation.rollout import load_params
from robots.record import read_record
from training import curricula, snapshots
from training import train as train_module
from training.build import train_space
from training.controls import ControlLanes
from training.state import TrainingState
from training.student import Student
from training.summary import read_summary
from training.terrain_cl import TOP_ROW
from training.trace import (
    FALLS,
    LANE_KEYS,
    RSDR_MIXTURE,
    CurriculumTrace,
    TraceRecorder,
    load_trace,
    trace_path,
)

Compose = Callable[..., Any]

# the CPU smoke run: 2 levels x 16 envs, one 20-step unroll per iteration,
# 3 iterations
TINY = (
    "num_lanes=2",
    "envs_per_lane=16",
    "level_steps=20",
    "eval_levels=2",
    "eval_every=1",
    "num_timesteps=1500",
    "num_snapshots=2",
    "mode.buffer_size=8",
    "backend=jax",
)


@pytest.fixture(scope="module")
def compile_cache(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    # the variants share most of their programs (env, eval, the unroll)
    previous = jax.config.values["jax_compilation_cache_dir"]
    jax.config.update(
        "jax_compilation_cache_dir",
        previous or str(tmp_path_factory.mktemp("jax_cache")),
    )
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    yield
    jax.config.update("jax_compilation_cache_dir", previous)


# DORAEMON on the tiny runs: a tracking-success bound the untrained student
# meets, so the Beta moves from the first iteration on
DORAEMON_MOVES = ("mode.doraemon_success=0.01",)
# PATH on the tiny runs: heads for one iteration's lanes, each stuck after
# one replay, so a path head gives way within the run
PATH_MOVES = ("mode.path_fifo=2", "mode.path_patience=1")


# wall-clock columns, the only ones that differ between identical runs
TIMING = ("steps_per_sec", "elapsed_s")


def run_trace(
    tmp_path: Path,
    run: "FakeRun",
    snapshot_iterations: tuple[int, ...] = (1, 2),
) -> CurriculumTrace:
    """The trace the run `name=t` wrote, checked against its wandb rows."""
    trace = load_trace(tmp_path / "t.curriculum.npz")
    assert trace.iterations == len(run.logs)
    np.testing.assert_array_equal(
        trace.env_steps, [row["env_steps"] for row in run.logs]
    )
    np.testing.assert_array_equal(
        trace.replay, [row["replay"] for row in run.logs]
    )
    evals = [row for row in run.logs if "eval/d1.0/success_rate" in row]
    np.testing.assert_array_equal(
        trace.eval_iteration, [row["iteration"] for row in evals]
    )
    for name, values in trace.eval.items():
        np.testing.assert_array_equal(values, [row[name] for row in evals])
    assert trace.levels.shape[:2] == (len(run.logs), 2)
    assert trace.score.shape == (len(run.logs), 2)
    # The trace stores regret in float64. The wandb mean was reduced in
    # the rollout's dtype before conversion to a Python float.
    rollout_dtype = (
        np.float64 if jax.config.values["jax_enable_x64"] else np.float32
    )
    np.testing.assert_array_equal(
        trace.regret.astype(rollout_dtype).mean(axis=1),
        [row["regret_mean"] for row in run.logs],
    )
    check_snapshots(trace, tmp_path, snapshot_iterations)
    check_capture(trace, run.logs)
    assert trace.config["name"] == "t"
    return trace


def check_snapshots(
    trace: CurriculumTrace, directory: Path, iterations: tuple[int, ...]
) -> None:
    np.testing.assert_array_equal(trace.snapshot_iteration, iterations)
    np.testing.assert_array_equal(
        trace.snapshot_env_steps, trace.env_steps[list(iterations)]
    )
    assert set(iterations) <= set(trace.eval_iteration)
    final = directory / "t.pkl"
    assert trace.snapshot_path is not None
    for iteration, relative in zip(
        iterations, trace.snapshot_path, strict=True
    ):
        assert not Path(relative).is_absolute()
        path = directory / relative
        assert path.name == f"t_snapshot_{iteration}.snapshot"
        assert read_record(path) == read_record(final) is not None
        cfg: Any = SimpleNamespace(checkpoint=str(path))
        assert len(load_params(cfg)) > 0
    assert (
        directory / trace.snapshot_path[-1]
    ).read_bytes() == final.read_bytes()


def check_eval_means(trace: CurriculumTrace) -> None:
    np.testing.assert_array_equal(
        trace.eval_episode_iteration, trace.eval_iteration
    )
    assert trace.eval_difficulties is not None and trace.eval_levels is not None
    assert trace.eval_levels.shape == (4, 2, 9)
    assert trace.eval_fell is not None and trace.eval_travel is not None
    # TINY uses Wojtek's 1 m success threshold.
    success = ~trace.eval_fell & (trace.eval_travel >= 1.0)
    for d, difficulty in enumerate(trace.eval_difficulties):
        tag = f"eval/d{difficulty}"
        for metric, raw in (
            ("mean_travel", trace.eval_travel),
            ("fall_rate", trace.eval_fell),
            ("success_rate", success),
        ):
            np.testing.assert_array_equal(
                raw[:, d].mean(axis=(1, 2)), trace.eval[f"{tag}/{metric}"]
            )


def check_capture(trace: CurriculumTrace, logs: list[dict[str, Any]]) -> None:
    check_eval_means(trace)
    assert trace.config["provenance"]["backend"] == "jax"
    assert trace.lane_fall_rate is not None
    assert np.all((trace.lane_fall_rate >= 0) & (trace.lane_fall_rate <= 1))
    assert np.all(trace.lane_success <= 1 - trace.lane_fall_rate)
    mode = trace.config["mode"]["curriculum"]
    paired = mode in ("paired", "paired_evo")
    buffered = mode in ("accel", "plr", "paired_evo")
    assert (trace.lane_level_id is not None) == buffered
    if buffered:
        check_lineage(trace)
    assert (trace.lane_antag_max_return is not None) == paired
    if paired:
        assert trace.lane_prot_mean_return is not None
        assert trace.lane_antag_max_return is not None
        np.testing.assert_array_equal(
            trace.score,
            np.maximum(
                trace.lane_antag_max_return - trace.lane_prot_mean_return, 0
            ),
        )
    for row in logs:
        for prefix, present in (("ppo/", True), ("antag_ppo/", paired)):
            metrics = {k: v for k, v in row.items() if k.startswith(prefix)}
            if present and row["replay"]:
                for key in ("policy_loss", "v_loss", "entropy_loss"):
                    assert math.isfinite(metrics[prefix + key])
            else:
                assert not metrics


def check_lineage(trace: CurriculumTrace) -> None:
    # Seed 34 at replay_prob=0.5 explores, replays both distinct levels,
    # then explores one child per replayed lane.
    ids, parents, origins = (
        trace.lane_level_id,
        trace.lane_parent_id,
        trace.lane_origin,
    )
    assert ids is not None and parents is not None and origins is not None
    np.testing.assert_array_equal(trace.replay, [0, 1, 0])
    np.testing.assert_array_equal(origins, [[0, 0], [1, 1], [2, 2]])
    assert (parents[:2] == -1).all()
    assert len(set(ids[[0, 2]].ravel())) == 4
    assert set(ids[0]) == set(ids[1])
    initial = dict(zip(ids[0], trace.levels[0], strict=True))
    for level_id, genome in zip(ids[1], trace.levels[1], strict=True):
        np.testing.assert_array_equal(genome, initial[level_id])
    np.testing.assert_array_equal(parents[2], ids[1])
    # Param mutations preserve the parent's terrain-noise seed.
    np.testing.assert_array_equal(
        trace.levels[2, :, -1], trace.levels[1, :, -1]
    )


def test_replaced_checkpoint_keeps_no_other_runs_trace(
    compose_cfg: Compose,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def save_params(path: str, params: Any) -> None:
        Path(path).write_text(str(params))

    monkeypatch.setattr(snapshots.brax_model, "save_params", save_params)
    monkeypatch.setattr(snapshots, "robot_record", lambda *_: None)
    monkeypatch.setattr(snapshots, "write_record", lambda *_: None)
    checkpoint = tmp_path / "t.pkl"

    def save(
        seed: int, *overrides: str, record: bool = True
    ) -> CurriculumTrace | None:
        cfg = compose_cfg(
            "train",
            "mode=dr",
            "name=t",
            f"seed={seed}",
            f"checkpoint_dir={tmp_path}",
            *overrides,
        )
        student = SimpleNamespace(inference_params=lambda: seed)
        env = SimpleNamespace(base=None)
        ctx: Any = SimpleNamespace(
            cfg=cfg, env=env, student=student, terrain=None, control=None
        )
        recorder = train_module.make_recorder(ctx, as_dict(cfg))
        if recorder is not None and record:
            lanes = {key: np.zeros(2) for key in (*LANE_KEYS, *FALLS)}
            recorder.add({**lanes, "levels": np.zeros((2, 9)), "replay": 1}, 1)
        train_module.save_checkpoint(ctx, None, recorder)
        assert checkpoint.read_text() == str(seed)
        if not trace_path(checkpoint).exists():
            return None
        return load_trace(trace_path(checkpoint))

    first = save(1)
    assert first is not None and first.config["seed"] == 1
    assert save(2, "curriculum_trace=false") is None
    third = save(3)
    assert third is not None and third.config["seed"] == 3
    # a recorder that recorded nothing publishes nothing
    assert save(4, record=False) is None

    def disk_full(_recorder: TraceRecorder, _path: Path) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(TraceRecorder, "save", disk_full)
    assert save(5) is None
    assert "Could not save curriculum trace" in caplog.text
    assert [p.name for p in tmp_path.iterdir()] == ["t.pkl"]


class FakeRun:
    def __init__(self) -> None:
        self.logs: list[dict[str, Any]] = []
        self.summary: dict[str, Any] = {}

    def log(self, row: dict[str, Any], *, step: int, commit: bool) -> None:
        assert step == row["iteration"] and commit
        self.logs.append(row)

    def finish(self) -> None:
        pass


def observe_paired_updates(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[dict[str, float]], list[Any]]:
    """Keep both students' update metrics and the policy at each iteration."""
    expected: list[dict[str, float]] = []
    policies: list[Any] = []
    run_iteration = train_module.run_iteration
    train_step = Student.train_step

    def observe(ctx: Any, buffer: Any, it: int) -> Any:
        updates: dict[Student, list[Any]] = {
            ctx.student: [],
            ctx.antagonist: [],
        }

        def step(student: Student, *args: Any, **kwargs: Any) -> Any:
            metrics = train_step(student, *args, **kwargs)
            updates[student].append(jax.device_get(metrics))
            return metrics

        with monkeypatch.context() as patch:
            patch.setattr(Student, "train_step", step)
            result = run_iteration(ctx, buffer, it)
        row = {}
        for prefix, student in (
            ("ppo", ctx.student),
            ("antag_ppo", ctx.antagonist),
        ):
            first, second = updates[student]
            for key in first:
                row[f"{prefix}/{key}"] = float(
                    np.mean([first[key], second[key]])
                )
        expected.append(row)
        policies.append(jax.device_get(ctx.student.inference_params()))
        return result

    monkeypatch.setattr(train_module, "run_iteration", observe)
    return expected, policies


def check_observed_updates(
    trace: CurriculumTrace,
    directory: Path,
    logs: list[dict[str, Any]],
    expected: list[dict[str, float]],
    policies: list[Any],
) -> None:
    for row, means in zip(logs, expected, strict=True):
        assert {
            k: v for k, v in row.items() if k.startswith(("ppo/", "antag_ppo/"))
        } == means
    assert (
        trace.snapshot_iteration is not None and trace.snapshot_path is not None
    )
    for it, relative in zip(
        trace.snapshot_iteration, trace.snapshot_path, strict=True
    ):
        cfg: Any = SimpleNamespace(checkpoint=str(directory / relative))
        actual = load_params(cfg)
        jax.tree.map(np.testing.assert_array_equal, actual, policies[it])
        # A stale snapshot would contain a different, earlier policy network.
        assert any(
            not np.array_equal(old, new)
            for old, new in zip(
                jax.tree.leaves(policies[it - 1][1]),
                jax.tree.leaves(actual[1]),
                strict=True,
            )
        )


@pytest.mark.slow
@pytest.mark.parametrize(
    ("mode_name", "bc"),
    [
        ("paired", "none"),
        ("paired", "uni"),
        ("paired", "bi"),
        ("paired_evo", "none"),
    ],
)
@pytest.mark.usefixtures("compile_cache")
def test_paired_variant_cpu_smoke(
    compose_cfg: Compose,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mode_name: str,
    bc: str,
) -> None:
    run = FakeRun()
    monkeypatch.setattr(train_module.wandb, "init", lambda **_: run)
    observed = None
    overrides: tuple[str, ...] = ()
    if bc == "bi":
        # Two unrolls for each student. Evals at 0, 2, 3 move the
        # first snapshot target (1) to 2, after a distinct PPO update.
        overrides = ("level_steps=40", "num_timesteps=5000", "eval_every=2")
        observed = observe_paired_updates(monkeypatch)
    if mode_name == "paired_evo":
        overrides = ("seed=34", "mode.replay_prob=0.5")
    cfg = compose_cfg(
        "train",
        f"mode={mode_name}",
        f"mode.bc={bc}",
        "name=t",
        f"checkpoint_dir={tmp_path}",
        *TINY,
        *overrides,
    )
    train_module.train(cfg, mode_name)
    assert len(run.logs) == (4 if observed else 3)
    trace = run_trace(tmp_path, run, (2, 3) if observed else (1, 2))
    if observed is not None:
        check_observed_updates(trace, tmp_path, run.logs, *observed)
    assert trace.config["mode"]["curriculum"] == mode_name
    assert trace.rows is None
    for row in run.logs:
        assert math.isfinite(row["prot_bc_kl"]) and math.isfinite(
            row["antag_bc_kl"]
        )
        assert row["sim_steps"] == 2 * row["env_steps"]
        assert row["bc_coef"] == (
            0.0 if bc == "none" or not row["replay"] else 0.5
        )
    if mode_name == "paired_evo":
        assert {row["replay"] for row in run.logs} == {0, 1}
        assert run.logs[-1]["buffer_size"] > 0


@pytest.mark.slow
@pytest.mark.parametrize("mode_name", ["terrain_cl", "accel_lp"])
@pytest.mark.usefixtures("compile_cache")
def test_terrain_cl_and_accel_lp_cpu_smoke(
    compose_cfg: Compose,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mode_name: str,
) -> None:
    # (level space, heightfields) of every level set the run rendered
    rendered: list[tuple[Any, np.ndarray]] = []
    run_levels = curricula.run_levels

    def spy(ctx: Any, levels: np.ndarray, *args: Any, **kw: Any) -> Any:
        rendered.append((ctx.space, ctx.space.render(levels)))
        return run_levels(ctx, levels, *args, **kw)

    monkeypatch.setattr(curricula, "run_levels", spy)
    run = FakeRun()
    monkeypatch.setattr(train_module.wandb, "init", lambda **_: run)
    overrides = (f"mode={mode_name}", "name=t", *TINY)
    if mode_name == "accel_lp":
        overrides += ("seed=34", "mode.replay_prob=0.5")
    cfg = compose_cfg("train", *overrides, f"checkpoint_dir={tmp_path}")
    train_module.train(cfg, mode_name)
    assert len(run.logs) == 3
    for row in run.logs:
        assert not any(key.startswith("lane_") for key in row)
        if mode_name == "terrain_cl":
            assert row["replay"] == 1
            assert 0 <= row["terrain_cl/row_mean"] <= 10
    trace = run_trace(tmp_path, run)
    space = rendered[0][0]
    for t, (_, heights) in enumerate(rendered):
        np.testing.assert_array_equal(space.render(trace.levels[t]), heights)
    if mode_name == "terrain_cl":
        check_terrain_cl(trace, space, run.logs)
        # the trace only observes: the same rows without it
        monkeypatch.setattr(curricula, "run_levels", run_levels)
        untraced = FakeRun()
        monkeypatch.setattr(train_module.wandb, "init", lambda **_: untraced)
        off = compose_cfg("train", *overrides, "curriculum_trace=false")
        train_module.train(off, mode_name)
        assert without_timing(run.logs) == without_timing(untraced.logs)


def check_terrain_cl(
    trace: CurriculumTrace, space: Any, logs: list[dict[str, Any]]
) -> None:
    columns, rows = trace.columns, trace.rows
    promote, demote, top_reset = trace.promote, trace.demote, trace.top_reset
    assert columns is not None and rows is not None
    assert promote is not None and demote is not None
    assert top_reset is not None
    for t, row in enumerate(logs):
        np.testing.assert_array_equal(
            trace.levels[t], space.shrink(columns, rows[t] / TOP_ROW)
        )
        assert row["terrain_cl/row_mean"] == rows[t].mean()
        assert row["terrain_cl/promote_frac"] == promote[t].mean()
    for t in range(trace.iterations - 1):
        moved = np.maximum(rows[t] + promote[t] - demote[t].astype(int), 0)
        kept = ~top_reset[t]
        np.testing.assert_array_equal(rows[t + 1][kept], moved[kept])


def without_timing(logs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in row.items() if k not in TIMING} for row in logs]


# Terrain-CL's move stats, which its controls do not log
MOVE_STATS = (
    "terrain_cl/promote_frac",
    "terrain_cl/demote_frac",
    "terrain_cl/top_reset_frac",
)
# CENIE's window of one iteration's levels, as at the default num_lanes:
# the GMM fit keeps one shape (no recompile per window size)
CENIE_WINDOW = "mode.novelty_window=2"


@pytest.mark.slow
@pytest.mark.usefixtures("compile_cache")
def test_accel_cenie_cpu_smoke(
    compose_cfg: Compose, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run = FakeRun()
    monkeypatch.setattr(train_module.wandb, "init", lambda **_: run)
    cfg = compose_cfg(
        "train",
        "mode=accel_cenie",
        "name=t",
        f"checkpoint_dir={tmp_path}",
        CENIE_WINDOW,
        *TINY,
    )
    train_module.train(cfg, "accel_cenie")
    assert len(run.logs) == 3
    for row in run.logs:
        assert not any(key.startswith("lane_") for key in row)
        assert math.isfinite(row["novelty_mean"])
        assert 6 <= row["gmm_components"] <= 15
    assert run.logs[-1]["buffer_size"] > 0
    trace = load_trace(tmp_path / "t.curriculum.npz")
    assert trace.lane_novelty is not None
    assert trace.lane_novelty.shape == trace.score.shape
    np.testing.assert_allclose(
        trace.lane_novelty.mean(axis=1),
        [row["novelty_mean"] for row in run.logs],
        rtol=1e-6,
    )


@pytest.mark.slow
@pytest.mark.usefixtures("compile_cache")
def test_traced_cpu_smoke(
    compose_cfg: Compose, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run = FakeRun()
    monkeypatch.setattr(train_module.wandb, "init", lambda **_: run)
    cfg = compose_cfg(
        "train",
        "mode=traced",
        "name=t",
        f"checkpoint_dir={tmp_path}",
        # explore, then two replays: the second credits the first's levels
        "mode.replay_prob=1",
        *TINY,
    )
    train_module.train(cfg, "traced")
    assert [row["replay"] for row in run.logs] == [0, 1, 1]
    for row in run.logs:
        assert not any(key.startswith("lane_") for key in row)
        assert math.isfinite(row["atpl_mean"]) and row["atpl_mean"] > 0
    assert "colearnability" not in run.logs[0]
    assert all(math.isfinite(row["colearnability"]) for row in run.logs[1:])
    trace = load_trace(tmp_path / "t.curriculum.npz")
    assert trace.lane_atpl is not None
    assert trace.lane_atpl.shape == trace.score.shape
    np.testing.assert_allclose(
        trace.lane_atpl.mean(axis=1),
        [row["atpl_mean"] for row in run.logs],
        rtol=1e-6,
    )
    # the level score: positive value loss plus 1.5 x ATPL (Eq. 4)
    np.testing.assert_allclose(
        trace.score, trace.regret + 1.5 * trace.lane_atpl, rtol=1e-6
    )


@pytest.mark.slow
@pytest.mark.usefixtures("compile_cache")
def test_ncc_cpu_smoke(
    compose_cfg: Compose, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run = FakeRun()
    monkeypatch.setattr(train_module.wandb, "init", lambda **_: run)
    cfg = compose_cfg(
        "train",
        "mode=ncc",
        "name=t",
        f"checkpoint_dir={tmp_path}",
        # explore, then two replays drawn from the teacher
        "mode.replay_prob=1",
        *TINY,
    )
    train_module.train(cfg, "ncc")
    assert [row["replay"] for row in run.logs] == [0, 1, 1]
    for row in run.logs:
        assert not any(key.startswith("lane_") for key in row)
        assert 0 < row["ncc_max_prob"] <= 1
        assert 0 <= row["ncc_entropy"] <= math.log(2) + 1e-9
    trace = load_trace(tmp_path / "t.curriculum.npz")
    assert trace.lane_ncc_prob is not None
    assert trace.lane_ncc_prob.shape == trace.score.shape
    # replays draw buffered levels: each has its probability
    assert np.all(trace.lane_ncc_prob[1:] > 0)


@pytest.mark.slow
@pytest.mark.usefixtures("compile_cache")
def test_doraemon_cpu_smoke(
    compose_cfg: Compose, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run = FakeRun()
    monkeypatch.setattr(train_module.wandb, "init", lambda **_: run)
    cfg = compose_cfg(
        "train",
        "mode=doraemon",
        "name=t",
        f"checkpoint_dir={tmp_path}",
        *TINY,
        *DORAEMON_MOVES,
    )
    train_module.train(cfg, "doraemon")
    assert [row["replay"] for row in run.logs] == [1, 1, 1]
    for row in run.logs:
        assert not any(key.startswith(("lane_", "doraemon_")) for key in row)
        assert row["doraemon/update"] in (-1, 0, 1, -2, -3)
        assert row["doraemon/kl_step"] <= 0.005 + 1e-6
    assert run.logs[0]["doraemon/update"] == 0
    trace = load_trace(tmp_path / "t.curriculum.npz")
    assert trace.doraemon_a is not None and trace.doraemon_b is not None
    assert trace.doraemon_a.shape == (3, 8)
    # each iteration samples the Beta the previous one left: a skipped or
    # failed update leaves it, the first step moves it
    kept = [row["doraemon/update"] in (-1, -3) for row in run.logs[:-1]]
    changed = np.any(trace.doraemon_a[1:] != trace.doraemon_a[:-1], axis=1)
    assert changed[0] and not np.any(changed & np.array(kept))


@pytest.mark.slow
@pytest.mark.usefixtures("compile_cache")
def test_rsdr_cpu_smoke(
    compose_cfg: Compose, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run = FakeRun()
    monkeypatch.setattr(train_module.wandb, "init", lambda **_: run)
    cfg = compose_cfg(
        "train", "mode=rsdr", "name=t", f"checkpoint_dir={tmp_path}", *TINY
    )
    train_module.train(cfg, "rsdr")
    assert [row["replay"] for row in run.logs] == [1, 1, 1]
    for row in run.logs:
        assert not any(key.startswith(("lane_", "rsdr_")) for key in row)
        assert 0 <= row["rsdr/train_success"] <= 1
        assert 0 <= row["rsdr/updated"] <= 20
    trace = load_trace(tmp_path / "t.curriculum.npz")
    arrays = [getattr(trace, key) for key in RSDR_MIXTURE]
    assert all(a is not None for a in arrays) and trace.lane_tracked is not None
    weights, means, chols = arrays
    assert means.shape == (3, 20, 8) and chols.shape == (3, 20, 8, 8)
    np.testing.assert_allclose(np.exp(weights).sum(axis=1), 1.0)
    # each iteration samples the mixture the previous one left
    assert not np.array_equal(means[1], means[0])
    assert trace.lane_tracked.shape == (3, 2)


@pytest.mark.slow
@pytest.mark.usefixtures("compile_cache")
def test_path_cpu_smoke(
    compose_cfg: Compose, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run = FakeRun()
    monkeypatch.setattr(train_module.wandb, "init", lambda **_: run)
    cfg = compose_cfg(
        "train",
        "mode=path",
        "name=t",
        f"checkpoint_dir={tmp_path}",
        *TINY,
        *PATH_MOVES,
        # 3 iterations of 640 steps: fill, a stage-1 replay, stage 2
        "mode.path_switch=0.7",
    )
    train_module.train(cfg, "path")
    assert [row["replay"] for row in run.logs][:2] == [0, 1]
    assert [row["path_stage"] for row in run.logs] == [1, 1, 2]
    for row in run.logs[:2]:
        assert row["path_heads"] == 2 and "path_depth_mean" in row
    assert "path_stuck" in run.logs[1] and "path_heads" not in run.logs[2]
    assert not any(key.startswith("lane_") for row in run.logs for key in row)
    trace = load_trace(tmp_path / "t.curriculum.npz")
    assert trace.path_stage is not None and trace.lane_tracked is not None
    np.testing.assert_array_equal(trace.path_stage, [1, 1, 2])
    assert trace.lane_tracked.shape == (3, 2)
    assert trace.lane_level_id is not None and trace.lane_parent_id is not None
    # the stage-1 replay ran both heads the fill made
    assert set(trace.lane_level_id[1]) == set(trace.lane_level_id[0])


@pytest.mark.slow
@pytest.mark.usefixtures("compile_cache")
def test_controls_cpu_smoke(
    compose_cfg: Compose, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def train(mode: str, name: str, *overrides: str) -> FakeRun:
        run = FakeRun()
        monkeypatch.setattr(train_module.wandb, "init", lambda **_: run)
        cfg = compose_cfg(
            "train",
            f"mode={mode}",
            f"name={name}",
            f"checkpoint_dir={tmp_path}",
            *TINY,
            *overrides,
        )
        train_module.train(cfg, mode)
        assert len(run.logs) == 3
        for row in run.logs:
            assert row["replay"] == 1
            assert row["student_train_steps"] == row["env_steps"]
        return run

    donor_run = train("terrain_cl", "donor", "seed=0")
    path = tmp_path / "donor.curriculum.npz"
    donor = load_trace(path)
    assert donor.rows is not None and donor.columns is not None
    yoked = f"mode.donor={path}"

    # the determinism check: the donor's seed reproduces the donor
    same = train("cl_yoked", "same", "seed=0", yoked)
    same_trace = load_trace(tmp_path / "same.curriculum.npz")
    np.testing.assert_array_equal(same_trace.levels, donor.levels)
    np.testing.assert_array_equal(same_trace.rows, donor.rows)
    assert same_trace.promote is None
    assert same_trace.config["mode"]["donor"] == str(path)
    donor_logs = [
        {k: v for k, v in row.items() if k not in MOVE_STATS}
        for row in without_timing(donor_run.logs)
    ]
    np.testing.assert_equal(without_timing(same.logs), donor_logs)

    # another seed: the donor's levels, another student
    other = train("cl_yoked", "other", "seed=1", yoked)
    other_trace = load_trace(tmp_path / "other.curriculum.npz")
    np.testing.assert_array_equal(other_trace.levels, donor.levels)
    assert other_trace.eval_levels is not None and donor.eval_levels is not None
    np.testing.assert_array_equal(other_trace.eval_levels, donor.eval_levels)
    assert [row["reward_per_step"] for row in other.logs] != [
        row["reward_per_step"] for row in donor_run.logs
    ]

    train("cl_matched", "matched", "seed=1", f"mode.donor={path}")
    matched = load_trace(tmp_path / "matched.curriculum.npz")
    assert matched.rows is not None
    np.testing.assert_array_equal(matched.columns, donor.columns)
    np.testing.assert_array_equal(
        np.sort(matched.rows, axis=1), np.sort(donor.rows, axis=1)
    )

    train("cl_static", "static", "seed=1", f"mode.donor={path}")
    static = load_trace(tmp_path / "static.curriculum.npz")
    assert static.rows is not None
    np.testing.assert_array_equal(static.columns, donor.columns)
    assert set(static.rows.ravel()) <= set(donor.rows.ravel())

    scheduled_run = train("cl_scheduled", "scheduled", "seed=1")
    scheduled = load_trace(tmp_path / "scheduled.curriculum.npz")
    assert scheduled.rows is not None and scheduled.columns is not None
    space = train_space(compose_cfg("train", "mode=dr", "name=t", *TINY))
    # the oracle: the curriculum generator at the run's seed draws the
    # columns, then one rounding draw per lane each iteration; 3 iterations
    # of 640 env steps out of 1500 (not a multiple): progress 0, 0.43, 0.85,
    # rows 0, then 4 or 5, then 8 or 9; progress t / 3 would end on 6 or 7
    rng = np.random.default_rng(1)
    np.testing.assert_array_equal(scheduled.columns, space.uniform(rng, 2))
    for t, row in enumerate(scheduled_run.logs):
        target = TOP_ROW * t * 640 / 1500
        low = math.floor(target)
        expected = low + (rng.random(2) < target - low)
        np.testing.assert_array_equal(scheduled.rows[t], expected)
        assert row["terrain_cl/row_mean"] == scheduled.rows[t].mean()

    for trace in (same_trace, matched, static, scheduled):
        columns, rows = trace.columns, trace.rows
        assert columns is not None and rows is not None
        for t in range(trace.iterations):
            np.testing.assert_array_equal(
                trace.levels[t], space.shrink(columns, rows[t] / TOP_ROW)
            )


def compare_continuation(
    parent: FakeRun,
    resumed: FakeRun,
    source: Path,
    destination: Path,
    cut: int,
) -> None:
    np.testing.assert_equal(
        without_timing(resumed.logs),
        without_timing([row for row in parent.logs if row["iteration"] >= cut]),
    )
    for name in ("final/sim_steps", "final/student_train_steps"):
        assert resumed.summary[name] == parent.summary[name]
    a = read_summary(source / "parent.pkl")
    b = read_summary(destination / "parent.pkl")
    assert a is not None and b is not None
    assert {k: v for k, v in vars(a).items() if k != "wall_time_s"} == {
        k: v for k, v in vars(b).items() if k != "wall_time_s"
    }
    assert (destination / "parent.pkl").read_bytes() == (
        source / "parent.pkl"
    ).read_bytes()
    with (
        np.load(source / "parent.curriculum.npz") as original,
        np.load(destination / "parent.curriculum.npz") as restored,
    ):
        assert set(original.files) == set(restored.files)
        parent_meta = json.loads(str(original["meta"]))
        child_meta = json.loads(str(restored["meta"]))
        for key in ("resume", "snapshot_dir", "checkpoint_dir"):
            parent_meta.pop(key)
            child_meta.pop(key)
        assert parent_meta == child_meta
        for key in set(original.files) - {"meta", "snapshot_path"}:
            np.testing.assert_array_equal(original[key], restored[key])
        for it, old, new in zip(
            original["snapshot_iteration"],
            original["snapshot_path"],
            restored["snapshot_path"],
            strict=True,
        ):
            previous, continued = source / old, destination / new
            assert previous.read_bytes() == continued.read_bytes()
            shared = previous.resolve() == continued.resolve()
            assert shared == (it < cut)


def check_fork_donor_rows(
    control: str, lanes: ControlLanes, donor: CurriculumTrace
) -> None:
    assert donor.rows is not None
    np.testing.assert_array_equal(lanes.columns, donor.columns)
    counts = np.bincount(donor.rows.ravel(), minlength=TOP_ROW + 1)
    frequencies = counts / donor.rows.size
    actual_rng = np.random.default_rng(1)
    oracle_rng = np.random.default_rng(1)
    for it, donor_rows in enumerate(donor.rows):
        _, actual = lanes.iteration(it, actual_rng)
        expected = (
            oracle_rng.permutation(donor_rows)
            if control == "cl_matched"
            else oracle_rng.choice(TOP_ROW + 1, len(donor_rows), p=frequencies)
        )
        np.testing.assert_array_equal(actual, expected)


def check_dirty_warnings(
    saved: TrainingState,
    restart_cfg: TrainConfig,
    caplog: pytest.LogCaptureFixture,
) -> None:
    for writer_dirty, reader_dirty in (
        (True, False),
        (False, True),
        (True, True),
    ):
        caplog.clear()
        saved.git_dirty = writer_dirty
        saved.check_commit(restart_cfg, saved.commit, reader_dirty)
        assert len(caplog.records) == 1
        assert (
            f"written by {saved.commit} (git_dirty={writer_dirty})"
            in caplog.text
        )
        assert (
            f"running {saved.commit} (git_dirty={reader_dirty})" in caplog.text
        )


@pytest.mark.slow
@pytest.mark.usefixtures("compile_cache")
@pytest.mark.parametrize(
    "mode",
    [
        "terrain_cl",
        "accel_lp",
        "accel_cenie",
        "traced",
        "ncc",
        "doraemon",
        "path",
        "rsdr",
        "paired",
        "paired_evo",
        "cl_scheduled",
    ],
)
def test_full_state_continues_cpu_training(
    mode: str,
    compose_cfg: Compose,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def train(name: str, *overrides: str) -> FakeRun:
        cfg = compose_cfg(
            "train",
            f"mode={mode}",
            "backend=jax",
            "num_lanes=2",
            "envs_per_lane=2",
            "level_steps=4",
            "ppo.unroll_length=2",
            "ppo.num_minibatches=2",
            "ppo.num_updates_per_batch=2",
            "eval_levels=2",
            "eval_every=2" if mode == "accel_lp" else "eval_every=1",
            "num_snapshots=3" if mode == "accel_lp" else "num_snapshots=2",
            "mode.buffer_size=3",
            f"checkpoint_dir={tmp_path}",
            f"name={name}",
            "num_timesteps=128" if mode == "accel_lp" else "num_timesteps=64",
            "state_fractions=[.25,.5,.75]"
            if mode == "accel_lp"
            else "state_fractions=[0.5]",
            *((CENIE_WINDOW,) if mode == "accel_cenie" else ()),
            *(DORAEMON_MOVES if mode == "doraemon" else ()),
            *(PATH_MOVES if mode == "path" else ()),
            *overrides,
        )
        run = FakeRun()
        monkeypatch.setattr(train_module.wandb, "init", lambda **_: run)
        train_module.train(cfg, mode)
        return run

    parent = train("parent")
    (state,) = (tmp_path / "parent.states").glob("*/iteration-00000002.state")
    destination = tmp_path / "restart"
    resumed = train(
        "parent", f"resume={state}", f"checkpoint_dir={destination}"
    )
    compare_continuation(parent, resumed, tmp_path, destination, 2)
    if mode == "accel_lp":
        # The resumed invocation itself writes the last state at iteration 6.
        (last,) = (destination / "parent.states").glob(
            "*/iteration-00000006.state"
        )
        with last.open("rb") as file:
            buffer = pickle.load(file).curriculum.buffer
        assert len(buffer) == buffer.capacity == 3 and buffer.next_id > 3
        grandchild = tmp_path / "chained"
        chained = train(
            "parent", f"resume={last}", f"checkpoint_dir={grandchild}"
        )
        compare_continuation(resumed, chained, destination, grandchild, 6)
    if mode == "terrain_cl":
        with state.open("rb") as file:
            saved = pickle.load(file)
        provenance = load_trace(tmp_path / "parent.curriculum.npz").config[
            "provenance"
        ]
        commit = provenance["git_commit"]
        assert saved.git_dirty == provenance["git_dirty"]
        assert saved.commit == commit
        restart_cfg = compose_cfg(
            "train", "mode=terrain_cl", "name=parent", f"resume={state}"
        )
        saved.commit = commit or "test-writer-commit"
        caplog.clear()
        saved.git_dirty = False
        saved.check_commit(restart_cfg, saved.commit, False)
        saved.check_commit(restart_cfg, "different-revision", False)
        warnings = [
            r.message
            for r in caplog.records
            if "uninterrupted run" in r.message
        ]
        assert (
            len(warnings) == 1
            and saved.commit in warnings[0]
            and "different-revision" in warnings[0]
        )
        check_dirty_warnings(saved, restart_cfg, caplog)

        fresh = train("fresh", "state_fractions=[]")
        assert without_timing(fresh.logs) == without_timing(parent.logs)
        assert (tmp_path / "fresh.pkl").read_bytes() == (
            tmp_path / "parent.pkl"
        ).read_bytes()
        fork = train(
            "fork",
            f"fork_from={state}",
            "mode=cl_yoked",
            f"mode.donor={tmp_path}/parent.curriculum.npz",
        )
        trace = load_trace(tmp_path / "fork.curriculum.npz")
        donor = load_trace(tmp_path / "parent.curriculum.npz")
        assert trace.config["fork"] == {
            "iteration": 2,
            "state": str(state),
            "parent": "parent",
        }
        np.testing.assert_array_equal(trace.levels, donor.levels)
        expected = [
            {k: v for k, v in row.items() if k not in MOVE_STATS}
            for row in without_timing(parent.logs[2:])
        ]
        np.testing.assert_equal(without_timing(fork.logs), expected)
    if mode in ("terrain_cl", "accel_lp"):
        cut = 4 if mode == "accel_lp" else 2
        (switch_state,) = (tmp_path / "parent.states").glob(
            f"*/iteration-{cut:08d}.state"
        )
        switched = train(
            "parent_fork_lower_lr",
            f"fork_from={switch_state}",
            "ppo.learning_rate=.001",
        )
        regime = load_trace(tmp_path / "parent_fork_lower_lr.curriculum.npz")
        original = load_trace(tmp_path / "parent.curriculum.npz")
        assert regime.config["fork"]["iteration"] == cut
        assert regime.config["ppo"]["learning_rate"] == 0.001
        assert switched.logs[0]["env_steps"] == parent.logs[cut]["env_steps"]
        np.testing.assert_array_equal(regime.levels[cut], original.levels[cut])
        assert regime.replay[cut] == original.replay[cut] == 1
        assert (tmp_path / "parent_fork_lower_lr.pkl").read_bytes() != (
            tmp_path / "parent.pkl"
        ).read_bytes()
        if mode == "terrain_cl":
            np.testing.assert_array_equal(regime.columns, original.columns)
            for control in ("cl_matched", "cl_static"):
                cfg = compose_cfg(
                    "train",
                    f"mode={control}",
                    "name=control",
                    "num_lanes=2",
                    "envs_per_lane=2",
                    "level_steps=4",
                    "num_timesteps=64",
                    f"mode.donor={tmp_path}/parent_fork_lower_lr.curriculum.npz",
                )
                lanes = ControlLanes(
                    cfg, train_space(cfg), np.random.default_rng(42)
                )
                check_fork_donor_rows(control, lanes, regime)

    if mode == "paired":
        single = train("single", f"fork_from={state}", "mode=dr")
        trace = load_trace(tmp_path / "single.curriculum.npz")
        assert trace.config["fork"]["parent"] == "parent"
        assert "lane_antag_success" in trace.segments[0]
        assert trace.lane_antag_success is None
        assert single.logs[0]["sim_steps"] == parent.logs[1]["sim_steps"] + 16


@pytest.mark.slow
@pytest.mark.usefixtures("compile_cache")
def test_go1_actor_scan_cpu_smoke(
    compose_cfg: Compose, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run = FakeRun()
    monkeypatch.setattr(train_module.wandb, "init", lambda **_: run)
    cfg = compose_cfg(
        "train",
        "mode=dr",
        "name=t",
        f"checkpoint_dir={tmp_path}",
        *TINY,
        "robot=go1",
        "robot.actor_scan=true",
        # 20 steps: a short threshold keeps the eval vx in Go1's range
        "min_travel=0.05",
    )
    train_module.train(cfg, "dr")
    assert len(run.logs) == 3
    record = read_record(tmp_path / "t.pkl")
    assert record is not None and record.actor_scan
