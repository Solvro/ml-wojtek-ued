from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from config.schema import TrainConfig, as_dict
from hfield.level_space import LevelSpace
from training import curricula
from training.buffer import LevelBuffer
from training.build import check_config, train_space
from training.controls import (
    ControlLanes,
    load_donor,
    row_histogram,
    scheduled_rows,
)
from training.terrain_cl import TOP_ROW, TerrainLanes
from training.trace import (
    LANE_KEYS,
    MOVE_KEYS,
    CurriculumTrace,
    TraceRecorder,
    load_trace,
)

Compose = Callable[..., Any]

LANES = 64
ITERATIONS = 40
# one iteration = LANES x 1 env x 20 steps (Wojtek)
SIZE = ("num_lanes=64", "envs_per_lane=1", "level_steps=20")
STEPS = 64 * 20


def run_cfg(compose: Compose, mode: str, *overrides: str) -> TrainConfig:
    return compose(
        "train",
        f"mode={mode}",
        "name=t",
        *SIZE,
        f"num_timesteps={ITERATIONS * STEPS}",
        *overrides,
    )


def trend_rows(rng: np.random.Generator) -> np.ndarray:
    """(ITERATIONS, LANES) rows climbing from ~1 to ~9 over the run, each
    lane keeping its own offset (a lane history)."""
    centre = np.linspace(1.0, 9.0, ITERATIONS)[:, None]
    offset = rng.integers(-2, 3, LANES)
    noise = rng.integers(-1, 2, (ITERATIONS, LANES))
    return np.clip(np.round(centre + offset + noise), 0, TOP_ROW).astype(int)


def lane_offsets(rows: np.ndarray) -> np.ndarray:
    """Each lane's mean row relative to its iterations' mean."""
    return (rows - rows.mean(axis=1, keepdims=True)).mean(axis=0)


def write_trace(
    path: Path,
    cfg: TrainConfig,
    levels: np.ndarray,
    columns: np.ndarray | None = None,
    rows: np.ndarray | None = None,
) -> CurriculumTrace:
    """A trace as a `cfg` run writes it: Terrain-CL's when `rows` is set."""
    lanes = levels.shape[1]
    recorder = TraceRecorder(as_dict(cfg), columns, rows is not None)
    for t, level in enumerate(levels):
        out: dict[str, Any] = {key: np.zeros(lanes) for key in LANE_KEYS}
        out.update(levels=level, replay=1)
        if rows is not None:
            out["lane_row"] = rows[t]
            out.update(
                {key: np.zeros(lanes, bool) for key in MOVE_KEYS.values()}
            )
        recorder.add(out, (t + 1) * STEPS)
    recorder.save(path)
    return load_trace(path)


def terrain_donor(
    compose: Compose,
    path: Path,
    *overrides: str,
    iterations: int = ITERATIONS,
) -> tuple[CurriculumTrace, LevelSpace]:
    cfg = run_cfg(compose, "terrain_cl", "seed=7", *overrides)
    space = train_space(cfg)
    rng = np.random.default_rng(0)
    columns = space.uniform(rng, cfg.num_lanes)
    rows = trend_rows(rng)[:iterations]
    levels = np.stack([space.shrink(columns, r / TOP_ROW) for r in rows])
    return write_trace(path, cfg, levels, columns, rows), space


def control_lanes(
    compose: Compose, mode: str, donor: Path | None, *overrides: str
) -> tuple[ControlLanes, TrainConfig]:
    donor_arg = () if donor is None else (f"mode.donor={donor}",)
    cfg = run_cfg(compose, mode, *donor_arg, *overrides)
    check_config(cfg)
    space = train_space(cfg)
    trace = load_donor(cfg, space)
    rng = np.random.default_rng(cfg.seed)
    return ControlLanes(cfg, space, rng, trace), cfg


def replay(
    lanes: ControlLanes, iterations: int = ITERATIONS
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    out = [lanes.iteration(it, rng) for it in range(iterations)]
    rows = [r for _, r in out]
    assert all(r is not None for r in rows)
    return np.stack([levels for levels, _ in out]), np.stack(rows)


def test_yoked_replays_the_donor(compose_cfg: Compose, tmp_path: Path) -> None:
    donor, _ = terrain_donor(compose_cfg, tmp_path / "d.curriculum.npz")
    lanes, _ = control_lanes(
        compose_cfg, "cl_yoked", tmp_path / "d.curriculum.npz"
    )
    levels, rows = replay(lanes)
    np.testing.assert_array_equal(levels, donor.levels)
    np.testing.assert_array_equal(rows, donor.rows)
    np.testing.assert_array_equal(lanes.columns, donor.columns)


def test_yoked_replays_a_donor_without_rows(
    compose_cfg: Compose, tmp_path: Path
) -> None:
    cfg = run_cfg(compose_cfg, "accel")
    space = train_space(cfg)
    rng = np.random.default_rng(0)
    levels = np.stack([space.uniform(rng, LANES) for _ in range(ITERATIONS)])
    path = tmp_path / "accel.curriculum.npz"
    write_trace(path, cfg, levels)
    lanes, _ = control_lanes(compose_cfg, "cl_yoked", path)
    assert lanes.columns is None
    for it in range(ITERATIONS):
        ran, rows = lanes.iteration(it, rng)
        np.testing.assert_array_equal(ran, levels[it])
        assert rows is None


def test_matched_permutes_each_iterations_rows(
    compose_cfg: Compose, tmp_path: Path
) -> None:
    path = tmp_path / "d.curriculum.npz"
    donor, space = terrain_donor(compose_cfg, path)
    assert donor.rows is not None and donor.columns is not None
    lanes, _ = control_lanes(compose_cfg, "cl_matched", path)
    levels, rows = replay(lanes)
    for t in range(ITERATIONS):
        np.testing.assert_array_equal(np.sort(rows[t]), np.sort(donor.rows[t]))
        assert not np.array_equal(rows[t], donor.rows[t])
        np.testing.assert_array_equal(
            levels[t], space.shrink(donor.columns, rows[t] / TOP_ROW)
        )
    # the assignment is unrelated to a lane's history: a lane keeps its
    # donor row about as often as two random lanes of the iteration agree
    kept = (rows == donor.rows).mean()
    chance = np.mean([(r[:, None] == r).mean() for r in donor.rows])
    assert abs(kept - chance) < 0.05
    # a fresh permutation each iteration: no lane keeps a donor lane's
    # offset (a permutation fixed over the run would keep them all)
    assert lane_offsets(rows).var() < 0.2 * lane_offsets(donor.rows).var()


def test_static_draws_from_the_aggregated_histogram(
    compose_cfg: Compose, tmp_path: Path
) -> None:
    path = tmp_path / "d.curriculum.npz"
    donor, space = terrain_donor(compose_cfg, path)
    assert donor.rows is not None and donor.columns is not None
    lanes, _ = control_lanes(compose_cfg, "cl_static", path)
    levels, rows = replay(lanes)
    q = row_histogram(np.asarray(donor.rows))
    np.testing.assert_allclose(q.sum(), 1.0)
    pooled = np.bincount(rows.ravel(), minlength=TOP_ROW + 1) / rows.size
    np.testing.assert_allclose(pooled, q, atol=0.03)
    # no time structure: the donor's mean row climbs ~8 rows, the
    # control's stays at the histogram's mean
    donor_mean, static_mean = donor.rows.mean(axis=1), rows.mean(axis=1)
    assert donor_mean[-1] - donor_mean[0] > 6
    assert abs(np.corrcoef(static_mean, donor_mean)[0, 1]) < 0.4
    mean_row = (q * np.arange(TOP_ROW + 1)).sum()
    assert np.abs(static_mean - mean_row).max() < 1.0
    for t in range(ITERATIONS):
        np.testing.assert_array_equal(
            levels[t], space.shrink(donor.columns, rows[t] / TOP_ROW)
        )


def test_static_aggregates_the_iterations_the_run_executes(
    compose_cfg: Compose, tmp_path: Path
) -> None:
    path = tmp_path / "d.curriculum.npz"
    donor, _ = terrain_donor(compose_cfg, path)
    assert donor.rows is not None
    half = ITERATIONS // 2
    lanes, _ = control_lanes(
        compose_cfg, "cl_static", path, f"num_timesteps={half * STEPS}"
    )
    _, rows = replay(lanes, half)
    # the donor's first half sits on the low rows
    assert rows.mean() < donor.rows.mean() - 1.0
    np.testing.assert_allclose(rows.mean(), donor.rows[:half].mean(), atol=0.3)


@pytest.mark.parametrize("difficulty", [0.0, 0.05, 0.37, 0.5, 0.99, 1.0])
def test_scheduled_rows_round_to_neighbouring_rows(difficulty: float) -> None:
    rows = scheduled_rows(difficulty, 20000, np.random.default_rng(0))
    target = TOP_ROW * difficulty
    assert set(np.unique(rows)) <= {np.floor(target), np.ceil(target)}
    assert 0 <= rows.min() and rows.max() <= TOP_ROW
    assert abs(rows.mean() - target) < 0.02


def test_scheduled_mean_row_follows_the_schedule(compose_cfg: Compose) -> None:
    lanes, cfg = control_lanes(
        compose_cfg,
        "cl_scheduled",
        None,
        "mode.schedule_start=0.2",
        "mode.schedule_end=0.9",
        "num_lanes=256",
        f"num_timesteps={ITERATIONS * 256 * 20}",
    )
    assert lanes.columns is not None
    _, rows = replay(lanes)
    progress = np.arange(ITERATIONS) / ITERATIONS
    target = TOP_ROW * (0.2 + 0.7 * progress)
    np.testing.assert_allclose(rows.mean(axis=1), target, atol=0.15)
    assert rows.min() >= 0 and rows.max() <= TOP_ROW
    # Terrain-CL's column draw: the same columns at the same seed
    terrain = TerrainLanes(
        train_space(cfg), np.random.default_rng(cfg.seed), cfg.num_lanes
    )
    np.testing.assert_array_equal(lanes.columns, terrain.columns)


@pytest.mark.parametrize("mode", ["cl_matched", "cl_scheduled"])
def test_a_control_traces_rows_without_moves(
    compose_cfg: Compose,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    path = tmp_path / "d.curriculum.npz"
    terrain_donor(compose_cfg, path)
    donor = path if mode == "cl_matched" else None
    lanes, cfg = control_lanes(compose_cfg, mode, donor)
    space = train_space(cfg)

    def run_levels(_ctx: Any, levels: np.ndarray, train: bool) -> Any:
        assert train
        out: dict[str, Any] = {key: np.ones(len(levels)) for key in LANE_KEYS}
        return {**out, "levels": levels}

    monkeypatch.setattr(curricula, "run_levels", run_levels)
    ctx: Any = SimpleNamespace(
        cfg=cfg, control=lanes, rng=np.random.default_rng(2)
    )
    recorder = TraceRecorder(as_dict(cfg), lanes.columns, False)
    outs = []
    for it in range(ITERATIONS):
        out = curricula.run_iteration(ctx, LevelBuffer(8), it)
        assert out["replay"] == 1
        assert out["terrain_cl/row_mean"] == out["lane_row"].mean()
        assert out["terrain_cl/row_p90"] >= out["terrain_cl/row_p10"]
        assert "terrain_cl/promote_frac" not in out
        recorder.add(out, (it + 1) * STEPS)
        outs.append(out)
    out_path = tmp_path / "c.curriculum.npz"
    recorder.save(out_path)
    trace = load_trace(out_path)
    assert trace.columns is not None and trace.rows is not None
    assert trace.promote is None and trace.top_reset is None
    for t in range(ITERATIONS):
        np.testing.assert_array_equal(trace.rows[t], outs[t]["lane_row"])
        np.testing.assert_array_equal(
            trace.levels[t],
            space.shrink(trace.columns, trace.rows[t] / TOP_ROW),
        )


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        (("mode=cl_yoked",), "pass mode.donor="),
        (("mode=cl_static",), "pass mode.donor="),
        (("mode=terrain_cl", "mode.donor=x.npz"), "drop the override"),
        (("mode=cl_scheduled", "mode.schedule_end=1.5"), r"lie in \[0, 1\]"),
        (("mode=cl_scheduled", "mode.schedule_start=-0.1"), r"lie in \[0, 1\]"),
    ],
)
def test_check_config_rejects_control_fields(
    compose_cfg: Compose, overrides: tuple[str, ...], match: str
) -> None:
    cfg = compose_cfg("train", "name=t", *overrides)
    with pytest.raises(ValueError, match=match):
        check_config(cfg)


@pytest.mark.parametrize(
    ("mode", "donor_overrides", "run_overrides", "match"),
    [
        ("cl_yoked", ("robot=go1",), (), r"robot.name 'go1' vs 'wojtek'"),
        ("cl_yoked", ("level_space=grid",), (), r"level_space.kind 'grid'"),
        (
            "cl_matched",
            ("num_lanes=32", f"num_timesteps={ITERATIONS * 32 * 20}"),
            (),
            "num_lanes 32 vs 64",
        ),
        (
            "cl_static",
            (),
            (f"num_timesteps={ITERATIONS * STEPS + 1}",),
            "holds 40 iterations; this run executes 41",
        ),
    ],
)
def test_load_donor_rejects_a_donor_that_does_not_fit(
    compose_cfg: Compose,
    tmp_path: Path,
    mode: str,
    donor_overrides: tuple[str, ...],
    run_overrides: tuple[str, ...],
    match: str,
) -> None:
    path = tmp_path / "d.curriculum.npz"
    cfg = run_cfg(compose_cfg, "terrain_cl", *donor_overrides)
    space = train_space(cfg)
    rng = np.random.default_rng(0)
    columns = space.uniform(rng, cfg.num_lanes)
    rows = rng.integers(0, TOP_ROW + 1, (ITERATIONS, cfg.num_lanes))
    levels = np.stack([space.shrink(columns, r / TOP_ROW) for r in rows])
    write_trace(path, cfg, levels, columns, rows)
    run = run_cfg(compose_cfg, mode, f"mode.donor={path}", *run_overrides)
    with pytest.raises(ValueError, match=match) as error:
        load_donor(run, train_space(run))
    assert str(path) in str(error.value)


def test_load_donor_rejects_another_level_shape(
    compose_cfg: Compose, tmp_path: Path
) -> None:
    path = tmp_path / "d.curriculum.npz"
    cfg = run_cfg(compose_cfg, "terrain_cl", "level_space=grid")
    levels = np.full((ITERATIONS, LANES, 5, 5), 0.5)
    write_trace(
        path, cfg, levels, levels[0], np.zeros((ITERATIONS, LANES), int)
    )
    run = run_cfg(
        compose_cfg, "cl_yoked", "level_space=grid", f"mode.donor={path}"
    )
    with pytest.raises(ValueError, match=r"level shape \(5, 5\) vs \(13, 13\)"):
        load_donor(run, train_space(run))


@pytest.mark.parametrize("mode", ["cl_matched", "cl_static"])
def test_load_donor_needs_rows_to_resample(
    compose_cfg: Compose, tmp_path: Path, mode: str
) -> None:
    cfg = run_cfg(compose_cfg, "accel")
    levels = np.full((ITERATIONS, LANES, 9), 0.5)
    path = tmp_path / "accel.curriculum.npz"
    write_trace(path, cfg, levels)
    run = run_cfg(compose_cfg, mode, f"mode.donor={path}")
    with pytest.raises(ValueError, match="mode.curriculum=accel\\) has none"):
        load_donor(run, train_space(run))


def test_load_donor_rejects_rows_off_the_grid(
    compose_cfg: Compose, tmp_path: Path
) -> None:
    cfg = run_cfg(compose_cfg, "terrain_cl")
    levels = np.full((ITERATIONS, LANES, 9), 0.5)
    rows = np.full((ITERATIONS, LANES), TOP_ROW + 1)
    path = tmp_path / "d.curriculum.npz"
    write_trace(path, cfg, levels, levels[0], rows)
    run = run_cfg(compose_cfg, "cl_matched", f"mode.donor={path}")
    with pytest.raises(ValueError, match="rows outside 0..10"):
        load_donor(run, train_space(run))


def test_load_donor_names_a_missing_file(
    compose_cfg: Compose, tmp_path: Path
) -> None:
    path = tmp_path / "none.curriculum.npz"
    run = run_cfg(compose_cfg, "cl_yoked", f"mode.donor={path}")
    with pytest.raises(FileNotFoundError, match="train the donor"):
        load_donor(run, train_space(run))


def test_load_donor_reads_no_donor_elsewhere(compose_cfg: Compose) -> None:
    for mode in ("terrain_cl", "cl_scheduled", "dr"):
        run = run_cfg(compose_cfg, mode)
        assert load_donor(run, train_space(run)) is None
