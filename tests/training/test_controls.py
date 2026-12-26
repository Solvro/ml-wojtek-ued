import json
import math
import pickle
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from config.schema import TrainConfig, as_dict
from hfield.level_space import LevelSpace
from training import curricula
from training.buffer import LevelBuffer
from training.build import check_config, train_space
from training.controls import (
    ControlLanes,
    DonorReference,
    load_donor,
    scheduled_rows,
)
from training.terrain_cl import TOP_ROW, TerrainLanes
from training.trace import (
    FALLS,
    LANE_KEYS,
    LINEAGE,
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
    replay: np.ndarray | None = None,
) -> CurriculumTrace:
    """A trace as a `cfg` run writes it: Terrain-CL's when `rows` is set;
    `replay` (default all 1) the iterations it trained on."""
    lanes = levels.shape[1]
    recorder = TraceRecorder(as_dict(cfg), columns, rows is not None)
    for t, level in enumerate(levels):
        out: dict[str, Any] = {
            key: np.zeros(lanes) for key in (*LANE_KEYS, *FALLS)
        }
        out.update({key: np.zeros(lanes, int) for key in LINEAGE})
        out.update(levels=level, replay=1 if replay is None else replay[t])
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
    rng = np.random.default_rng(cfg.seed)
    return ControlLanes(cfg, space, rng), cfg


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


def matched_rows(
    compose: Compose, path: Path, every: int, *overrides: str
) -> NDArray[np.integer]:  # [T, L]
    """A run's rows under a held permutation, which leaves the trainer's
    rng as it was."""
    cfg = run_cfg(
        compose,
        "cl_matched",
        f"mode.donor={path}",
        f"mode.shuffle_every={every}",
        *overrides,
    )
    rng = np.random.default_rng(cfg.seed)
    before = rng.bit_generator.state
    lanes = ControlLanes(cfg, train_space(cfg), rng)
    assert rng.bit_generator.state == before
    rows = [lanes.iteration(it, rng)[1] for it in range(ITERATIONS)]
    assert rng.bit_generator.state == before
    return np.stack([r for r in rows if r is not None])  # [T, L] int


def distinct_donor(
    compose: Compose, path: Path
) -> NDArray[np.integer]:  # [T, L]
    """Rows of a donor whose lanes all have different row sequences, so
    that a lane's sequence names its donor lane."""
    donor, _ = terrain_donor(compose, path)
    assert donor.rows is not None
    distinct = np.unique(donor.rows, axis=1)  # [T, distinct lanes] int
    assert distinct.shape[1] == LANES
    return np.asarray(donor.rows)


def donor_lanes(
    rows: NDArray[np.integer],  # [T, L]
    donor: NDArray[np.integer],  # [T, L]
) -> NDArray[np.integer]:  # [L]
    """The donor lane whose row sequence each lane runs."""
    # [T, L, 1] == [T, 1, L] -> [T, L, L] bool: (iteration, lane, donor lane)
    equal = rows[:, :, None] == donor[:, None, :]
    same = equal.all(axis=0)  # [L, L] bool
    assert (same.sum(axis=1) == 1).all()  # [L] int
    return same.argmax(axis=1)  # [L] int64


def test_matched_draws_a_fresh_permutation_by_default(
    compose_cfg: Compose, tmp_path: Path
) -> None:
    path = tmp_path / "d.curriculum.npz"
    donor, _ = terrain_donor(compose_cfg, path)
    assert donor.rows is not None
    cfg = run_cfg(compose_cfg, "cl_matched", f"mode.donor={path}", "seed=23")
    assert cfg.mode.shuffle_every == 1
    # the oracle never sees the construction, which must draw nothing
    rng, oracle = np.random.default_rng(23), np.random.default_rng(23)
    lanes = ControlLanes(cfg, train_space(cfg), rng)
    assert rng.bit_generator.state == oracle.bit_generator.state
    for it, donor_rows in enumerate(donor.rows):
        _, rows = lanes.iteration(it, rng)
        np.testing.assert_array_equal(rows, oracle.permutation(donor_rows))
    assert rng.bit_generator.state == oracle.bit_generator.state


def test_matched_holds_one_permutation_for_the_run(
    compose_cfg: Compose, tmp_path: Path
) -> None:
    path = tmp_path / "d.curriculum.npz"
    donor = distinct_donor(compose_cfg, path)
    rows = matched_rows(compose_cfg, path, 0)
    lanes = donor_lanes(rows, donor)
    np.testing.assert_array_equal(np.sort(lanes), np.arange(LANES))
    assert not np.array_equal(lanes, np.arange(LANES))
    np.testing.assert_array_equal(np.sort(rows), np.sort(donor))
    # the run's seed picks the permutation
    other = matched_rows(compose_cfg, path, 0, "seed=1")
    assert not np.array_equal(other, rows)


def test_matched_redraws_the_permutation_every_block(
    compose_cfg: Compose, tmp_path: Path
) -> None:
    path = tmp_path / "d.curriculum.npz"
    donor = distinct_donor(compose_cfg, path)
    every = 15  # blocks of 15, 15 and 10 iterations
    # not the donor's seed (7)
    rows = matched_rows(compose_cfg, path, every, "seed=23")
    np.testing.assert_array_equal(np.sort(rows), np.sort(donor))
    # the oracle: block b's permutation comes from the seed's b-th child
    orders = [
        np.random.default_rng(child).permutation(LANES)  # [L] int64
        for child in np.random.SeedSequence(23).spawn(3)
    ]
    assert len({tuple(order) for order in orders}) == 3
    for it in range(ITERATIONS):
        expected = donor[it][orders[it // every]]  # [L] int
        np.testing.assert_array_equal(rows[it], expected)


def pooled_histogram(rows: np.ndarray) -> np.ndarray:
    """The oracle: the fraction of all (iteration, lane) rows on each row."""
    return np.bincount(rows.ravel(), minlength=TOP_ROW + 1) / rows.size


def test_static_draws_from_the_aggregated_histogram(
    compose_cfg: Compose, tmp_path: Path
) -> None:
    path = tmp_path / "d.curriculum.npz"
    donor, space = terrain_donor(compose_cfg, path)
    assert donor.rows is not None and donor.columns is not None
    lanes, _ = control_lanes(compose_cfg, "cl_static", path)
    levels, rows = replay(lanes)
    q = pooled_histogram(np.asarray(donor.rows))
    np.testing.assert_allclose(pooled_histogram(rows), q, atol=0.03)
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


def test_static_keeps_a_two_point_mix(
    compose_cfg: Compose, tmp_path: Path
) -> None:
    # every donor iteration: half the lanes on row 0, half on row 10
    cfg = run_cfg(compose_cfg, "terrain_cl")
    space = train_space(cfg)
    rng = np.random.default_rng(0)
    columns = space.uniform(rng, LANES)
    halves = np.repeat([0, TOP_ROW], LANES // 2)
    rows = np.stack([rng.permutation(halves) for _ in range(ITERATIONS)])
    levels = np.stack([space.shrink(columns, r / TOP_ROW) for r in rows])
    path = tmp_path / "d.curriculum.npz"
    write_trace(path, cfg, levels, columns, rows)
    lanes, _ = control_lanes(compose_cfg, "cl_static", path)
    _, drawn = replay(lanes)
    assert set(np.unique(drawn)) == {0, TOP_ROW}
    assert abs((drawn == 0).mean() - 0.5) < 0.03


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


# one iteration of 256 lanes x 20 steps; budgets of 2.2 and 39.1 of them
SCHEDULE_ITERATION = 256 * 20


@pytest.mark.parametrize("budget", [11264, 200192])
def test_scheduled_rows_follow_the_schedule(
    compose_cfg: Compose, budget: int
) -> None:
    lanes, cfg = control_lanes(
        compose_cfg,
        "cl_scheduled",
        None,
        "mode.schedule_start=0.2",
        "mode.schedule_end=0.9",
        "num_lanes=256",
        f"num_timesteps={budget}",
    )
    iterations = math.ceil(budget / SCHEDULE_ITERATION)
    _, rows = replay(lanes, iterations)
    # the oracle: progress = env steps done before the iteration / budget
    done = SCHEDULE_ITERATION * np.arange(iterations)
    target = TOP_ROW * (0.2 + 0.7 * done / budget)
    np.testing.assert_allclose(rows.mean(axis=1), target, atol=0.15)
    draws = np.random.default_rng(1)  # `replay`'s generator
    for t in range(iterations):
        low = np.floor(target[t])
        expected = low + (draws.random(cfg.num_lanes) < target[t] - low)
        np.testing.assert_array_equal(rows[t], expected)
    assert rows.min() >= 0 and rows.max() <= TOP_ROW
    # Terrain-CL's column draw: the same columns at the same seed
    terrain = TerrainLanes(
        train_space(cfg), np.random.default_rng(cfg.seed), cfg.num_lanes
    )
    np.testing.assert_array_equal(lanes.columns, terrain.columns)


def test_yoked_trains_where_the_donor_trained(
    compose_cfg: Compose, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # an ACCEL donor: explore iterations (replay 0) do not train
    cfg = run_cfg(compose_cfg, "accel")
    space = train_space(cfg)
    rng = np.random.default_rng(0)
    levels = np.stack([space.uniform(rng, LANES) for _ in range(ITERATIONS)])
    flags = rng.integers(0, 2, ITERATIONS)
    assert 0 < flags.sum() < ITERATIONS
    path = tmp_path / "accel.curriculum.npz"
    write_trace(path, cfg, levels, replay=flags)
    lanes, run = control_lanes(compose_cfg, "cl_yoked", path)
    trained = []

    def run_levels(_ctx: Any, ran: np.ndarray, train: bool) -> Any:
        trained.append(train)
        return {**{key: np.ones(len(ran)) for key in LANE_KEYS}, "levels": ran}

    monkeypatch.setattr(curricula, "run_levels", run_levels)
    ctx: Any = SimpleNamespace(cfg=run, control=lanes, rng=rng)
    outs = [
        curricula.run_iteration(ctx, LevelBuffer(8), it)
        for it in range(ITERATIONS)
    ]
    assert trained == [bool(f) for f in flags]
    assert [out["replay"] for out in outs] == flags.tolist()
    for it, out in enumerate(outs):
        np.testing.assert_array_equal(out["levels"], levels[it])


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
        out: dict[str, Any] = {
            key: np.ones(len(levels)) for key in (*LANE_KEYS, *FALLS)
        }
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
        (
            ("mode=cl_matched", "mode.donor=x.npz", "mode.shuffle_every=-1"),
            "shuffle_every=-1 must be >= 0",
        ),
        (("mode=cl_scheduled", "mode.shuffle_every=0"), "read by cl_matched"),
        (("mode=terrain_cl", "mode.shuffle_every=5"), "read by cl_matched"),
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
        (
            "cl_yoked",
            ("robot=go1", "robot.scale=1.5"),
            ("robot=go1", "robot.scale=2.0"),
            "robot scale 1.5 vs 2.0",
        ),
        ("cl_yoked", ("arena.pad_radius=0.25",), (), "arena.pad_radius"),
        ("cl_matched", ("envs_per_lane=2",), (), "envs_per_lane 2 vs 1"),
        ("cl_static", ("level_steps=40",), (), "steps per level 40 vs 20"),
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


def test_load_donor_lets_the_student_differ(
    compose_cfg: Compose, tmp_path: Path
) -> None:
    path = tmp_path / "d.curriculum.npz"
    terrain_donor(compose_cfg, path)
    run = run_cfg(
        compose_cfg,
        "cl_yoked",
        f"mode.donor={path}",
        "seed=3",
        "ppo.learning_rate=1e-3",
        "network.policy_hidden=[64,64]",
        "mode.student_entropy_coef=0.05",
        # ACCEL's mutation strength: no control mutates
        "level_space.n_edits=8",
    )
    assert load_donor(run, train_space(run)) is not None


def test_load_donor_announces_a_longer_donor(
    compose_cfg: Compose, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "d.curriculum.npz"
    terrain_donor(compose_cfg, path)
    for mode in ("cl_yoked", "cl_matched", "cl_static"):
        run = run_cfg(compose_cfg, mode, f"mode.donor={path}")
        load_donor(run, train_space(run))
        assert capsys.readouterr().out == ""
        half = f"num_timesteps={ITERATIONS // 2 * STEPS}"
        run = run_cfg(compose_cfg, mode, f"mode.donor={path}", half)
        load_donor(run, train_space(run))
        note = capsys.readouterr().out
        assert "holds 40 iterations; this run executes 20" in note
        assert f"{mode} uses the donor's first 20 only" in note


def test_load_donor_rejects_replay_flags_off_0_1(
    compose_cfg: Compose, tmp_path: Path
) -> None:
    cfg = run_cfg(compose_cfg, "accel")
    levels = np.full((ITERATIONS, LANES, 9), 0.5)
    flags = np.ones(ITERATIONS, int)
    flags[[0, 3]] = [-1, 2]
    path = tmp_path / "accel.curriculum.npz"
    write_trace(path, cfg, levels, replay=flags)
    run = run_cfg(compose_cfg, "cl_yoked", f"mode.donor={path}")
    with pytest.raises(
        ValueError, match=r"field replay holds \[-1, 2\]"
    ) as error:
        load_donor(run, train_space(run))
    assert str(path) in str(error.value)


def rewrite_robot(path: Path, robot: Any) -> None:
    """Replace the trace's recorded `robot` (None drops `robot.name`)."""
    with np.load(path) as npz:
        arrays = {name: npz[name] for name in npz.files}
    meta = json.loads(str(arrays["meta"]))
    if robot is None:
        del meta["robot"]["name"]
    else:
        meta["robot"] = robot
    arrays["meta"] = np.array(json.dumps(meta))
    with path.open("wb") as file:
        np.savez(file, **arrays)


@pytest.mark.parametrize(
    ("robot", "match"),
    [
        (None, "robot.name=None, not one of wojtek"),
        ({"name": "atlas"}, "robot.name='atlas', not one of"),
        ("go1", "robot='go1', not one of"),
        ({"name": "go1", "scale": -1.0}, "robot.scale: robot.scale=-1.0"),
    ],
)
def test_load_donor_names_malformed_robot_metadata(
    compose_cfg: Compose, tmp_path: Path, robot: Any, match: str
) -> None:
    path = tmp_path / "d.curriculum.npz"
    terrain_donor(compose_cfg, path)
    rewrite_robot(path, robot)
    run = run_cfg(compose_cfg, "cl_yoked", f"mode.donor={path}")
    with pytest.raises(ValueError, match=match) as error:
        load_donor(run, train_space(run))
    assert str(path) in str(error.value)
    assert "use a donor trace that train() wrote" in str(error.value)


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


@pytest.mark.parametrize(
    "mode", ["cl_yoked", "cl_matched", "cl_static", "cl_scheduled"]
)
def test_restore_control_inputs(
    compose_cfg: Compose, tmp_path: Path, mode: str
) -> None:
    path = tmp_path / "donor.curriculum.npz"
    _, space = terrain_donor(compose_cfg, path)
    cfg = run_cfg(compose_cfg, mode)
    if mode != "cl_scheduled":
        cfg.mode.donor = str(path)
    lanes = ControlLanes(cfg, space, np.random.default_rng(42))
    payload = pickle.dumps(lanes.state)
    state = pickle.loads(payload)
    if mode == "cl_yoked":
        assert isinstance(state, DonorReference)
        assert state.path == path and len(payload) < 1024
        restored = ControlLanes(cfg, space, np.random.default_rng(1), state)
        np.testing.assert_equal(replay(lanes), replay(restored))
        with path.open("ab") as file:
            file.write(b"changed")
        with pytest.raises(ValueError, match=f"{path}.*SHA-256"):
            ControlLanes(cfg, space, np.random.default_rng(1), state)
        path.unlink()
        cfg.resume = str(tmp_path / "yoked.state")
        with pytest.raises(FileNotFoundError) as error:
            ControlLanes(cfg, space, np.random.default_rng(1), state)
        for expected in (f"resume={cfg.resume}", str(path), state.sha256):
            assert expected in str(error.value)

    else:
        path.unlink()
        restored = ControlLanes(cfg, space, np.random.default_rng(1), state)
        np.testing.assert_equal(replay(lanes), replay(restored))


@pytest.mark.parametrize("every", [0, 1, 15])
def test_matched_continues_after_a_restart(
    compose_cfg: Compose, tmp_path: Path, every: int
) -> None:
    path = tmp_path / "donor.curriculum.npz"
    _, space = terrain_donor(compose_cfg, path)
    cfg = run_cfg(
        compose_cfg,
        "cl_matched",
        f"mode.donor={path}",
        f"mode.shuffle_every={every}",
        "seed=23",
    )
    rng = np.random.default_rng(cfg.seed)
    lanes = ControlLanes(cfg, space, rng)
    cut = 20  # inside the second block of 15
    for it in range(cut):
        lanes.iteration(it, rng)
    state, stream = pickle.dumps(lanes.state), rng.bit_generator.state
    # [T - cut, L] int, as `rows` below
    expected = [lanes.iteration(it, rng)[1] for it in range(cut, ITERATIONS)]

    # a resume, or a fork that keeps the curriculum, restores both
    resumed_rng = np.random.default_rng(99)
    before = resumed_rng.bit_generator.state
    resumed = ControlLanes(cfg, space, resumed_rng, pickle.loads(state))
    assert resumed_rng.bit_generator.state == before
    resumed_rng.bit_generator.state = stream
    rows = [
        resumed.iteration(it, resumed_rng)[1] for it in range(cut, ITERATIONS)
    ]
    np.testing.assert_array_equal(rows, expected)
    assert resumed_rng.bit_generator.state == rng.bit_generator.state
    if every != 1:
        assert resumed_rng.bit_generator.state == stream
        # a fork into the control builds it anew; the stream is not read
        fork_rng = np.random.default_rng(99)
        fork = ControlLanes(cfg, space, fork_rng)
        rows = [
            fork.iteration(it, fork_rng)[1] for it in range(cut, ITERATIONS)
        ]
        np.testing.assert_array_equal(rows, expected)
        assert fork_rng.bit_generator.state == before
