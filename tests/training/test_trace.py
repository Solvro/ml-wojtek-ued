from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from config.hfield_config import HFieldConfig
from hfield.level_space import LevelSpace, make_level_space
from training import curricula
from training.terrain_cl import TOP_ROW, TerrainLanes
from training.trace import (
    LANE_KEYS,
    CurriculumTrace,
    TraceRecorder,
    load_trace,
    trace_path,
)

LANES = 6
ITERATIONS = 12
STEPS = 1000
EVAL = {"eval/d0.5/success_rate": 0.25, "eval/d1.0/fall_rate": 0.5}


def lane_outputs(
    levels: np.ndarray, rng: np.random.Generator
) -> dict[str, Any]:
    """What `run_levels` returns per lane, random."""
    n = len(levels)
    return {
        "levels": levels,
        "lane_success": rng.choice([0.0, 0.5, 1.0], n),
        "lane_travel": rng.uniform(0.0, 2.0, n),
        "lane_cmd_distance": rng.uniform(0.0, 3.0, n),
        "lane_episode_return": rng.normal(size=n),
        "lane_returns": rng.normal(size=(n, 4)),
        "regret": rng.uniform(size=n).astype(np.float32),
        "score": rng.uniform(size=n),
        "lane_roughness": rng.uniform(size=n),
    }


def space_of(kind: str) -> LevelSpace:
    return make_level_space(kind, HFieldConfig(coarse_n=5), 2, 0.1)


def record_terrain_cl(
    space: LevelSpace, monkeypatch: pytest.MonkeyPatch
) -> tuple[TraceRecorder, list[dict[str, Any]]]:
    """`terrain_iteration` on fake lane outcomes, every output recorded."""
    rng = np.random.default_rng(0)
    lanes = TerrainLanes(space, rng, LANES)
    outcomes = np.random.default_rng(1)
    monkeypatch.setattr(
        curricula,
        "run_levels",
        lambda _ctx, levels, train: lane_outputs(levels, outcomes),
    )
    ctx: Any = SimpleNamespace(terrain=lanes, rng=rng)
    recorder = TraceRecorder({"seed": 3, "mode": "terrain_cl"}, lanes.columns)
    outs = []
    for it in range(ITERATIONS):
        out = curricula.terrain_iteration(ctx)
        recorder.add(out, (it + 1) * STEPS)
        if it % 5 == 0:
            recorder.add_eval(it, (it + 1) * STEPS, EVAL)
        outs.append(out)
    return recorder, outs


def save_and_load(recorder: TraceRecorder, tmp_path: Path) -> CurriculumTrace:
    path = trace_path(tmp_path / "run.pkl")
    recorder.save(path)
    assert path.name == "run.curriculum.npz"
    return load_trace(path)


@pytest.mark.parametrize("kind", ["param", "grid"])
def test_terrain_cl_trace_round_trip(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    space = space_of(kind)
    recorder, outs = record_terrain_cl(space, monkeypatch)
    trace = save_and_load(recorder, tmp_path)

    assert trace.iterations == ITERATIONS
    assert trace.levels.shape == (ITERATIONS, LANES, *space.shape)
    assert trace.levels.dtype == np.float64
    levels = np.stack([out["levels"] for out in outs])
    np.testing.assert_array_equal(trace.levels, levels)
    for key in LANE_KEYS:
        values = getattr(trace, key)
        assert values.shape == (ITERATIONS, LANES)
        np.testing.assert_array_equal(
            values, np.stack([out[key] for out in outs])
        )
    np.testing.assert_array_equal(trace.replay, np.ones(ITERATIONS))
    np.testing.assert_array_equal(
        trace.env_steps, STEPS * np.arange(1, ITERATIONS + 1)
    )
    assert trace.config == {"seed": 3, "mode": "terrain_cl"}
    np.testing.assert_array_equal(trace.eval_iteration, [0, 5, 10])
    np.testing.assert_array_equal(trace.eval_env_steps, [1000, 6000, 11000])
    assert set(trace.eval) == set(EVAL)
    for name, value in EVAL.items():
        np.testing.assert_array_equal(trace.eval[name], [value] * 3)


@pytest.mark.parametrize("kind", ["param", "grid"])
def test_terrain_cl_trace_invariants(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    space = space_of(kind)
    recorder, outs = record_terrain_cl(space, monkeypatch)
    trace = save_and_load(recorder, tmp_path)
    columns, rows = trace.columns, trace.rows
    promote, demote, top_reset = trace.promote, trace.demote, trace.top_reset
    assert columns is not None and rows is not None
    assert promote is not None and demote is not None
    assert top_reset is not None
    assert columns.shape == (LANES, *space.shape)
    assert rows.shape == promote.shape == (ITERATIONS, LANES)
    assert promote.dtype == demote.dtype == top_reset.dtype == bool
    for t in range(ITERATIONS):
        np.testing.assert_array_equal(
            trace.levels[t], space.shrink(columns, rows[t] / TOP_ROW)
        )
    for t in range(ITERATIONS - 1):
        moved = np.maximum(rows[t] + promote[t] - demote[t].astype(int), 0)
        kept = ~top_reset[t]
        np.testing.assert_array_equal(rows[t + 1][kept], moved[kept])
    # the fake outcomes exercise every move
    assert promote.any() and demote.any()
    # the levels the run rendered, from the loaded trace
    for t, out in enumerate(outs):
        np.testing.assert_array_equal(
            space.render(trace.levels[t]), space.render(out["levels"])
        )


def test_trace_is_read_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder, _ = record_terrain_cl(space_of("param"), monkeypatch)
    trace = save_and_load(recorder, tmp_path)
    with pytest.raises(ValueError, match="read-only"):
        trace.levels[0, 0, 0] = 1.0
    with pytest.raises(ValueError, match="read-only"):
        trace.eval["eval/d0.5/success_rate"][0] = 1.0
    config: Any = trace.config
    with pytest.raises(TypeError):
        config["seed"] = 4


def test_recorder_copies_what_it_records(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder, outs = record_terrain_cl(space_of("param"), monkeypatch)
    before = recorder.arrays()
    for out in outs:
        out["levels"][:] = 0.0
        out["lane_success"][:] = -1.0
    after = recorder.arrays()
    for name in ("levels", "lane_success", "rows", "columns"):
        np.testing.assert_array_equal(before[name], after[name])


@pytest.mark.parametrize("kind", ["param", "grid"])
def test_non_terrain_trace_has_no_rows(kind: str, tmp_path: Path) -> None:
    space = space_of(kind)
    rng = np.random.default_rng(0)
    recorder = TraceRecorder({"mode": "accel"}, None)
    for it in range(3):
        out = lane_outputs(space.uniform(rng, LANES), rng)
        recorder.add({**out, "replay": it % 2}, (it + 1) * STEPS)
    recorder.add_eval(2, 3 * STEPS, EVAL)
    trace = save_and_load(recorder, tmp_path)
    assert trace.levels.shape == (3, LANES, *space.shape)
    np.testing.assert_array_equal(trace.replay, [0, 1, 0])
    assert trace.columns is None and trace.rows is None
    assert trace.promote is None and trace.top_reset is None


def test_float32_grid_levels_render_alike_after_float64() -> None:
    # PAIRED's adversary emits float32 grid genomes; the trace stores float64
    space = space_of("grid")
    levels = space.uniform(np.random.default_rng(0), 4).astype(np.float32)
    np.testing.assert_array_equal(
        space.render(levels), space.render(levels.astype(np.float64))
    )
