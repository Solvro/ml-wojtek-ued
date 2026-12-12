import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from config.hfield_config import HFieldConfig
from hfield.level_space import LevelSpace, make_level_space
from training import curricula
from training import trace as trace_module
from training.evaluate import EvalBatch
from training.terrain_cl import TOP_ROW, TerrainLanes
from training.trace import (
    ANTAGONIST,
    DORAEMON,
    EPISODES,
    FALLS,
    LANE_KEYS,
    LINEAGE,
    NCC,
    NOVELTY,
    PATH_FIELDS,
    RSDR,
    SNAPSHOTS,
    CurriculumTrace,
    TraceRecorder,
    load_trace,
    trace_path,
)

LANES = 6
ITERATIONS = 12
STEPS = 1000
EVAL = {"eval/d0.5/success_rate": 0.25, "eval/d1.0/fall_rate": 0.5}
CONFIG = {"seed": 3, "mode": {"curriculum": "terrain_cl"}, "tags": ["a"]}


def lane_outputs(
    levels: np.ndarray, rng: np.random.Generator
) -> dict[str, Any]:
    """What `run_levels` returns per lane, random."""
    n = len(levels)
    return {
        "levels": levels,
        "lane_fall_rate": np.zeros(n),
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
) -> tuple[TraceRecorder, list[dict[str, Any]], TerrainLanes]:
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
    recorder = TraceRecorder(CONFIG, lanes.columns, True)
    outs = []
    for it in range(ITERATIONS):
        out = curricula.terrain_iteration(ctx)
        recorder.add(out, (it + 1) * STEPS)
        if it % 5 == 0:
            recorder.add_eval(it, (it + 1) * STEPS, EVAL)
        outs.append(out)
    return recorder, outs, lanes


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
    recorder, outs, _ = record_terrain_cl(space, monkeypatch)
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
    assert trace.config["seed"] == 3
    assert trace.config["mode"] == {"curriculum": "terrain_cl"}
    assert trace.config["tags"] == ("a",)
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
    recorder, outs, _ = record_terrain_cl(space, monkeypatch)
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
    recorder, _, _ = record_terrain_cl(space_of("param"), monkeypatch)
    trace = save_and_load(recorder, tmp_path)
    with pytest.raises(ValueError, match="read-only"):
        trace.levels[0, 0, 0] = 1.0
    with pytest.raises(ValueError, match="read-only"):
        trace.eval["eval/d0.5/success_rate"][0] = 1.0
    config: Any = trace.config
    with pytest.raises(TypeError):
        config["seed"] = 4
    with pytest.raises(TypeError):
        config["mode"]["curriculum"] = "dr"
    with pytest.raises(AttributeError):
        config["tags"].append("b")


def test_recorder_copies_what_it_records(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder, outs, lanes = record_terrain_cl(space_of("param"), monkeypatch)
    # copies: `arrays()` may return the recorder's own arrays
    before = {name: array.copy() for name, array in recorder.arrays().items()}
    lanes.columns[:] = -1.0
    for out in outs:
        out["levels"][:] = 0.0
        out["lane_success"][:] = -1.0
        out["lane_row"][:] = -1
        out["lane_promote"][:] = ~out["lane_promote"]
    after = recorder.arrays()
    for name in ("levels", "lane_success", "rows", "promote", "columns"):
        np.testing.assert_array_equal(before[name], after[name])


@pytest.mark.parametrize("kind", ["param", "grid"])
def test_non_terrain_trace_has_no_rows(kind: str, tmp_path: Path) -> None:
    space = space_of(kind)
    rng = np.random.default_rng(0)
    recorder = TraceRecorder({"mode": {"curriculum": "dr"}}, None, False)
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


def saved_trace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A Terrain-CL trace as `TraceRecorder.save` writes it."""
    recorder, _, _ = record_terrain_cl(space_of("param"), monkeypatch)
    path = tmp_path / "t.curriculum.npz"
    recorder.save(path)
    return path


def rewrite(path: Path, changes: dict[str, Any]) -> None:
    """Replace npz members (None drops one)."""
    with np.load(path) as npz:
        arrays = {name: npz[name] for name in npz.files}
    for name, value in changes.items():
        if value is None:
            arrays.pop(name)
        else:
            arrays[name] = value
    with path.open("wb") as file:
        np.savez(file, **arrays)


def broken(arrays: dict[str, np.ndarray], change: str) -> dict[str, Any]:
    levels, rows = arrays["levels"], arrays["rows"]
    columns, success = arrays["columns"], arrays["lane_success"]
    return {
        "drop_score": {"score": None},
        "drop_columns": {"columns": None},
        "drop_promote": {"promote": None},
        "moves_without_rows": {"columns": None, "rows": None},
        "float32_levels": {"levels": levels.astype(np.float32)},
        "float32_columns": {"columns": columns.astype(np.float32)},
        "short_rows": {"rows": rows[:-1]},
        "fewer_lanes": {"lane_success": success[:, :-1]},
        "other_columns": {"columns": columns[:-1]},
        "float_rows": {"rows": rows.astype(float)},
        "list_meta": {"meta": np.array("[1]")},
        "broken_meta": {"meta": np.array("[")},
        "object_regret": {"regret": arrays["regret"].astype(object)},
    }[change]


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ("drop_score", r"missing field\(s\) \['score'\]"),
        ("drop_columns", r"without \['columns'\]"),
        ("drop_promote", r"\['demote', 'top_reset'\] without \['promote'\]"),
        (
            "moves_without_rows",
            r"moves \['promote', 'demote', 'top_reset'\] without",
        ),
        ("float32_levels", "field levels is float32, not float64"),
        ("float32_columns", "field columns is float32, not float64"),
        ("short_rows", "field rows is int64"),
        ("fewer_lanes", "field lane_success is float64"),
        ("other_columns", "field columns is float64"),
        ("float_rows", "field rows is float64"),
        ("list_meta", "field meta is not a JSON object"),
        ("broken_meta", "field meta is not JSON"),
        ("object_regret", "field regret: Object arrays cannot be loaded"),
    ],
)
def test_loader_rejects_a_layout_the_recorder_does_not_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str, match: str
) -> None:
    path = saved_trace(tmp_path, monkeypatch)
    with np.load(path) as npz:
        arrays = {name: npz[name] for name in npz.files}
    rewrite(path, broken(arrays, change))
    with pytest.raises((ValueError, TypeError), match=match) as error:
        load_trace(path)
    assert str(path) in str(error.value)


NO_MOVES = {"promote": None, "demote": None, "top_reset": None}


def test_a_control_trace_has_rows_without_moves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = saved_trace(tmp_path, monkeypatch)
    meta = json.dumps({**CONFIG, "mode": {"curriculum": "cl_matched"}})
    rewrite(path, {**NO_MOVES, "meta": np.array(meta)})
    trace = load_trace(path)
    assert trace.columns is not None and trace.rows is not None
    assert trace.promote is None and trace.demote is None
    assert trace.top_reset is None


def test_a_terrain_cl_trace_keeps_its_moves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = saved_trace(tmp_path, monkeypatch)
    assert load_trace(path).config["mode"]["curriculum"] == "terrain_cl"
    rewrite(path, NO_MOVES)
    with pytest.raises(ValueError, match="terrain_cl trace without its moves"):
        load_trace(path)


def test_loader_reads_only_its_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = saved_trace(tmp_path, monkeypatch)
    rewrite(path, {"extra": np.array([{"a": 1}], dtype=object)})
    assert load_trace(path).iterations == ITERATIONS


def test_interrupted_save_keeps_the_previous_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = saved_trace(tmp_path, monkeypatch)
    published = path.read_bytes()
    recorder, _, _ = record_terrain_cl(space_of("grid"), monkeypatch)

    def interrupted(file: Any, **_: Any) -> None:
        file.write(b"PK partial")
        raise KeyboardInterrupt

    monkeypatch.setattr(trace_module.np, "savez_compressed", interrupted)
    with pytest.raises(KeyboardInterrupt):
        recorder.save(path)
    assert path.read_bytes() == published
    assert [p.name for p in tmp_path.iterdir()] == [path.name]


@pytest.mark.parametrize("umask", [0o002, 0o022, 0o077])
def test_saved_trace_has_the_umask_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, umask: int
) -> None:
    recorder, _, _ = record_terrain_cl(space_of("param"), monkeypatch)
    path = tmp_path / "t.curriculum.npz"
    previous = os.umask(umask)
    try:
        recorder.save(path)
    finally:
        os.umask(previous)
    assert path.stat().st_mode & 0o777 == 0o666 & ~umask


def capture_recorder() -> TraceRecorder:
    rng = np.random.default_rng(42)
    space = space_of("param")
    recorder = TraceRecorder(
        {"mode": {"curriculum": "paired_evo"}}, None, False
    )
    levels = space.uniform(rng, 3)
    for it in range(2):
        out = lane_outputs(levels, rng)
        out.update(
            replay=it,
            lane_level_id=np.arange(3),
            lane_parent_id=np.array([-1, -1, 0]),
            lane_origin=np.array([0, 0, 2] if it == 0 else [1, 1, 1], "u1"),
            lane_fall_rate=np.array([0, 0.5, 1]),
            lane_prot_mean_return=rng.normal(size=3),
            lane_antag_max_return=rng.normal(size=3),
            lane_antag_success=np.array([1.0, 0.0, 0.0]),
            lane_antag_travel=rng.uniform(size=3),
        )
        recorder.add(out, (it + 1) * STEPS)
        episodes = [
            EvalBatch(
                d,
                levels * d,
                rng.random((3, 2)) < 0.5,
                rng.normal(size=(3, 2)).astype(np.float32),
            )
            for d in (0.25, 0.5)
        ]
        recorder.add_eval(it, (it + 1) * STEPS, EVAL, episodes)
    recorder.add_snapshot(1, 2 * STEPS, Path("run.snapshots/first/a.snapshot"))
    return recorder


def test_capture_round_trip_and_legacy_groups(tmp_path: Path) -> None:
    recorder = capture_recorder()
    trace = save_and_load(recorder, tmp_path)
    arrays = recorder.arrays()
    fields = (
        *ANTAGONIST,
        *LINEAGE,
        *FALLS,
        *EPISODES,
        "eval_episode_iteration",
        *SNAPSHOTS,
    )
    for key in fields:
        value = getattr(trace, key)
        np.testing.assert_array_equal(value, arrays[key])
        assert not value.flags.writeable
    assert arrays["eval_levels"].shape == (2, 3, 9)
    assert (
        arrays["eval_travel"].shape == arrays["eval_fell"].shape == (2, 2, 3, 2)
    )
    np.testing.assert_array_equal(arrays["snapshot_iteration"], [1])
    np.testing.assert_array_equal(arrays["snapshot_env_steps"], [2 * STEPS])
    path = trace_path(tmp_path / "run.pkl")
    rewrite(path, {key: None for key in fields})
    legacy = load_trace(path)
    assert all(getattr(legacy, key) is None for key in fields)


@pytest.mark.parametrize(
    ("field", "replacement", "match"),
    [
        ("lane_antag_travel", None, "without .*lane_antag_travel"),
        ("lane_parent_id", None, "without .*lane_parent_id"),
        ("eval_difficulties", None, "without .*eval_difficulties"),
        ("snapshot_iteration", None, "without .*snapshot_iteration"),
        ("lane_fall_rate", np.zeros((2, 2)), "field lane_fall_rate"),
        ("lane_antag_success", np.zeros(2), "field lane_antag_success"),
        ("lane_level_id", np.zeros((2, 3)), "field lane_level_id"),
        ("eval_travel", np.zeros((2, 3, 2, 2)), "field eval_travel"),
        ("snapshot_env_steps", np.zeros(2, int), "field snapshot_env_steps"),
    ],
)
def test_capture_group_layout(
    tmp_path: Path, field: str, replacement: np.ndarray | None, match: str
) -> None:
    path = tmp_path / "trace.npz"
    capture_recorder().save(path)
    rewrite(path, {field: replacement})
    with pytest.raises(ValueError, match=match):
        load_trace(path)


def test_changed_eval_levels_preserve_other_evaluations(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    recorder = capture_recorder()
    original = recorder.arrays()
    batches = [
        EvalBatch(d, levels, fell, travel)
        for d, levels, fell, travel in zip(
            original["eval_difficulties"],
            original["eval_levels"],
            original["eval_fell"][0],
            original["eval_travel"][0],
            strict=True,
        )
    ]
    b = batches[0]
    recorder.add_eval(2, 3 * STEPS, {"eval/other": 0.75}, [b])
    recorder.add_eval(
        3, 4 * STEPS, EVAL, [b._replace(levels=-b.levels), batches[1]]
    )
    recorder.add_eval(4, 5 * STEPS, EVAL, batches)
    assert sum("Eval levels changed" in r.message for r in caplog.records) == 1

    trace = save_and_load(recorder, tmp_path)
    np.testing.assert_array_equal(trace.eval_iteration, np.arange(5))
    np.testing.assert_array_equal(trace.eval_episode_iteration, [0, 1, 4])
    np.testing.assert_array_equal(
        trace.eval["eval/other"], [np.nan, np.nan, 0.75, np.nan, np.nan]
    )
    for key, value in EVAL.items():
        np.testing.assert_array_equal(
            trace.eval[key], [value, value, np.nan, value, value]
        )
    for key in ("eval_fell", "eval_travel"):
        np.testing.assert_array_equal(
            getattr(trace, key), original[key][[0, 1, 0]]
        )
    np.testing.assert_array_equal(trace.levels, original["levels"])


def test_snapshot_paths_keep_each_invocation(tmp_path: Path) -> None:
    recorder = capture_recorder()
    recorder.add_snapshot(2, 3 * STEPS, Path("run.snapshots/second/b.snapshot"))
    trace = save_and_load(recorder, tmp_path)
    np.testing.assert_array_equal(trace.snapshot_iteration, [1, 2])
    np.testing.assert_array_equal(
        trace.snapshot_path,
        ["run.snapshots/first/a.snapshot", "run.snapshots/second/b.snapshot"],
    )


def test_loads_capture_with_implicit_eval_and_snapshot_indices(
    tmp_path: Path,
) -> None:
    path = tmp_path / "trace.npz"
    capture_recorder().save(path)
    rewrite(path, {"eval_episode_iteration": None, "snapshot_path": None})
    trace = load_trace(path)
    assert trace.eval_episode_iteration is None and trace.snapshot_path is None
    np.testing.assert_array_equal(trace.snapshot_iteration, [1])
    assert trace.eval_fell is not None and trace.eval_fell.shape[0] == len(
        trace.eval_iteration
    )


@pytest.mark.parametrize(
    ("curriculum", "expected"),
    [
        ("dr", ()),
        ("accel", LINEAGE),
        ("plr", LINEAGE),
        ("paired", ANTAGONIST),
        ("paired_evo", (*ANTAGONIST, *LINEAGE)),
    ],
)
def test_mode_selects_lane_fields(
    curriculum: str, expected: tuple[str, ...]
) -> None:
    groups = (*FALLS, *ANTAGONIST, *LINEAGE)
    recorder = TraceRecorder({"mode": {"curriculum": curriculum}}, None, False)
    out = lane_outputs(np.zeros((3, 9)), np.random.default_rng(42))
    out.update({name: np.zeros(3) for name in groups})
    out["replay"] = 1
    recorder.add(out, STEPS)
    assert set(recorder.arrays()) & set(groups) == {*FALLS, *expected}
    missing = (expected or FALLS)[0]
    del out[missing]
    with pytest.raises(KeyError, match=missing):
        recorder.add(out, 2 * STEPS)


def test_cenie_records_each_lanes_novelty(tmp_path: Path) -> None:
    config = {"mode": {"curriculum": "accel", "novelty_coef": 0.5}}
    recorder = TraceRecorder(config, None, False)
    for it in range(2):
        out = lane_outputs(np.zeros((3, 9)), np.random.default_rng(it))
        out.update({name: np.zeros(3, np.int64) for name in LINEAGE})
        out.update(replay=it, lane_novelty=np.full(3, it, np.float32))
        recorder.add(out, (it + 1) * STEPS)
    trace = save_and_load(recorder, tmp_path)
    assert trace.lane_novelty is not None
    np.testing.assert_array_equal(trace.lane_novelty, [[0, 0, 0], [1, 1, 1]])
    path = trace_path(tmp_path / "run.pkl")
    rewrite(path, {"lane_novelty": None})
    assert load_trace(path).lane_novelty is None
    rewrite(path, {"lane_novelty": np.zeros(2)})
    with pytest.raises(ValueError, match="field lane_novelty"):
        load_trace(path)
    plain = TraceRecorder({"mode": {"curriculum": "accel"}}, None, False)
    plain.add(out, STEPS)
    assert not set(plain.arrays()) & set(NOVELTY)


def test_ncc_records_each_lanes_probability(tmp_path: Path) -> None:
    config = {"mode": {"curriculum": "plr", "ncc_lr": 0.1}}
    recorder = TraceRecorder(config, None, False)
    probs = np.array([[0.5, np.nan, 0.25], [0.1, 0.2, 0.3]])
    for it in range(2):
        out = lane_outputs(np.zeros((3, 9)), np.random.default_rng(it))
        out.update({name: np.zeros(3, np.int64) for name in LINEAGE})
        out.update(replay=it, lane_ncc_prob=probs[it])
        recorder.add(out, (it + 1) * STEPS)
    trace = save_and_load(recorder, tmp_path)
    assert trace.lane_ncc_prob is not None
    # an evicted level's NaN survives the round trip
    np.testing.assert_array_equal(trace.lane_ncc_prob, probs)
    path = trace_path(tmp_path / "run.pkl")
    rewrite(path, {"lane_ncc_prob": np.zeros(2)})
    with pytest.raises(ValueError, match="field lane_ncc_prob"):
        load_trace(path)
    plain = TraceRecorder({"mode": {"curriculum": "plr"}}, None, False)
    plain.add(out, STEPS)
    assert not set(plain.arrays()) & set(NCC)


def test_doraemon_records_each_iterations_beta(tmp_path: Path) -> None:
    recorder = TraceRecorder({"mode": {"curriculum": "doraemon"}}, None, False)
    a = np.arange(16.0).reshape(2, 8) + 1
    tracked = np.array([[0.0, 0.5, 1.0], [1.0, 1.0, 0.5]])
    for it in range(2):
        out = lane_outputs(np.zeros((3, 9)), np.random.default_rng(it))
        out.update(replay=1, doraemon_a=a[it], doraemon_b=2 * a[it])
        out["lane_tracked"] = tracked[it]
        recorder.add(out, (it + 1) * STEPS)
    trace = save_and_load(recorder, tmp_path)
    assert trace.doraemon_a is not None and trace.doraemon_b is not None
    np.testing.assert_array_equal(trace.doraemon_a, a)
    np.testing.assert_array_equal(trace.doraemon_b, 2 * a)
    # the success each update stepped on, per lane
    assert trace.lane_tracked is not None
    np.testing.assert_array_equal(trace.lane_tracked, tracked)
    path = trace_path(tmp_path / "run.pkl")
    rewrite(path, {"doraemon_a": np.zeros((2, 3))})
    with pytest.raises(ValueError, match="field doraemon_a"):
        load_trace(path)
    rewrite(path, {"doraemon_a": a, "lane_tracked": np.zeros((2, 8))})
    with pytest.raises(ValueError, match="field lane_tracked"):
        load_trace(path)
    plain = TraceRecorder({"mode": {"curriculum": "dr"}}, None, False)
    plain.add(out, STEPS)
    assert not set(plain.arrays()) & set(DORAEMON)


def test_path_records_its_stages_and_tracking(tmp_path: Path) -> None:
    recorder = TraceRecorder({"mode": {"curriculum": "path"}}, None, False)
    tracked = np.array([[0.0, 0.5, 1.0], [1.0, 1.0, 0.5]])
    for it in range(2):
        out = lane_outputs(np.zeros((3, 9)), np.random.default_rng(it))
        out.update({name: np.zeros(3, np.int64) for name in LINEAGE})
        out.update(replay=it, path_stage=it + 1, lane_tracked=tracked[it])
        recorder.add(out, (it + 1) * STEPS)
    trace = save_and_load(recorder, tmp_path)
    assert trace.path_stage is not None and trace.lane_tracked is not None
    np.testing.assert_array_equal(trace.path_stage, [1, 2])
    np.testing.assert_array_equal(trace.lane_tracked, tracked)
    # its tracking needs no DORAEMON Beta, and has the lineage of a buffer
    assert trace.doraemon_a is None and trace.lane_level_id is not None
    path = trace_path(tmp_path / "run.pkl")
    rewrite(path, {"path_stage": np.zeros((2, 3), np.int64)})
    with pytest.raises(ValueError, match="field path_stage"):
        load_trace(path)
    plain = TraceRecorder({"mode": {"curriculum": "accel"}}, None, False)
    plain.add(out, STEPS)
    assert not set(plain.arrays()) & set(PATH_FIELDS)


def test_rsdr_records_each_iterations_mixture(tmp_path: Path) -> None:
    recorder = TraceRecorder({"mode": {"curriculum": "rsdr"}}, None, False)
    rng = np.random.default_rng(0)
    weights = rng.normal(size=(2, 20))
    means = rng.normal(size=(2, 20, 8))
    chols = rng.normal(size=(2, 20, 8, 8))
    tracked = np.array([[0.0, 0.5, 1.0], [1.0, 1.0, 0.5]])
    for it in range(2):
        out = lane_outputs(np.zeros((3, 9)), np.random.default_rng(it))
        out.update(
            replay=1,
            rsdr_log_weights=weights[it],
            rsdr_means=means[it],
            rsdr_chols=chols[it],
            lane_tracked=tracked[it],
        )
        recorder.add(out, (it + 1) * STEPS)
    trace = save_and_load(recorder, tmp_path)
    assert trace.rsdr_means is not None and trace.rsdr_chols is not None
    np.testing.assert_array_equal(trace.rsdr_log_weights, weights)
    np.testing.assert_array_equal(trace.rsdr_means, means)
    np.testing.assert_array_equal(trace.rsdr_chols, chols)
    np.testing.assert_array_equal(trace.lane_tracked, tracked)
    assert trace.doraemon_a is None and trace.lane_level_id is None
    path = trace_path(tmp_path / "run.pkl")
    rewrite(path, {"rsdr_means": np.zeros((2, 20, 3))})
    with pytest.raises(ValueError, match="field rsdr_means"):
        load_trace(path)
    plain = TraceRecorder({"mode": {"curriculum": "doraemon"}}, None, False)
    out.update(doraemon_a=np.ones(8), doraemon_b=np.ones(8))
    plain.add(out, STEPS)
    assert not set(plain.arrays()) & set(RSDR[:-1])


def test_fork_keeps_parent_moves_and_child_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder, outs, lanes = record_terrain_cl(space_of("param"), monkeypatch)
    config = {
        "mode": {"curriculum": "cl_yoked"},
        "fork": {"iteration": ITERATIONS},
    }
    fork = TraceRecorder(config, lanes.columns, False)
    recorder.add_snapshot(0, STEPS, Path("d/old.snapshot"))
    fork = fork.continue_from(recorder, tmp_path, tmp_path / "child", fork=True)
    fork.add(outs[-1], STEPS * (ITERATIONS + 1))
    fork.add_eval(ITERATIONS, STEPS * (ITERATIONS + 1), EVAL)
    joined = save_and_load(fork, tmp_path)
    assert joined.rows is not None
    np.testing.assert_array_equal(
        joined.rows[:ITERATIONS], recorder.arrays()["rows"]
    )
    assert joined.promote is None
    np.testing.assert_array_equal(
        joined.segments[0]["promote"], recorder.arrays()["promote"]
    )
    assert joined.segments[1]["start"] == ITERATIONS
    np.testing.assert_array_equal(joined.snapshot_path, ["../d/old.snapshot"])
    fork.add_snapshot(
        ITERATIONS, STEPS * (ITERATIONS + 1), Path("new.snapshot")
    )
    replica = TraceRecorder(config, lanes.columns, False).continue_from(
        fork,
        tmp_path / "child",
        tmp_path,
        fork=False,
    )
    np.testing.assert_array_equal(
        replica.arrays()["snapshot_path"],
        ["d/old.snapshot", "child/new.snapshot"],
    )
