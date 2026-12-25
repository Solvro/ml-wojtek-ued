from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from config.hfield_config import HFieldConfig
from config.schema import Score
from hfield.level_space import AXES, PARAMS, ParamSpace
from training import curricula
from training.archive import FLAT, Archive
from training.buffer import LevelBuffer
from training.build import mode_doraemon, mode_path, mode_rsdr, train_space
from training.ncc import Ascent
from training.rsdr import to_box
from training.state import mode_buffer

Compose = Callable[..., Any]


def fake_run_levels(returns: list[float]) -> Callable[..., dict[str, Any]]:
    def run(_: Any, levels: np.ndarray, train: bool) -> dict[str, Any]:
        return {
            "score": np.full(len(levels), 7.0),
            "lane_episode_return": np.array(returns),
            "lane_roughness": np.zeros(len(levels)),
            "levels": levels,
        }

    return run


def accel_ctx(compose_cfg: Compose, mode: str) -> Any:
    cfg = compose_cfg("train", f"mode={mode}", "name=t", "num_lanes=2")
    space = SimpleNamespace(
        shape=(2,),
        mutate=lambda level, rng, grow_max: level + 1.0,
        easy=lambda rng, n, scale: np.zeros((n, 2)),
    )
    return SimpleNamespace(
        cfg=cfg,
        rng=np.random.default_rng(0),
        space=space,
        children=np.zeros((0, 2)),
        child_parent_ids=np.empty(0, dtype=np.int64),
    )


@pytest.mark.parametrize("mode", ["accel_lp", "accel"])
def test_accel_lp_scores_children_as_fresh_levels_until_replayed(
    compose_cfg: Compose, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    ctx = accel_ctx(compose_cfg, mode)
    ctx.cfg.mode.replay_prob = 1.0
    buffer = LevelBuffer(8)
    levels = np.array([[0.0, 0.0], [5.0, 5.0]])
    buffer.add(levels, np.zeros(2), 0, np.zeros(2), np.array([1.0, 2.0]))
    monkeypatch.setattr(buffer, "sample", lambda *_: np.array([1, 0]))
    monkeypatch.setattr(curricula, "run_levels", fake_run_levels([3.0, 0.5]))
    replay = curricula.accel_iteration(ctx, buffer, 1)
    np.testing.assert_array_equal(buffer.last_return, [0.5, 3.0])
    np.testing.assert_array_equal(ctx.children, [[6.0, 6.0], [1.0, 1.0]])

    ctx.cfg.mode.replay_prob = 0.0
    monkeypatch.setattr(curricula, "run_levels", fake_run_levels([2.0, 1.0]))
    explore = curricula.accel_iteration(ctx, buffer, 2)
    np.testing.assert_array_equal(buffer.last_return[-2:], [2.0, 1.0])

    ctx.cfg.mode.replay_prob = 1.0
    monkeypatch.setattr(buffer, "sample", lambda *_: np.array([2, 3]))
    monkeypatch.setattr(curricula, "run_levels", fake_run_levels([2.5, 0.0]))
    child_replay = curricula.accel_iteration(ctx, buffer, 3)
    if ctx.cfg.mode.score == Score.lp:
        np.testing.assert_allclose(replay["score"], [1.0, -0.5])
        np.testing.assert_array_equal(explore["score"], [0.0, 0.0])
        np.testing.assert_allclose(child_replay["score"], [0.5, -1.0])
        np.testing.assert_allclose(buffer.scores, [-0.5, 1.0, 0.5, -1.0])
    else:
        np.testing.assert_array_equal(explore["score"], [7.0, 7.0])


def test_fresh_explore_levels_score_zero_under_lp(
    compose_cfg: Compose, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = accel_ctx(compose_cfg, "accel_lp")
    monkeypatch.setattr(curricula, "run_levels", fake_run_levels([0.3, 0.9]))
    out = curricula.accel_iteration(ctx, LevelBuffer(8), 0)
    np.testing.assert_array_equal(out["score"], [0.0, 0.0])


def test_buffered_lineage_survives_queue_replacement_and_eviction(
    compose_cfg: Compose, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = accel_ctx(compose_cfg, "accel")
    buffer = LevelBuffer(2)
    scores = iter(([4, 6], [4, 6], [5, 5], [12, 10], [10, 12], [13, 14]))

    def rollout(_: Any, levels: np.ndarray, train: bool) -> dict[str, Any]:
        return {
            "score": np.array(next(scores)),
            "lane_episode_return": np.zeros(2),
            "lane_roughness": np.zeros(2),
        }

    monkeypatch.setattr(curricula, "run_levels", rollout)
    draws = iter(([0, 1], [1, 1], [0, 1]))
    monkeypatch.setattr(buffer, "sample", lambda *_: np.array(next(draws)))

    def iteration(it: int, replay: bool) -> dict[str, Any]:
        ctx.cfg.mode.replay_prob = float(replay)
        return curricula.accel_iteration(ctx, buffer, it)

    fresh = iteration(0, False)
    roots = fresh["lane_level_id"]
    assert roots[0] != roots[1]
    np.testing.assert_array_equal(fresh["lane_parent_id"], [-1, -1])
    np.testing.assert_array_equal(fresh["lane_origin"], [0, 0])
    first_replay = iteration(1, True)
    np.testing.assert_array_equal(first_replay["lane_level_id"], roots)
    np.testing.assert_array_equal(first_replay["lane_parent_id"], [-1, -1])
    np.testing.assert_array_equal(first_replay["lane_origin"], [1, 1])
    iteration(2, True)  # replaces the first queue with two siblings
    children = iteration(3, False)
    siblings = children["lane_level_id"]
    np.testing.assert_array_equal(children["lane_parent_id"], roots[[1, 1]])
    np.testing.assert_array_equal(children["lane_origin"], [2, 2])

    # Both roots were evicted. The lower-scoring sibling is now first.
    replay = iteration(4, True)
    np.testing.assert_array_equal(replay["lane_level_id"], siblings[::-1])
    np.testing.assert_array_equal(replay["lane_parent_id"], roots[[1, 1]])
    np.testing.assert_array_equal(replay["lane_origin"], [1, 1])
    grandchildren = iteration(5, False)
    np.testing.assert_array_equal(
        grandchildren["lane_parent_id"], siblings[::-1]
    )
    np.testing.assert_array_equal(grandchildren["lane_origin"], [2, 2])
    assert len(set(np.r_[roots, siblings, grandchildren["lane_level_id"]])) == 6


class FakeCoverage:
    """Novelty = the mean of a level's pairs; records the `train` flags."""

    def __init__(self) -> None:
        self.trained: list[bool] = []

    def score(self, pairs: np.ndarray, train: bool, _: Any) -> np.ndarray:
        self.trained.append(train)
        return pairs.mean(axis=(1, 2))

    def stats(self) -> dict[str, float]:
        return {"gmm_components": 6, "gmm_silhouette": 0.5}


def cenie_run_levels(_: Any, levels: np.ndarray, train: bool) -> dict[str, Any]:
    out = fake_run_levels([0.0] * len(levels))(_, levels, train)
    return {**out, "lane_pairs": np.repeat(levels[:, None], 4, axis=1)}


def test_accel_cenie_stores_each_visit_novelty(
    compose_cfg: Compose, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = accel_ctx(compose_cfg, "accel_cenie")
    ctx.coverage = FakeCoverage()
    ctx.next_key = lambda: None
    monkeypatch.setattr(curricula, "run_levels", cenie_run_levels)
    buffer = LevelBuffer(8, novelty_coef=ctx.cfg.mode.novelty_coef)
    explore = curricula.accel_iteration(ctx, buffer, 0)
    np.testing.assert_array_equal(buffer.novelty, [0.0, 0.0])
    np.testing.assert_array_equal(explore["lane_novelty"], [0.0, 0.0])
    assert "lane_pairs" not in explore
    assert explore["gmm_components"] == 6

    buffer.levels = [np.array([0.0, 0.0]), np.array([5.0, 5.0])]
    ctx.cfg.mode.replay_prob = 1.0
    monkeypatch.setattr(buffer, "sample", lambda *_: np.array([1, 0]))
    replay = curricula.accel_iteration(ctx, buffer, 1)
    np.testing.assert_array_equal(buffer.novelty, [0.0, 5.0])
    assert replay["novelty_mean"] == 2.5
    assert ctx.coverage.trained == [False, True]


def traced_run_levels(
    atpl: list[float],
) -> Callable[..., dict[str, Any]]:
    """Positive value loss 7 on every lane, the given ATPL per lane."""

    def run(_: Any, levels: np.ndarray, train: bool) -> dict[str, Any]:
        out = fake_run_levels([0.0] * len(levels))(_, levels, train)
        return {**out, "lane_atpl": np.array(atpl)}

    return run


def test_traced_scores_value_loss_plus_transition_loss(
    compose_cfg: Compose, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = accel_ctx(compose_cfg, "traced")
    mode = ctx.cfg.mode
    buffer = LevelBuffer(8, colearn_coef=mode.colearn_coef)
    monkeypatch.setattr(curricula, "run_levels", traced_run_levels([1.0, 2.0]))
    explore = curricula.accel_iteration(ctx, buffer, 0)
    expected = 7.0 + mode.transition_coef * np.array([1.0, 2.0])
    np.testing.assert_allclose(explore["score"], expected)
    np.testing.assert_allclose(buffer.scores, expected)
    assert explore["atpl_mean"] == 1.5
    # only a replay measures Co-Learnability
    assert "colearnability" not in explore

    mode.replay_prob = 1.0
    monkeypatch.setattr(buffer, "sample", lambda *_: np.array([1, 0]))
    monkeypatch.setattr(curricula, "run_levels", traced_run_levels([0.0, 0.0]))
    replay = curricula.accel_iteration(ctx, buffer, 1)
    np.testing.assert_allclose(buffer.scores, [7.0, 7.0])
    # both levels' difficulty fell by their transition term
    assert replay["colearnability"] == pytest.approx(1.5 * mode.transition_coef)
    np.testing.assert_array_equal(replay["lane_atpl"], [0.0, 0.0])


def scored_by_level(_: Any, levels: np.ndarray, train: bool) -> dict[str, Any]:
    """Each level's score is a tenth of its first coordinate."""
    out = fake_run_levels([0.0] * len(levels))(_, levels, train)
    return {**out, "score": levels[:, 0] / 10.0}


def test_ncc_teaches_after_every_buffer_change(
    compose_cfg: Compose, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = accel_ctx(compose_cfg, "ncc")
    ctx.space.uniform = lambda rng, n: np.arange(2.0 * n).reshape(n, 2)
    buffer = mode_buffer(ctx.cfg)
    assert buffer.teacher == Ascent(0.1, 0.05, 1e-5)
    monkeypatch.setattr(curricula, "run_levels", scored_by_level)
    ctx.cfg.mode.replay_prob = 0.0
    explore = curricula.accel_iteration(ctx, buffer, 0)
    np.testing.assert_allclose(buffer.scores, [0.0, 0.2])
    # one step from uniform toward the higher score
    prob = explore["lane_ncc_prob"]
    assert prob.sum() == pytest.approx(1.0) and prob[1] > prob[0]
    assert explore["ncc_max_prob"] == prob[1]
    assert 0 < explore["ncc_entropy"] < np.log(2)

    ctx.cfg.mode.replay_prob = 1.0
    replay = curricula.accel_iteration(ctx, buffer, 1)
    assert replay["replay"] == 1
    np.testing.assert_array_equal(
        replay["lane_ncc_prob"], buffer.probability(replay["lane_level_id"])
    )
    assert buffer.y[1] > prob[1]  # a second step further


def test_without_ncc_the_buffer_has_no_teacher(
    compose_cfg: Compose, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = accel_ctx(compose_cfg, "accel")
    buffer = mode_buffer(ctx.cfg)
    assert buffer.teacher is None
    monkeypatch.setattr(curricula, "run_levels", scored_by_level)
    out = curricula.accel_iteration(ctx, buffer, 0)
    assert not [key for key in out if "ncc" in key]


def test_doraemon_trains_on_its_beta_then_updates_it(
    compose_cfg: Compose, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = compose_cfg("train", "mode=doraemon", "name=t", "num_lanes=64")
    teacher = mode_doraemon(cfg.mode)
    assert teacher is not None
    ctx: Any = SimpleNamespace(
        cfg=cfg,
        rng=np.random.default_rng(0),
        space=train_space(cfg),
        doraemon=teacher,
    )
    runs = []

    def run(_: Any, levels: np.ndarray, train: bool) -> dict[str, Any]:
        runs.append((levels, train))
        # it steps on command tracking, not on the fixed-threshold success
        n = len(levels)
        return {"lane_success": np.zeros(n), "lane_tracked": np.ones(n)}

    monkeypatch.setattr(curricula, "run_levels", run)
    a, b, _ = teacher.state()
    out = curricula.run_iteration(ctx, LevelBuffer(1), 0)
    ((levels, train),) = runs
    assert train and out["replay"] == 1
    # the genomes are the Beta's draws, the noise seed a uniform draw after
    rng = np.random.default_rng(0)
    genomes = rng.beta(a, b, (64, len(PARAMS)))
    np.testing.assert_array_equal(levels[:, : len(PARAMS)], genomes)
    np.testing.assert_array_equal(levels[:, -1], rng.uniform(0, 1, 64))
    # the trace gets the Beta they came from, then it takes its step
    np.testing.assert_array_equal(out["doraemon_a"], a)
    np.testing.assert_array_equal(out["doraemon_b"], b)
    assert out["doraemon/update"] == 0 and teacher.reached
    assert out["doraemon/entropy"] > -16.6 and not np.array_equal(teacher.a, a)


def test_doraemon_iteration_needs_its_teacher(compose_cfg: Compose) -> None:
    ctx: Any = SimpleNamespace(cfg=compose_cfg("train", "mode=dr", "name=t"))
    ctx.doraemon = mode_doraemon(ctx.cfg.mode)
    assert ctx.doraemon is None
    with pytest.raises(ValueError, match="mode.curriculum=doraemon"):
        curricula.doraemon_iteration(ctx)


def test_rsdr_trains_on_its_mixture_then_updates_it(
    compose_cfg: Compose, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = compose_cfg("train", "mode=rsdr", "name=t", "num_lanes=64")
    sampler = mode_rsdr(cfg)
    assert sampler is not None and sampler.beta == -20.0
    ctx: Any = SimpleNamespace(
        cfg=cfg,
        rng=np.random.default_rng(0),
        space=train_space(cfg),
        rsdr=sampler,
    )
    runs = []

    def run(_: Any, levels: np.ndarray, train: bool) -> dict[str, Any]:
        runs.append((levels, train))
        # J is command tracking, not the fixed-threshold success
        tracked = 1.0 - levels[:, 0]
        return {"lane_success": np.zeros(len(levels)), "lane_tracked": tracked}

    monkeypatch.setattr(curricula, "run_levels", run)
    before = sampler.state()
    out = curricula.run_iteration(ctx, LevelBuffer(1), 0)
    ((levels, train),) = runs
    assert train and out["replay"] == 1
    # the genomes are the mixture's draws, the noise seed a uniform draw
    # after
    twin = mode_rsdr(cfg)
    assert twin is not None
    twin.restore(before)
    rng = np.random.default_rng(0)
    genomes = to_box(twin.sample(rng, 64)[0])
    np.testing.assert_array_equal(levels[:, : len(PARAMS)], genomes)
    np.testing.assert_array_equal(levels[:, -1], rng.uniform(0, 1, 64))
    # the trace gets the mixture they came from, then it takes its step
    for key in ("log_weights", "means", "chols"):
        np.testing.assert_array_equal(out[f"rsdr_{key}"], before[key])
    assert out["rsdr/updated"] > 0
    assert not np.array_equal(sampler.means, before["means"])
    assert out["rsdr/train_success"] == pytest.approx(
        np.mean(1 - genomes[:, 0])
    )


def test_rsdr_iteration_needs_its_sampler(compose_cfg: Compose) -> None:
    ctx: Any = SimpleNamespace(cfg=compose_cfg("train", "mode=dr", "name=t"))
    ctx.rsdr = mode_rsdr(ctx.cfg)
    assert ctx.rsdr is None
    with pytest.raises(ValueError, match="mode.curriculum=rsdr"):
        curricula.rsdr_iteration(ctx)


def path_ctx(compose_cfg: Compose, *overrides: str) -> Any:
    cfg = compose_cfg(
        "train",
        "mode=path",
        "name=t",
        "num_lanes=4",
        "mode.path_fifo=6",
        "mode.buffer_size=8",
        *overrides,
    )
    space = train_space(cfg)
    return SimpleNamespace(
        cfg=cfg,
        rng=np.random.default_rng(0),
        space=space,
        path=mode_path(cfg, space.shape),
        children=np.zeros((0, *space.shape)),
        child_parent_ids=np.empty(0, dtype=np.int64),
    )


def tracking(
    tracked: list[float], runs: list[tuple[np.ndarray, bool]]
) -> Callable[..., dict[str, Any]]:
    def run(_: Any, levels: np.ndarray, train: bool) -> dict[str, Any]:
        runs.append((levels.copy(), train))
        n = len(levels)
        return {
            "score": np.full(n, 0.5),
            "lane_episode_return": np.arange(n, dtype=float),
            "lane_roughness": np.zeros(n),
            "levels": levels,
            "lane_tracked": np.array(tracked),
        }

    return run


def test_path_fills_its_heads_then_grows_paths_from_mastered_ones(
    compose_cfg: Compose, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = path_ctx(compose_cfg)
    buffer = mode_buffer(ctx.cfg)
    runs: list[tuple[np.ndarray, bool]] = []
    monkeypatch.setattr(curricula, "run_levels", tracking([1, 0, 0, 0], runs))
    fill = curricula.run_iteration(ctx, buffer, 0)
    assert fill["replay"] == 0 and not runs[0][1] and fill["path_stage"] == 1
    np.testing.assert_array_equal(fill["lane_parent_id"], [-1] * 4)
    np.testing.assert_array_equal(fill["lane_origin"], [0] * 4)
    curricula.run_iteration(ctx, buffer, 1)
    heads = ctx.path
    # 8 sources ran; the oldest 2 left the 6-head FIFO
    np.testing.assert_array_equal(heads.level_ids, np.arange(2, 8))
    np.testing.assert_array_equal(heads.last_return, [2, 3, 0, 1, 2, 3])

    out = curricula.run_iteration(ctx, buffer, 2)
    levels, train = runs[2]
    assert train and out["replay"] == 1 and out["path_stage"] == 1
    assert (out["path_mastered"], out["path_stuck"]) == (1, 0)
    np.testing.assert_array_equal(out["lane_origin"], [1] * 4)
    # lane 0's head was mastered: its forward child took its place at the
    # tail, one edit deeper on its path
    parent = out["lane_level_id"][0]
    assert parent not in heads.level_ids and heads.level_ids[-1] == 8
    assert heads.parent_ids[-1] == parent and heads.depth[-1] == 1
    child = heads.levels[-1]
    assert 0 < np.count_nonzero(child != levels[0]) <= 3
    assert child[-1] == levels[0][-1]
    np.testing.assert_array_equal(heads.visits[:-1].sum(), 3)
    assert len(heads) == 6 and len(buffer) == 0
    assert out["path_heads"] == 6 and out["path_depth_max"] == 1


def test_path_replaces_a_head_stuck_for_its_patience(
    compose_cfg: Compose, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = path_ctx(compose_cfg, "mode.path_fifo=4", "mode.path_patience=2")
    buffer = mode_buffer(ctx.cfg)
    monkeypatch.setattr(curricula, "run_levels", tracking([0] * 4, []))
    curricula.run_iteration(ctx, buffer, 0)
    assert curricula.run_iteration(ctx, buffer, 1)["path_stuck"] == 0
    second = curricula.run_iteration(ctx, buffer, 2)
    # every head was replayed twice unmastered: four fresh sources
    assert second["path_stuck"] == 4
    np.testing.assert_array_equal(np.sort(ctx.path.level_ids), np.arange(4, 8))
    assert (ctx.path.parent_ids == -1).all() and (ctx.path.visits == 0).all()


def test_path_moves_its_heads_to_the_buffer_then_edits_mastered_ones(
    compose_cfg: Compose, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 10 iterations of 4 x 32 x 300 steps: stage 2 from the second
    ctx = path_ctx(
        compose_cfg,
        "num_timesteps=384000",
        "mode.path_switch=0.1",
        "mode.path_fifo=4",
        "mode.replay_prob=1",
    )
    buffer = mode_buffer(ctx.cfg)
    assert (buffer.temperature, buffer.staleness) == (0.1, 0.5)
    monkeypatch.setattr(curricula, "run_levels", tracking([0, 1, 1, 0], []))
    fill = curricula.run_iteration(ctx, buffer, 0)
    heads = ctx.path.levels.copy()
    monkeypatch.setattr(buffer, "sample", lambda *_: np.arange(4))
    out = curricula.run_iteration(ctx, buffer, 1)
    assert out["path_stage"] == 2 and out["replay"] == 1 and not len(ctx.path)
    # the heads joined the buffer under their IDs, then were replayed
    np.testing.assert_array_equal(buffer.level_ids, fill["lane_level_id"])
    np.testing.assert_array_equal(np.stack(buffer.levels), heads)
    assert (buffer.parent_ids == -1).all() and (buffer.last_seen == 1).all()
    # lanes 1 and 2 mastered; a quarter of 4 lanes is one base, the easier
    # by return minus PVL: lane 2, four forward children of it
    np.testing.assert_array_equal(
        ctx.child_parent_ids, [fill["lane_level_id"][2]] * 4
    )
    assert len(ctx.children) == 4
    assert all(child[-1] == heads[2][-1] for child in ctx.children)

    ctx.cfg.mode.replay_prob = 0.0
    explore = curricula.run_iteration(ctx, buffer, 2)
    assert explore["replay"] == 0 and explore["path_stage"] == 2
    np.testing.assert_array_equal(explore["lane_origin"], [2] * 4)
    assert len(buffer) == 8

    # a replay without a mastered lane queues nothing: fresh levels next
    ctx.cfg.mode.replay_prob = 1.0
    monkeypatch.setattr(curricula, "run_levels", tracking([0] * 4, []))
    curricula.run_iteration(ctx, buffer, 3)
    assert not len(ctx.children) and not len(ctx.child_parent_ids)
    ctx.cfg.mode.replay_prob = 0.0
    fresh = curricula.run_iteration(ctx, buffer, 4)
    np.testing.assert_array_equal(fresh["lane_origin"], [0] * 4)
    np.testing.assert_array_equal(fresh["lane_parent_id"], [-1] * 4)


def test_path_iteration_needs_its_heads(compose_cfg: Compose) -> None:
    ctx: Any = SimpleNamespace(cfg=compose_cfg("train", "mode=accel", "name=t"))
    ctx.path = mode_path(ctx.cfg, (9,))
    assert ctx.path is None
    with pytest.raises(ValueError, match="mode.curriculum=path"):
        curricula.path_iteration(ctx, LevelBuffer(1), 0)


def test_forward_edits_need_the_param_space(compose_cfg: Compose) -> None:
    cfg = compose_cfg("train", "mode=path", "name=t", "level_space=grid")
    ctx: Any = SimpleNamespace(cfg=cfg, space=train_space(cfg))
    with pytest.raises(TypeError, match="level_space=param"):
        curricula.forward(ctx, np.zeros(ctx.space.shape))


def qd_levels(axis: str, magnitudes: list[float]) -> np.ndarray:
    _, index, end = next(a for a in AXES if a[0] == axis)
    levels = np.tile(np.append(FLAT, 0.5), (len(magnitudes), 1))
    levels[:, index] = FLAT[index] + (end - FLAT[index]) * np.array(magnitudes)
    return levels


@pytest.mark.parametrize(
    ("mode", "mastered", "crosses"),
    [
        # one mastered axis: every crossover lane falls back
        ("qd_cross", {"gaps": [0.05]}, 0),
        # the last half of the 14 non-fresh lanes
        ("qd_cross", {"gaps": [0.05], "rough": [0.05]}, 7),
        # every gaps bin mastered: its 2 stepping lanes (j = 5, 12) cross too
        ("qd_cross", {"gaps": [0.05 + 0.1 * b for b in range(10)]}, 0),
        (
            "qd_cross",
            {"gaps": [0.05 + 0.1 * b for b in range(10)], "rough": [0.05]},
            8,
        ),
        (
            "qd",
            {"gaps": [0.05 + 0.1 * b for b in range(10)], "rough": [0.05]},
            0,
        ),
    ],
)
def test_qd_crossover_lanes(
    compose_cfg: Compose,
    mode: str,
    mastered: dict[str, list[float]],
    crosses: int,
) -> None:
    space = ParamSpace(
        HFieldConfig(amplitude=0.3, coarse_n=13, pad_radius=0.55, pad_taper=0.2)
    )
    cfg = compose_cfg("train", f"mode={mode}", "name=t")
    ctx: Any = SimpleNamespace(
        cfg=cfg, rng=np.random.default_rng(0), space=space
    )
    archive = Archive(cfg.mode.qd_bins, cfg.mode.qd_cell_size)
    levels = np.concatenate([qd_levels(a, m) for a, m in mastered.items()])
    n = len(levels)
    archive.add(levels, np.ones(n), np.arange(n), np.full(n, -1), 0)
    _, _, _, got = curricula.qd_children(ctx, archive, 14)
    assert got == crosses


class CellOf:
    """A learned descriptor stand-in: a level's cell is its first value."""

    def describe(self, levels: np.ndarray) -> np.ndarray:
        return levels[:, 0].astype(np.int64)


def stone_cell(slot: int, magnitude: int, background: int = 0) -> int:
    return (slot * 10 + magnitude) * 3 + background


@pytest.mark.parametrize(
    ("candidates", "expected"),
    [
        # one bin up in the parent's slot wins over a higher bin
        ([stone_cell(1, 3), stone_cell(2, 5), stone_cell(2, 3, 2)], 2),
        # else the highest bin in the slot
        ([stone_cell(1, 3), stone_cell(2, 5), stone_cell(2, 1)], 1),
        # else the first mutation
        ([stone_cell(4, 3), stone_cell(0, 5)], 0),
    ],
)
def test_learned_stepping_stone_lands_one_bin_up(
    compose_cfg: Compose, candidates: list[int], expected: int
) -> None:
    queue = iter(np.tile(candidates, -(-16 // len(candidates))))
    space = SimpleNamespace(
        mutate=lambda level, rng, grow_max: np.array([next(queue), 0.0])
    )
    cfg = compose_cfg("train", "mode=qd_sae", "name=t")
    ctx: Any = SimpleNamespace(
        cfg=cfg, rng=np.random.default_rng(0), space=space
    )
    archive = Archive(10, 1, CellOf())  # ty: ignore[invalid-argument-type]
    archive.levels = np.array([[stone_cell(2, 2), 0.0]] * len(archive.levels))
    archive.filled[stone_cell(2, 2)] = True
    child = curricula.learned_stone(ctx, archive, stone_cell(2, 2))
    assert child[0] == candidates[expected]
