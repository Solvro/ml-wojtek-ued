from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from config.schema import Score
from hfield.level_space import PARAMS
from training import curricula
from training.buffer import LevelBuffer
from training.build import mode_doraemon, train_space
from training.ncc import Ascent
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
