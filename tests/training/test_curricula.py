from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from config.schema import Score
from training import curricula
from training.buffer import LevelBuffer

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
    assert not {"novelty", "lane_pairs"} & explore.keys()
    assert explore["gmm_components"] == 6

    buffer.levels = [np.array([0.0, 0.0]), np.array([5.0, 5.0])]
    ctx.cfg.mode.replay_prob = 1.0
    monkeypatch.setattr(buffer, "sample", lambda *_: np.array([1, 0]))
    replay = curricula.accel_iteration(ctx, buffer, 1)
    np.testing.assert_array_equal(buffer.novelty, [0.0, 5.0])
    assert replay["novelty_mean"] == 2.5
    assert ctx.coverage.trained == [False, True]
