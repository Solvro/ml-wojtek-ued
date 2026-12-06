from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evaluation import final_eval
from evaluation.rollout import Episodes, episode_return, rollout


def eval_cfg(compose_cfg: Callable[..., Any], *overrides: str) -> Any:
    return compose_cfg("eval", "checkpoint=x.pkl", "out_dir=out", *overrides)


def episodes(levels: int, ret: float) -> Episodes:
    shape = (levels, 2)
    return Episodes(np.zeros(shape), np.full(shape, 5.0), np.full(shape, ret))


def test_episode_return_stops_after_first_done() -> None:
    reward = jnp.asarray([[1.0, 2.0, 4.0, 8.0], [1.0, 1.0, 1.0, 1.0]])
    # env 0 terminates on step 1 and auto-resets: steps 2-3 are a new episode
    discount = jnp.asarray([[1.0, 0.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]])
    np.testing.assert_allclose(episode_return(reward, discount), [3.0, 4.0])


def test_episode_return_counts_a_done_on_the_first_step() -> None:
    reward = jnp.asarray([[5.0, 7.0]])
    discount = jnp.asarray([[0.0, 1.0]])
    np.testing.assert_allclose(episode_return(reward, discount), [5.0])


def test_summarize_reports_mean_return_over_both_passes(
    compose_cfg: Callable[..., Any],
) -> None:
    cfg = eval_cfg(compose_cfg)
    metrics = final_eval.summarize(
        "set", [episodes(8, 2.0), episodes(8, 4.0)], cfg
    )
    assert metrics["set/mean_return"] == pytest.approx(3.0)
    assert metrics["set/mean_return_ci_low"] == pytest.approx(3.0)


def test_random_sets_cover_every_configured_difficulty(
    compose_cfg: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = eval_cfg(compose_cfg, "num_levels=6", "difficulties=[0.0,0.3,1.0]")
    shrunk: list[float] = []

    def scaled(_: np.random.Generator, n: int, d: float) -> np.ndarray:
        shrunk.append(d)
        return np.full((n, 9), d)

    space: Any = SimpleNamespace(scaled=scaled, render=lambda levels: levels)
    monkeypatch.setattr(
        final_eval,
        "two_passes",
        lambda _ctx, levels, _key: [episodes(len(levels), levels[0, 0])] * 2,
    )
    ctx: Any = SimpleNamespace(cfg=cfg)
    metrics, raw, _ = final_eval.random_sets(ctx, space, jax.random.key(0))
    assert shrunk == [1.0, 0.0, 0.3, 1.0]
    for d in (0.0, 0.3, 1.0):
        assert metrics[f"random/d{d}/mean_return"] == pytest.approx(d)
        assert raw[f"random_d{d}_return"].shape == (2, 6, 2)
    assert "random/d0.25/success_rate" not in metrics


def test_default_grid_keeps_the_paper_difficulties(
    compose_cfg: Callable[..., Any],
) -> None:
    grid = eval_cfg(compose_cfg).difficulties
    assert {0.25, 0.5, 0.75, 1.0} <= set(grid)
    assert grid == sorted(grid) and grid[0] == 0.0


def test_rollout_returns_per_level_episode_returns(
    compose_cfg: Callable[..., Any],
) -> None:
    cfg = eval_cfg(compose_cfg, "episodes=2", "chunk_envs=4", "level_steps=3")
    layout = SimpleNamespace(
        n_tiles=16, tile_xy=lambda n, e: jnp.zeros((n * e, 2))
    )
    reward = jnp.asarray([[1.0, 1.0, 1.0]] * 4)
    discount = jnp.asarray([[1.0, 1.0, 1.0]] * 2 + [[0.0, 1.0, 1.0]] * 2)
    log = {"xy": jnp.ones((4, 3, 2)), "fell": 1.0 - discount}
    data = SimpleNamespace(
        reward=reward, discount=discount, extras={"log": log}
    )
    state = SimpleNamespace(data=SimpleNamespace(qpos=jnp.zeros((4, 7))))
    ctx: Any = SimpleNamespace(
        cfg=cfg,
        layout=layout,
        params=None,
        assemble=lambda levels: levels,
        reset=lambda keys, arena, xy: (None, state),
        unroll=lambda *args, **kwargs: (state, data),
    )
    out = rollout(ctx, np.zeros((2, 5)), jax.random.key(0))
    np.testing.assert_allclose(out.episode_return, [[3.0, 3.0], [1.0, 1.0]])
    np.testing.assert_allclose(out.fell, [[0.0, 0.0], [1.0, 1.0]])
