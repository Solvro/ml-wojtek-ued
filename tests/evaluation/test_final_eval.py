from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evaluation import final_eval
from evaluation.rollout import Episodes, episode_return, rollout, trajectory


def eval_cfg(compose_cfg: Callable[..., Any], *overrides: str) -> Any:
    return compose_cfg("eval", "checkpoint=x.pkl", "out_dir=out", *overrides)


def episodes(levels: int, ret: float) -> Episodes:
    shape = (levels, 2)
    return Episodes(
        fell=np.zeros(shape),
        travel=np.full(shape, 5.0),
        episode_return=np.full(shape, ret),
        peak_travel=np.full(shape, 5.0),
        reach=np.full(shape, 0.5),
        end_reach=np.full(shape, 0.5),
    )


def test_trajectory_stops_before_the_first_done() -> None:
    # env 0 walks +x, falls on step 2 and auto-resets to its spawn; env 1
    # walks to x = 3, past the 2 m patch rim, and comes back to x = 2.5
    xy = jnp.asarray(
        [
            [[1.0, 0.0], [2.5, 0.0], [0.0, 0.0], [0.5, 0.0]],
            [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [2.5, 0.0]],
        ]
    )
    discount = jnp.asarray([[1.0, 1.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]])
    path = trajectory(xy, jnp.zeros((2, 2)), jnp.zeros((2, 2)), discount, 2.0)
    np.testing.assert_allclose(path.travel, [2.5, 2.5])
    np.testing.assert_allclose(path.peak_travel, [2.5, 3.0])
    np.testing.assert_allclose(path.reach, [1.25, 1.5])
    np.testing.assert_allclose(path.end_reach, [1.25, 1.25])


def test_trajectory_of_a_done_on_the_first_step_is_the_spawn() -> None:
    xy = jnp.asarray([[[0.0, 0.0], [0.0, 0.0]]])
    spawn = jnp.asarray([[0.5, 0.0]])
    path = trajectory(xy, spawn, jnp.zeros((1, 2)), jnp.zeros((1, 2)), 2.0)
    np.testing.assert_allclose(path.travel, [0.0])
    np.testing.assert_allclose(path.peak_travel, [0.0])
    np.testing.assert_allclose(path.reach, [0.25])
    np.testing.assert_allclose(path.end_reach, [0.25])


def test_path_rates_split_falls_on_and_off_the_level() -> None:
    shape = (1, 4)
    passes = [
        Episodes(
            fell=np.asarray([[1.0, 1.0, 0.0, 0.0]]),
            travel=np.ones(shape),
            episode_return=np.ones(shape),
            peak_travel=np.asarray([[0.5, 2.0, 2.0, 0.5]]),
            reach=np.asarray([[0.5, 1.2, 1.1, 0.4]]),
            end_reach=np.asarray([[0.5, 1.2, 0.9, 0.4]]),
        )
    ] * 2
    rates = final_eval.path_rates("s", passes, threshold=1.0)
    assert rates["s/passage_rate"] == pytest.approx(0.5)
    assert rates["s/left_level_rate"] == pytest.approx(0.5)
    assert rates["s/fall_off_level_rate"] == pytest.approx(0.25)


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
    log = {"xy": jnp.full((4, 3, 2), 3.0), "fell": 1.0 - discount}
    data = SimpleNamespace(
        reward=reward, discount=discount, extras={"log": log}
    )
    state = SimpleNamespace(data=SimpleNamespace(qpos=jnp.zeros((4, 7))))
    ctx: Any = SimpleNamespace(
        cfg=cfg,
        config=SimpleNamespace(patch_radius=2.0),
        layout=layout,
        params=None,
        assemble=lambda levels: levels,
        reset=lambda keys, arena, xy: (None, state),
        unroll=lambda *args, **kwargs: (state, data),
    )
    out = rollout(ctx, np.zeros((2, 5)), jax.random.key(0))
    np.testing.assert_allclose(out.episode_return, [[3.0, 3.0], [1.0, 1.0]])
    np.testing.assert_allclose(out.fell, [[0.0, 0.0], [1.0, 1.0]])
    # level 1 fell on the first step: its travel is the spawn's, not the
    # auto-reset episode's
    np.testing.assert_allclose(out.travel, [[np.hypot(3, 3)] * 2, [0.0, 0.0]])
    np.testing.assert_allclose(out.reach, [[1.5, 1.5], [0.0, 0.0]])
