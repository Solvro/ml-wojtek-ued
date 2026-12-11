import math
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest
from brax.training import types

from training import iteration
from training.iteration import LaneTotals, commanded_motion, summarize_lanes

DT = 0.02


def motion(
    command: list[float], steps: int, heading: float = 0.0
) -> tuple[float, np.ndarray]:
    commands = jnp.tile(jnp.array(command), (1, steps, 1))
    turned, displacement = commanded_motion(
        jnp.array([heading]), jnp.zeros((1, 2)), commands, DT
    )
    return float(turned[0]), np.asarray(displacement[0])


def test_straight_command_covers_speed_times_time() -> None:
    _, displacement = motion([0.6, 0.8, 0.0], 100)
    np.testing.assert_allclose(displacement, [1.2, 1.6], rtol=1e-5)


def test_heading_rotates_the_body_frame_command() -> None:
    _, displacement = motion([1.0, 0.0, 0.0], 50, heading=math.pi / 2)
    np.testing.assert_allclose(displacement, [0.0, 1.0], atol=1e-5)


def test_a_full_commanded_circle_ends_where_it_started() -> None:
    steps = 400
    wz = 2 * math.pi / (steps * DT)
    turned, displacement = motion([1.0, 0.0, wz], steps)
    assert turned == pytest.approx(2 * math.pi, rel=1e-5)
    assert np.linalg.norm(displacement) < 1e-3


def test_unrolls_chain_through_heading_and_displacement() -> None:
    command = jnp.tile(jnp.array([0.5, 0.0, 0.3]), (1, 60, 1))
    whole = commanded_motion(jnp.zeros(1), jnp.zeros((1, 2)), command, DT)
    heading, displacement = jnp.zeros(1), jnp.zeros((1, 2))
    for part in (command[:, :20], command[:, 20:]):
        heading, displacement = commanded_motion(
            heading, displacement, part, DT
        )
    np.testing.assert_allclose(heading, whole[0], rtol=1e-5)
    np.testing.assert_allclose(displacement, whole[1], rtol=1e-5)


def transition(reward: np.ndarray, done: np.ndarray) -> types.Transition:
    n, steps = reward.shape
    zeros = jnp.zeros((n, steps))
    log = {"fell": jnp.asarray(done), "command": jnp.zeros((n, steps, 3))}
    return types.Transition(
        observation=zeros,
        action=zeros,
        reward=jnp.asarray(reward),
        discount=jnp.asarray(1.0 - done),
        next_observation=zeros,
        extras={"log": log},  # ty: ignore[invalid-argument-type]
    )


def test_first_return_stops_at_the_first_termination() -> None:
    reward = np.arange(1.0, 9.0).reshape(2, 4)
    totals = LaneTotals(2, DT)
    no_leak, zero = jnp.zeros((2, 4), bool), jnp.zeros(2)
    # env 0 falls on step 1 and restarts; env 1 falls on the last step
    first = transition(reward, np.array([[0, 1, 0, 0], [0, 0, 0, 0]], float))
    second = transition(reward, np.array([[0, 0, 0, 0], [0, 0, 0, 1]], float))
    totals.add(first, no_leak, zero, None)
    totals.add(second, no_leak, zero, None)
    np.testing.assert_allclose(
        totals.first_return, [1 + 2, 2 * (5 + 6 + 7 + 8)]
    )
    np.testing.assert_allclose(totals.episode_return, [20, 52])
    np.testing.assert_array_equal(totals.alive, [0, 0])


def test_fall_rate_counts_envs_that_fell_even_if_they_travelled_far(
    compose_cfg: Callable[..., Any],
) -> None:
    cfg = compose_cfg("train", "mode=dr", "name=t", "num_lanes=2")
    ctx: Any = SimpleNamespace(cfg=cfg)
    totals = LaneTotals(4, DT)
    totals.fell_any = jnp.array([1, 0, 1, 0])
    keys = ("fell", "diverged", "reward", "cmd_vx", "forward_vel")
    totals.logs.append(dict.fromkeys(keys, jnp.array(0.0)))
    travel = jnp.array([2.0, 2.0, 0.0, 0.0]) * cfg.min_travel
    out = summarize_lanes(ctx, totals, travel, unrolls=1)
    np.testing.assert_array_equal(out["lane_fall_rate"], [0.5, 0.5])
    np.testing.assert_array_equal(out["lane_success"], [0.5, 0.0])


def test_tracked_needs_half_the_commanded_distance_not_the_threshold(
    compose_cfg: Callable[..., Any],
) -> None:
    cfg = compose_cfg("train", "mode=dr", "name=t", "num_lanes=2")
    ctx: Any = SimpleNamespace(cfg=cfg)
    totals = LaneTotals(4, DT)
    totals.fell_any = jnp.array([0, 0, 1, 0])
    # asked for 0.4 m, 5 m, 0.2 m (then fell), nothing
    totals.cmd_displacement = jnp.array(
        [[0.4, 0.0], [3.0, 4.0], [0.0, 0.2], [0.0, 0.0]]
    )
    keys = ("fell", "diverged", "reward", "cmd_vx", "forward_vel")
    totals.logs.append(dict.fromkeys(keys, jnp.array(0.0)))
    travel = jnp.array([0.25, 2.4, 1.0, 0.0]) * cfg.min_travel
    out = summarize_lanes(ctx, totals, travel, unrolls=1)
    # a slow command short of the threshold still counts when tracked
    np.testing.assert_array_equal(out["lane_tracked"], [0.5, 0.5])
    np.testing.assert_array_equal(out["lane_success"], [0.5, 0.0])


def test_ppo_metrics_average_each_unroll_and_skip_explore() -> None:
    updates = [
        {"entropy_loss": jnp.array(-1.0), "v_loss": jnp.array(20.0)},
        {"entropy_loss": jnp.array(-3.0), "v_loss": jnp.array(26.0)},
    ]
    assert iteration.ppo_metrics(updates) == {
        "ppo/entropy_loss": -2.0,
        "ppo/v_loss": 23.0,
    }
    assert iteration.ppo_metrics([]) == {}
