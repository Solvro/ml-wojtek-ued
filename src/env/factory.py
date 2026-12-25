from collections.abc import Callable
from typing import Any

import jax

from config.hfield_config import HFieldConfig
from config.schema import Backend, Robot, RobotConfig
from env.functional import FunctionalEnv
from env.overrides import (
    accel_arena_overrides,
    eval_command_overrides,
    merge_overrides,
    movement_overrides,
    terrain_overrides,
    terrain_task_overrides,
)
from hfield.arena import check_arena
from robots.registry import TERRAIN_ROBOTS
from robots.scale import pd_gains, robot_scale
from robots.terrain import ACTOR_SCAN_NOISE
from wojtek_env import paths


def check_wojtek_arena(robot: Robot, config: HFieldConfig) -> None:
    # Playground robots build their arena from `config` at construction;
    # Wojtek loads it
    if robot == Robot.wojtek:
        check_arena(paths.terrain_paths("accel")["spec"], config, "accel")


def make_env(
    robot: RobotConfig,
    backend: Backend,
    config: HFieldConfig,
    *,
    num_envs: int,
    train: bool,
    eval_travel: tuple[float, int] | None = None,
) -> FunctionalEnv:
    """`config`: the arena at `robot`'s scale (`robots.scale.hfield_config`).
    `eval_travel`: (success threshold in m, `level_steps`) of an eval env; a
    Playground robot draws only straight vx commands that can reach it.
    Every eval env (`train=False`) walks straight ahead."""
    gains, scale = pd_gains(robot), robot_scale(robot)
    if robot.terrain_reward and robot.name not in TERRAIN_ROBOTS:
        raise ValueError(
            f"robot.terrain_reward applies to the Playground robots; "
            f"robot={robot.name} has its own reward in wojtek_env. Drop "
            "the override"
        )
    if robot.actor_scan and robot.name not in TERRAIN_ROBOTS:
        raise ValueError(
            f"robot.actor_scan applies to the Playground robots; "
            f"robot={robot.name} sets its actor obs in wojtek_env "
            "(obs.state). Drop the override"
        )
    if robot.name in TERRAIN_ROBOTS:
        terrain_robot = TERRAIN_ROBOTS[robot.name](
            config,
            backend=backend,
            eval_travel=eval_travel,
            scale=scale,
            gains=gains,
            terrain_reward=robot.terrain_reward,
            actor_scan=robot.actor_scan,
            actor_scan_noise=ACTOR_SCAN_NOISE if train else 0.0,
        )
        return FunctionalEnv(domain_randomize=train, robot=terrain_robot)
    overrides = wojtek_overrides(config, backend, num_envs, train)
    return FunctionalEnv(
        task="joystick", env_overrides=overrides, domain_randomize=train
    )


def wojtek_overrides(
    config: HFieldConfig, backend: Backend, num_envs: int, train: bool
) -> dict[str, Any]:
    return merge_overrides(
        accel_arena_overrides(config.pad_radius, backend),
        movement_overrides(),
        terrain_overrides(),
        terrain_task_overrides(),
        {"sim": {"num_envs": num_envs}},
        # eval scores falls and travel; the stochastic cut only adds noise
        {} if train else {"no_progress": {"enable": False}},
        {} if train else eval_command_overrides(),
    )


def tile_reset(env: FunctionalEnv) -> Callable[..., Any]:
    """Jitted batched reset: (keys, arena hfield_data, tile_xy per env)."""

    def reset(key: jax.Array, hfield: jax.Array, tile_xy: jax.Array) -> Any:
        return env.reset(key, hfield, tile_xy=tile_xy)

    return jax.jit(jax.vmap(reset, in_axes=(0, None, 0)))
