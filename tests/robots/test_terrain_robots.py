"""The Playground quadrupeds on the shared tiled arena, jax backend on CPU.

Every robot of `robots.registry` gets the same checks: the scene compiles
with the arena, the env spawns on and reads its own tile, a pit lowers only
its robot, the fall rule follows the terrain under the trunk, and the
measured standing height is what the robot's constants say.
"""

import dataclasses
from collections.abc import Iterator
from typing import Any

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest
from mujoco import mjx
from mujoco_playground._src import mjx_env

from config.hfield_config import HFieldConfig
from config.schema import Backend, Robot
from env.factory import make_env
from env.functional import FunctionalEnv
from evaluation.physics_variants import full_collision
from hfield.tiles import TileLayout
from robots import a2, b2
from robots.barkour import BarkourTerrain
from robots.go1 import Go1Terrain
from robots.registry import TERRAIN_ROBOTS
from robots.scale import default_robot, hfield_config, level_steps, min_travel
from robots.spot import SpotTerrain
from robots.terrain import (
    ACTOR_SCAN_NOISE,
    FALL_HEIGHT_RATIO,
    SCAN_N,
    WOJTEK_HEIGHT,
    PDGains,
    playground_backend,
)
from wojtek_env.envs import height_scan

ARENA = HFieldConfig(
    patch_radius=1.5,
    amplitude=0.3,
    pad_radius=0.55,
    pad_taper=0.2,
    tiles=2,
    reach=2.0,
)
STEPS = 60
SETTLE_STEPS = 300
PIT_M = 0.03  # Wojtek units

ROBOTS = list(TERRAIN_ROBOTS)


class Setup:
    def __init__(self, robot: str):
        self.robot = default_robot(Robot(robot))
        self.config = hfield_config(self.robot, ARENA)
        self.layout = TileLayout(self.config)
        self.base: Any = TERRAIN_ROBOTS[robot](self.config, "jax")
        self.env = FunctionalEnv(robot=self.base, domain_randomize=True)

    def flat(self) -> jax.Array:
        n = self.layout.nodes
        return jnp.full(n * n, 0.5, jnp.float32)

    def level_arena(self, levels: dict[int, float]) -> jax.Array:
        g = self.config.grid_size
        grid = np.full((self.layout.n_tiles, g * g), 0.5, np.float32)
        for tile, value in levels.items():
            grid[tile] = value
        return self.layout.assemble(jnp.asarray(grid))

    def rollout(
        self, arena: jax.Array
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Zero action, env i on tile i: (z, xy - tile, done) per step."""
        env, layout = self.env, self.layout
        action = jnp.zeros(env.action_size)

        def one(arena: jax.Array, key: jax.Array, tile: jax.Array) -> Any:
            _, state = env.reset(key, arena, tile_xy=tile)

            def step(state: Any, _x: None) -> tuple[Any, Any]:
                out = (state.data.qpos[2], state.data.qpos[:2] - tile)
                _, state, _, done, _ = env.step(key, state, action, arena)
                return state, (*out, done)

            return jax.lax.scan(step, state, None, STEPS)[1]

        keys = jnp.stack([jax.random.key(0)] * layout.n_tiles)
        tiles = layout.tile_xy(layout.n_tiles, 1)
        z, xy, done = jax.jit(jax.vmap(one, in_axes=(None, 0, 0)))(
            arena, keys, tiles
        )
        return np.asarray(z), np.asarray(xy), np.asarray(done)


@pytest.fixture(scope="module", params=ROBOTS)
def setup(request: pytest.FixtureRequest) -> Iterator[Setup]:
    yield Setup(request.param)
    # one robot's compiled code is a quarter of the process's mapping limit
    jax.clear_caches()


def test_scene_compiles_with_one_hfield_floor_first(setup: Setup) -> None:
    m = setup.base.mj_model
    nodes = setup.layout.nodes
    assert (m.nhfield, m.hfield_nrow[0], m.hfield_ncol[0]) == (1, nodes, nodes)
    assert m.geom_type[0] == mujoco.mjtGeom.mjGEOM_HFIELD
    assert m.geom(0).name == "floor"
    assert m.hfield_size[0, 0] == pytest.approx(setup.layout.half, rel=1e-4)


def test_scene_scales_with_the_robot(setup: Setup) -> None:
    scale = type(setup.base).SCALE
    assert setup.config.patch_radius == pytest.approx(
        ARENA.patch_radius * scale
    )
    assert setup.config.amplitude == pytest.approx(ARENA.amplitude * scale)


def test_reset_spawns_on_the_requested_tile(setup: Setup) -> None:
    arena = setup.flat()
    centres = setup.layout.tile_xy(setup.layout.n_tiles, 1)
    for tile in (0, 3):
        _, state = setup.env.reset(
            jax.random.key(1), arena, tile_xy=centres[tile]
        )
        # Playground's Go1 reset jitters the spawn by up to 0.5 m
        offset = np.abs(np.asarray(state.data.qpos[:2] - centres[tile])).max()
        assert offset <= 0.5
    assert (
        float(state.data.qpos[2])
        > FALL_HEIGHT_RATIO * type(setup.base).STANDING_HEIGHT
    )


def test_reset_on_an_arena_requires_the_tile(setup: Setup) -> None:
    with pytest.raises(ValueError, match="tile_xy"):
        setup.env.reset(jax.random.key(0), setup.flat())


def test_terrain_height_reads_the_tiles_level(setup: Setup) -> None:
    amp = setup.config.amplitude
    arena = setup.level_arena({1: 0.75, 2: 0.0})
    centres = setup.layout.tile_xy(setup.layout.n_tiles, 1)
    with setup.env._swapped_model(arena, None, centres[0]):
        height = np.asarray(setup.base.terrain_height(centres))
    # the spawn pad of a level is flat only for generated levels: here the
    # level is a constant, so its centre reads that constant
    np.testing.assert_allclose(height, [0.0, 0.5 * amp, -amp, 0.0], atol=1e-4)


def test_pit_tile_lowers_only_its_own_robot(setup: Setup) -> None:
    scale = type(setup.base).SCALE
    pit_m = PIT_M * scale
    pit = 0.5 - pit_m / (2 * setup.config.amplitude)
    z_flat, _, _ = setup.rollout(setup.flat())
    z, xy, done = setup.rollout(setup.level_arena({1: pit}))
    late = slice(-STEPS // 4, None)
    drop = (z_flat[1, late] - z[1, late]).mean()
    # the zero-action stand keeps rocking: the pit robot sits roughly pit_m
    # lower, every other tile's robot is where it was without the pit
    assert pit_m / 2 < drop < 1.5 * pit_m
    np.testing.assert_allclose(
        z[[0, 2, 3]], z_flat[[0, 2, 3]], atol=3e-3 * scale
    )
    assert not done.any()
    assert np.abs(xy).max() < setup.config.pad_radius


def test_standing_height_matches_six_second_stance(setup: Setup) -> None:
    cls = type(setup.base)
    centre = setup.layout.tile_xy(1, 1)[0]
    arena, action = setup.flat(), jnp.zeros(setup.env.action_size)
    key = jax.random.key(0)

    @jax.jit
    def settle(key: jax.Array) -> jax.Array:
        state = setup.base.reset(key)

        def step(state: Any, _x: None) -> tuple[Any, jax.Array]:
            state = setup.base.step(state, action)
            return state, state.data.qpos[2]

        return jax.lax.scan(step, state, None, SETTLE_STEPS)[1]

    with setup.env._swapped_model(arena, None, centre):
        if setup.robot.name == Robot.a2:
            # The feet slip slowly. Use the eight calibration seeds.
            standing = np.mean(
                [
                    float(settle(jax.random.key(seed))[-75:].mean())
                    for seed in range(8)
                ]
            )
        else:
            standing = float(settle(key)[-SETTLE_STEPS // 4 :].mean())
    if setup.robot.name in (Robot.anymal_c, Robot.a1, Robot.b2, Robot.a2):
        assert standing == pytest.approx(cls.STANDING_HEIGHT, abs=0.003)
    assert standing == pytest.approx(cls.STANDING_HEIGHT, rel=0.03)
    if setup.robot.name in (Robot.go1, Robot.go2, Robot.barkour, Robot.spot):
        assert standing / WOJTEK_HEIGHT == pytest.approx(cls.SCALE, abs=0.1)


# Playground's command box of each env: (vx max, |vy| max, |wz| max)
NATIVE_COMMANDS = {
    "Go1Terrain": (1.5, 0.8, 1.2),  # go1/joystick.py command_config.a
    "A2Terrain": (1.5, 0.8, 1.2),
    "B2Terrain": (1.5, 0.8, 1.2),
    "A1Terrain": (1.5, 0.8, 1.2),
    "AnymalCTerrain": (1.5, 0.8, 1.2),
    "Lite3Terrain": (1.5, 0.8, 1.2),
    "Go2Terrain": (1.5, 0.8, 1.2),  # Go1's joystick config
    "BarkourTerrain": (1.5, 0.8, 0.7),  # barkour/joystick.py lin_vel_*
    "SpotTerrain": (1.0, 0.8, 1.0),  # spot/joystick.py command_config
}


def commands(base: Any) -> np.ndarray:
    keys = jax.random.split(jax.random.key(0), 2000)
    return np.asarray(jax.vmap(base.sample_command)(keys))


def test_commands_are_the_forward_slice_of_playgrounds(setup: Setup) -> None:
    top_vx, top_vy, top_wz = NATIVE_COMMANDS[type(setup.base).__name__]
    vx, vy, wz = commands(setup.base).T
    assert vx.min() >= 0.0
    assert vx.min() < 0.02 * top_vx
    assert vx.max() <= top_vx + 1e-6
    assert vx.max() > 0.98 * top_vx
    assert np.abs(vy).max() <= top_vy + 1e-6
    assert np.abs(vy).max() > 0.98 * top_vy
    assert np.abs(wz).max() <= top_wz + 1e-6
    assert np.abs(wz).max() > 0.98 * top_wz
    # no standing commands
    assert (np.abs(vx) + np.abs(vy) + np.abs(wz) > 1e-3).all()


def test_eval_commands_reach_the_success_threshold(setup: Setup) -> None:
    cls = type(setup.base)
    meters = min_travel(setup.robot, 1.0)
    steps = level_steps(setup.robot, 300)
    base = cls(setup.config, "jax", eval_travel=(meters, steps))
    drawn = commands(base)
    vx = drawn[:, 0]
    # straight ahead: a turn or strafe would bend the scored travel
    assert (drawn[:, 1:] == 0.0).all()
    floor = 1.2 * meters / (steps * base.dt)
    assert vx.min() >= floor - 1e-6
    assert vx.min() < floor + 0.02
    assert vx.max() > 0.98 * NATIVE_COMMANDS[cls.__name__][0]


def test_threshold_is_the_same_share_of_top_speed_travel(setup: Setup) -> None:
    # Wojtek: 1 m of 0.6 m/s x 6 s; Spot's levels are longer for it
    top_vx = setup.base.native_command_range()[1][0]
    steps = level_steps(setup.robot, 300)
    share = min_travel(setup.robot, 1.0) / (top_vx * steps * setup.base.dt)
    assert share == pytest.approx(1.0 / 3.6, abs=0.025)
    if isinstance(setup.base, SpotTerrain):
        assert top_vx == SpotTerrain.TOP_VX


def test_eval_commands_refuse_an_unreachable_threshold(setup: Setup) -> None:
    cls = type(setup.base)
    with pytest.raises(ValueError, match="eval vx floor"):
        cls(setup.config, "jax", eval_travel=(100.0, 300))


def test_reset_obs_carries_the_reset_command(setup: Setup) -> None:
    if not isinstance(setup.base, Go1Terrain):
        pytest.skip("Go1's obs layout: the command is the actor obs' tail")
    tile = setup.layout.tile_xy(1, 1)[0]
    _, state = setup.env.reset(jax.random.key(3), setup.flat(), tile_xy=tile)
    command = np.asarray(state.info["command"])
    np.testing.assert_array_equal(np.asarray(state.obs["state"])[-3:], command)
    assert command[0] >= 0.0


def posed(setup: Setup, qpos: jax.Array) -> mjx.Data:
    base = setup.base
    data = mjx.make_data(base.mj_model, impl="jax")
    return mjx.forward(base.mjx_model, data.replace(qpos=qpos))


def test_forward_velocity_is_along_the_command_frame(setup: Setup) -> None:
    base = setup.base
    # Barkour's imu frame, where its commands and reward live, faces the
    # torso's -x
    sign = -1.0 if isinstance(base, BarkourTerrain) else 1.0
    home = jnp.asarray(base.mj_model.key("home").qpos)
    data = mjx.make_data(base.mj_model, impl="jax")
    qvel = data.qvel.at[0].set(sign * 1.0)
    data = mjx.forward(base.mjx_model, data.replace(qpos=home, qvel=qvel))
    assert float(setup.env.forward_velocity(data)) == pytest.approx(1.0)


def test_fall_rule_fires_when_toppled_not_at_home(setup: Setup) -> None:
    base, cls = setup.base, type(setup.base)
    centre = setup.layout.tile_xy(1, 1)[0]
    home = jnp.asarray(base.mj_model.key("home").qpos).at[:2].set(centre)
    home = home.at[2].set(cls.STANDING_HEIGHT)
    flip = jnp.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0])
    with setup.env._swapped_model(setup.flat(), None, centre):
        assert not bool(base._get_termination(posed(setup, home)))
        toppled = home.at[3:7].set(flip)
        assert bool(base._get_termination(posed(setup, toppled)))
        sunk = home.at[2].set(0.5 * cls.STANDING_HEIGHT)
        assert bool(base._get_termination(posed(setup, sunk)))


def test_fall_rule_measures_height_above_the_terrain_under_the_trunk(
    setup: Setup,
) -> None:
    base, cls = setup.base, type(setup.base)
    amp = setup.config.amplitude
    centre = setup.layout.tile_xy(2, 1)[1]
    home = jnp.asarray(base.mj_model.key("home").qpos).at[:2].set(centre)
    arena = setup.level_arena({1: 0.0})
    with setup.env._swapped_model(arena, None, centre):
        on_floor = home.at[2].set(-amp + cls.STANDING_HEIGHT)
        assert not bool(base._get_termination(posed(setup, on_floor)))
        # the same world height is a fall over flat ground when the pit is
        # deeper than the trunk's fall margin
        assert amp > (1 - FALL_HEIGHT_RATIO) * cls.STANDING_HEIGHT
    with setup.env._swapped_model(setup.flat(), None, centre):
        assert bool(base._get_termination(posed(setup, on_floor)))


def test_terrain_reward_measures_feet_clearance_above_the_terrain() -> None:
    setup = Setup("go1")
    base, env = setup.base, setup.env
    base.terrain_reward = True
    centres = setup.layout.tile_xy(setup.layout.n_tiles, 1)
    rise = 0.5 * setup.config.amplitude
    arena = setup.level_arena({1: 0.75})
    _, state = env.reset(jax.random.key(0), arena, tile_xy=centres[0])
    home = jnp.asarray(base.mj_model.key("home").qpos)
    stand = home.at[2].set(type(base).STANDING_HEIGHT)
    blank = mjx.make_data(base.mj_model, impl="jax")
    no_feet = jnp.zeros(4, bool)

    def clearance(tile: int, terrain_reward: bool) -> float:
        base.terrain_reward = terrain_reward
        qpos = stand.at[:2].set(centres[tile]).at[2].add(rise * tile)
        # trunk and feet sweep forward at 1 m/s: a swing's foot speed
        data = blank.replace(qpos=qpos, qvel=blank.qvel.at[0].set(1.0))
        with env._swapped_model(arena, None, centres[tile]):
            data = mjx.forward(base.mjx_model, data)
            rewards = base._get_reward(
                data,
                jnp.zeros(12),
                dict(state.info),
                state.metrics,
                jnp.zeros(()),
                no_feet,
                no_feet,
            )
        return float(rewards["feet_clearance"])

    flat = clearance(0, True)
    assert flat > 0
    assert clearance(1, True) == pytest.approx(flat, rel=1e-4)
    assert clearance(0, False) == pytest.approx(flat, rel=1e-4)
    assert clearance(1, False) > flat + rise


def test_terrain_reward_keeps_the_zero_clip() -> None:
    setup = Setup("go1")
    base, env = setup.base, setup.env
    base.terrain_reward = True
    arena, tile = setup.flat(), setup.layout.tile_xy(1, 1)[0]
    key = jax.random.key(0)
    _, state = env.reset(key, arena, tile_xy=tile)
    # a full-scale jerk: action_rate and torque costs outweigh tracking
    action = jnp.full(env.action_size, 5.0)

    def reward(terrain_reward: bool) -> float:
        base.terrain_reward = terrain_reward
        step = jax.jit(lambda s: env.step(key, s, action, arena)[2])
        return float(step(state))

    assert reward(True) == 0.0
    assert reward(False) == 0.0


def actor_scan_env(robot: str, train: bool) -> tuple[Setup, FunctionalEnv]:
    setup = Setup(robot)
    cfg = dataclasses.replace(setup.robot, actor_scan=True)
    env = make_env(cfg, Backend.jax, setup.config, num_envs=1, train=train)
    return setup, env


# barkour: its obs stacks 15 frames of the previous actor obs
@pytest.mark.parametrize("robot", ["go1", "barkour"])
def test_actor_scan_appends_a_grid_around_the_feet(robot: str) -> None:
    setup, env = actor_scan_env(robot, train=False)
    blind = setup.env.observation_size
    assert env.observation_size.actor == blind.actor + SCAN_N * SCAN_N
    assert env.observation_size.critic == blind.critic
    arena, tile = setup.flat(), setup.layout.tile_xy(1, 1)[0]
    key = jax.random.key(0)
    _, state = env.reset(key, arena, tile_xy=tile)
    action = jnp.zeros(env.action_size)
    obs = jax.jit(lambda s: env.step(key, s, action, arena)[0])(state)
    assert obs.actor.shape == (env.observation_size.actor,)
    base, data = env.base, state.data
    low, high = (
        np.asarray(base._actor_grid).min(0),
        np.asarray(base._actor_grid).max(0),
    )
    np.testing.assert_allclose(low, np.array([-0.12, -0.1]) * base.scale)
    np.testing.assert_allclose(high, np.array([0.2, 0.1]) * base.scale)
    yaw = float(height_scan.yaw_from_quat(data.qpos[3:7]))
    c, s = np.cos(yaw), np.sin(yaw)
    offset = np.asarray(
        data.site_xpos[base._feet_site_id][:, :2] - data.qpos[:2]
    )
    feet = offset @ np.array([[c, -s], [s, c]])
    assert np.all((feet > low) & (feet < high))


def test_actor_scan_noise_only_in_train_envs() -> None:
    setup, train_env = actor_scan_env("go1", train=True)
    _, eval_env = actor_scan_env("go1", train=False)
    arena, tile = setup.flat(), setup.layout.tile_xy(1, 1)[0]
    key = jax.random.key(0)
    train_obs, _ = train_env.reset(key, arena, tile_xy=tile)
    eval_obs, _ = eval_env.reset(key, arena, tile_xy=tile)
    n = SCAN_N * SCAN_N
    assert eval_env.observation_size.actor == 73
    np.testing.assert_array_equal(train_obs.critic, eval_obs.critic)
    noise = np.asarray(train_obs.actor[-n:] - eval_obs.actor[-n:])
    assert 0.5 * ACTOR_SCAN_NOISE < noise.std() < 2 * ACTOR_SCAN_NOISE
    # flat ground: every clean entry is the same height below the feet
    assert np.ptp(np.asarray(eval_obs.actor[-n:])) < 1e-5


def test_playground_robots_run_on_jax() -> None:
    assert playground_backend("auto") == "jax"
    assert playground_backend("jax") == "jax"
    with pytest.raises(ValueError, match="backend=jax"):
        playground_backend("warp")


def test_domain_randomization_only_where_playground_has_one(
    setup: Setup,
) -> None:
    model, _ = setup.env.sample_dr(jax.random.key(0), 3)
    if isinstance(setup.base, Go1Terrain):
        assert model is not None
        friction = np.asarray(model.geom_friction)[:, 0, 0]
        assert ((friction >= 0.4) & (friction <= 1.0)).all()
    else:
        assert model is None


def colliding(model: Any) -> int:
    return int((model.geom_contype | model.geom_conaffinity).astype(bool).sum())


def test_full_collision_variant_only_where_a_model_exists(setup: Setup) -> None:
    base = setup.base
    if base.FULL_COLLISION is None:
        with pytest.raises(ValueError, match="no full-collision model"):
            full_collision(base.mj_model, base)
        return
    full = full_collision(base.mj_model, base)
    assert colliding(full) > colliding(base.mj_model)


def test_a_diverged_step_does_not_end_the_next_episode(setup: Setup) -> None:
    env, arena = setup.env, setup.flat()
    key = jax.random.key(0)
    tile = setup.layout.tile_xy(1, 1)[0]
    _, state = env.reset(key, arena, tile_xy=tile)
    nan_action = jnp.full(env.action_size, jnp.nan)
    _, state, _, _, info = env.step(key, state, nan_action, arena)
    assert float(info["diverged"]) == 1.0
    zero = jnp.zeros(env.action_size)
    for _ in range(3):
        _, state, reward, _, info = env.step(key, state, zero, arena)
        assert float(info["diverged"]) == 0.0
        assert np.isfinite(float(reward))


@pytest.mark.slow
def test_lite3_random_actions_on_low_friction_floor() -> None:
    """Cover the 1/5 guard failure with implicit Euler damping enabled."""
    setup = Setup("lite3")
    env = setup.env
    arena = setup.flat()
    floor = env.base.mj_model.geom("floor").id
    model = env.base.mjx_model
    model = model.replace(
        geom_friction=model.geom_friction.at[floor, 0].set(0.4)
    )
    tile = setup.layout.tile_xy(1, 1)[0]

    def rollout(key: jax.Array) -> jax.Array:
        _, state = env.reset(key, arena, model, tile)

        def step(state: Any, rng: jax.Array) -> tuple[Any, jax.Array]:
            action = jnp.tanh(jax.random.normal(rng, (env.action_size,)))
            _, state, _, _, info = env.step(rng, state, action, arena, model)
            return state, info["diverged"]

        return jax.lax.scan(step, state, jax.random.split(key, 60))[1]

    keys = jax.random.split(jax.random.key(1), 4)
    diverged = jax.jit(jax.vmap(rollout))(keys)
    assert not np.asarray(diverged).any()


def test_lite3_position_servos_and_feet() -> None:
    base = TERRAIN_ROBOTS["lite3"](ARENA)
    m = base.mj_model
    joints = [
        f"{leg}_{joint}_joint"
        for leg in ("FL", "FR", "HL", "HR")
        for joint in ("HipX", "HipY", "Knee")
    ]
    assert [m.joint(i + 1).name for i in range(12)] == joints
    assert [m.actuator(i).name for i in range(12)] == [
        f"{j}_ctrl" for j in joints
    ]
    np.testing.assert_array_equal(m.actuator_trnid[:, 0], np.arange(1, 13))
    np.testing.assert_allclose(m.key("home").ctrl, [0, -0.65, 1.3] * 4)
    scales = base._config.action_scale
    assert scales == 0.5
    np.testing.assert_array_equal(m.actuator_ctrlrange, m.jnt_range[1:])
    home = m.key("home").ctrl
    assert (home - scales > m.jnt_range[1:, 0]).all()
    assert (home + scales < m.jnt_range[1:, 1]).all()
    assert m.actuator_forcelimited.all()
    limits = np.array([24, 24, 36] * 4)
    np.testing.assert_array_equal(m.actuator_forcerange[:, 0], -limits)
    np.testing.assert_array_equal(m.actuator_forcerange[:, 1], limits)
    for foot, body in zip(
        ("FL", "FR", "RL", "RR"),
        ("FL_FOOT", "FR_FOOT", "HL_FOOT", "HR_FOOT"),
        strict=True,
    ):
        assert (
            m.site(foot).bodyid[0] == m.geom(foot).bodyid[0] == m.body(body).id
        )
    assert {
        m.geom(i).name
        for i in range(m.ngeom)
        if m.geom_contype[i] or m.geom_conaffinity[i]
    } == {"floor", "FL", "FR", "RL", "RR"}


def test_lite3_rl_gains_tip_back_under_zero_action() -> None:
    arena = hfield_config(default_robot(Robot.lite3), ARENA)
    base = TERRAIN_ROBOTS["lite3"](arena, gains=PDGains(kp=30, kd=1))
    m = base.mj_model
    m.hfield_data[:] = 0.5
    data = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, data, m.key("home").id)
    for _ in range(round(2.0 / m.opt.timestep)):
        mujoco.mj_step(m, data)
        if data.qpos[2] < FALL_HEIGHT_RATIO * base.STANDING_HEIGHT:
            break
    assert data.qpos[2] < FALL_HEIGHT_RATIO * base.STANDING_HEIGHT
    assert data.qpos[0] < -0.1
    # The trunk's forward axis points up as it pitches onto the rear feet.
    assert data.body("trunk").xmat.reshape(3, 3)[2, 0] > 0.3


@pytest.mark.parametrize(
    ("robot", "limits", "xy_tolerance"),
    [
        ("lite3", [24, 24, 36] * 4, 0.002),
        ("anymal_c", [80] * 12, 0.005),
        ("b2", [200, 200, 320] * 4, 0.004),
        ("a2", [120, 120, 180] * 4, 0.01),
        ("a1", [33.5] * 12, 0.003),
    ],
)
def test_full_level_without_auto_reset(
    robot: str, limits: list[int], xy_tolerance: float
) -> None:
    setup = Setup(robot)
    base = setup.base
    steps = level_steps(setup.robot, 300)

    # Base env reports falls without respawning. A wrapper reset could hide one.
    def run(key: jax.Array, amplitude: jax.Array) -> Any:
        state = base.reset(key)

        def step(state: Any, key: jax.Array) -> Any:
            action = amplitude * jax.random.uniform(
                key, (12,), minval=-1, maxval=1
            )
            state = base.step(state, action)
            return state, (
                state.data.qpos,
                state.done,
                state.data.actuator_force,
                state.info["last_contact"],
                state.obs["privileged_state"][-25:],
            )

        return jax.lax.scan(step, state, jax.random.split(key, steps))[1]

    with setup.env._swapped_model(
        setup.flat(), None, setup.layout.tile_xy(1, 1)[0]
    ):
        rollout = jax.jit(run)
        qpos, done, _, contact, scan = map(
            np.asarray, rollout(jax.random.key(0), jnp.array(0.0))
        )
        assert not done.any()
        assert contact[-1].all()
        assert np.isfinite(scan).all() and scan.shape == (steps, 25)
        np.testing.assert_allclose(scan[-1], scan[-1, 0], atol=1e-5)
        assert np.ptp(qpos[-50:, :2], axis=0).max() < xy_tolerance
        height_tolerance = 0.01 if robot == "a2" else 0.003
        assert (
            abs(qpos[-50:, 2].mean() - base.STANDING_HEIGHT) < height_tolerance
        )
        assert (qpos[-50:, 7:] > base._lowers + 0.05).all()
        assert (qpos[-50:, 7:] < base._uppers - 0.05).all()
        qpos, _, force, _, scan = map(
            np.asarray, rollout(jax.random.key(0), jnp.array(1.0))
        )
        assert np.isfinite(qpos).all() and np.isfinite(scan).all()
        peaks = np.max(np.abs(force), axis=0)
        assert np.all(peaks <= limits)
        # A2 clipping is checked at a known state in the model test.
        if robot != "a2":
            assert np.any(peaks == limits)


@pytest.mark.parametrize("robot", ["lite3", "anymal_c", "a1", "b2", "a2"])
def test_scan_reads_terrain_only_in_the_critic(robot: str) -> None:
    setup = Setup(robot)
    key = jax.random.key(42)
    centre = setup.layout.tile_xy(1, 1)[0]
    with setup.env._swapped_model(setup.flat(), None, centre):
        state = setup.base.reset(key)
    with setup.env._swapped_model(setup.flat() + 0.1, None, centre):
        raised = setup.base.reset(key)
    np.testing.assert_array_equal(state.obs["state"], raised.obs["state"])
    np.testing.assert_allclose(
        raised.obs["privileged_state"][-25:]
        - state.obs["privileged_state"][-25:],
        0.2 * setup.config.amplitude,
        atol=1e-5,
    )


def test_lite3_cpu_variant_restores_only_link_collision_meshes() -> None:
    base = TERRAIN_ROBOTS["lite3"](ARENA)
    train = base.mj_model
    full = full_collision(train, base)
    for model in (base.mjx_model, train, full):
        assert model.opt.integrator == mujoco.mjtIntegrator.mjINT_EULER
        assert model.opt.timestep == pytest.approx(0.001)
        assert model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_EULERDAMP
        assert (model.opt.iterations, model.opt.ls_iterations) == (3, 7)
    links = {"TORSO"} | {
        f"{leg}_{link}"
        for leg in ("FL", "FR", "HL", "HR")
        for link in ("HIP", "THIGH", "SHANK")
    }
    names = {full.geom(i).name for i in range(full.ngeom)}
    names -= {train.geom(i).name for i in range(train.ngeom)}
    assert names == {f"{link}_collision" for link in links}
    for name in names:
        geom = full.geom(name)
        assert geom.type[0] == mujoco.mjtGeom.mjGEOM_MESH
        assert (geom.contype[0], geom.conaffinity[0]) == (0, 1)
    np.testing.assert_array_equal(
        full.actuator_forcerange, train.actuator_forcerange
    )
    np.testing.assert_array_equal(full.actuator_biasprm, train.actuator_biasprm)
    np.testing.assert_array_equal(full.body_mass, train.body_mass)


def test_anymal_c_position_servos_and_collision_models() -> None:
    base = TERRAIN_ROBOTS["anymal_c"](ARENA)
    train = base.mj_model
    full = full_collision(train, base)
    feet = ("FL", "FR", "RL", "RR")
    legs = ("LF", "RF", "LH", "RH")
    joints = [f"{leg}_{j}" for leg in legs for j in ("HAA", "HFE", "KFE")]
    home = [0, np.pi / 6, -np.pi / 4] * 2 + [0, -np.pi / 6, np.pi / 4] * 2
    assert base._config.action_scale == 0.5
    for m in (train, full):
        assert [m.joint(i + 1).name for i in range(12)] == joints
        assert [m.actuator(i).name for i in range(12)] == joints
        np.testing.assert_array_equal(m.actuator_trnid[:, 0], np.arange(1, 13))
        for i in range(4):
            haa = [-0.72, 0.49] if i % 2 == 0 else [-0.49, 0.72]
            np.testing.assert_allclose(
                m.jnt_range[1 + 3 * i : 4 + 3 * i],
                [haa, [-9.42478, 9.42478], [-9.42478, 9.42478]],
            )
        np.testing.assert_allclose(m.key("home").ctrl, home, atol=1e-7)
        np.testing.assert_array_equal(m.actuator_ctrlrange, m.jnt_range[1:])
        assert m.actuator_forcelimited.all() and m.actuator_ctrllimited.all()
        np.testing.assert_array_equal(m.actuator_forcerange, [[-80, 80]] * 12)
        data = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, data, m.key("home").id)
        data.ctrl[:] = data.qpos[7:] + 0.1
        data.qvel[6:] = [9, 0, -20] * 4
        mujoco.mj_forward(m, data)
        # Both feedback terms share the motor limit, including while braking.
        np.testing.assert_allclose(data.actuator_force, [-80, 20, 80] * 4)
        np.testing.assert_allclose(data.qfrc_passive[6:], 0)
        for foot, leg in zip(feet, legs, strict=True):
            sphere, site = m.geom(foot), m.site(foot)
            assert (
                sphere.bodyid[0] == site.bodyid[0] == m.body(f"{leg}_SHANK").id
            )
            np.testing.assert_array_equal(site.pos, sphere.pos)
            assert sphere.type[0] == mujoco.mjtGeom.mjGEOM_SPHERE
            assert sphere.size[0] == pytest.approx(0.03)
            assert sphere.priority[0] < m.geom("floor").priority[0]
    assert {
        train.geom(i).name
        for i in range(train.ngeom)
        if train.geom_contype[i] or train.geom_conaffinity[i]
    } == {"floor", *feet}
    assert colliding(full) == colliding(train) + 40
    np.testing.assert_array_equal(full.body_mass, train.body_mass)
    np.testing.assert_array_equal(full.body_inertia, train.body_inertia)
    for m in (train, full, base.mjx_model):
        assert m.opt.integrator == mujoco.mjtIntegrator.mjINT_EULER
        assert (m.opt.iterations, m.opt.ls_iterations) == (4, 8)
        assert m.opt.solver == mujoco.mjtSolver.mjSOL_NEWTON
        assert m.opt.impratio == 100
        assert m.opt.timestep == pytest.approx(0.002)
        np.testing.assert_allclose(m.actuator_gainprm[:, 0], 200)
        np.testing.assert_allclose(m.actuator_biasprm[:, 1], -200)
        np.testing.assert_allclose(m.actuator_biasprm[:, 2], [-15, -15, -4] * 4)
        np.testing.assert_allclose(m.dof_damping[6:], 0)
        np.testing.assert_allclose(m.dof_armature[6:], 0)
        np.testing.assert_allclose(m.dof_frictionloss[6:], 0)


@pytest.mark.parametrize("robot", ["anymal_c", "a1", "b2", "a2"])
def test_randomization_hits_the_floor_trunk_and_leg_joints(robot: str) -> None:
    setup = Setup(robot)
    nominal = setup.base.mjx_model
    model, _ = setup.env.sample_dr(jax.random.key(42), 4)
    assert model is not None
    assert setup.base.mj_model.geom("floor").id == 0
    assert setup.base.mj_model.body("trunk").id == 1
    assert np.ptp(np.asarray(model.geom_friction)[:, 0, 0]) > 0
    assert np.ptp(np.asarray(model.body_mass)[:, 1:], axis=0).min() > 0
    delta = np.asarray(model.body_ipos) - np.asarray(nominal.body_ipos)
    assert (np.abs(delta[:, 1]) <= 0.05).all() and np.any(delta[:, 1])
    assert not delta[:, :1].any() and not delta[:, 2:].any()
    ref = np.asarray(model.qpos0) - np.asarray(nominal.qpos0)
    assert not ref[:, :7].any() and np.any(ref[:, 7:])
    assert (np.abs(ref[:, 7:]) <= 0.05).all()
    for field, low, high in (
        ("dof_armature", 1.0, 1.05),
        ("dof_frictionloss", 0.9, 1.1),
    ):
        values = np.asarray(getattr(model, field))
        if robot in ("a1", "a2") or (robot == "b2" and field == "dof_armature"):
            np.testing.assert_array_equal(
                values[:, :6],
                np.broadcast_to(
                    np.asarray(getattr(nominal, field))[:6], values[:, :6].shape
                ),
            )
            ratio = values[:, 6:] / np.asarray(getattr(nominal, field))[6:]
            assert (ratio >= low).all() and (ratio <= high).all()
            assert np.ptp(ratio, axis=0).min() > 0
        else:
            assert not values.any()


@pytest.mark.parametrize("held_trunk", [False, True])
@pytest.mark.parametrize("robot", ["anymal_c", "a1", "b2", "a2"])
def test_unloaded_legs_settle(robot: str, held_trunk: bool) -> None:
    model = TERRAIN_ROBOTS[robot](ARENA).mj_model
    # Exercise the lightest link and trunk masses allowed by Go1 randomization.
    model.body_mass[1:] *= 0.9
    model.body_mass[1] -= 1.0
    if not held_trunk:
        model.opt.gravity[:] = 0
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    data.qpos[2] = 2.0
    trunk_pose = data.qpos[:7].copy()
    data.qvel[6:] = 1.0 if robot in ("a1", "b2") else 0.01
    steps_per_second = round(1 / model.opt.timestep)
    for tick in range(2 * steps_per_second):
        mujoco.mj_step(model, data)
        if held_trunk:
            data.qpos[:7] = trunk_pose
            data.qvel[:6] = 0
        assert data.ncon == 0
        if tick >= steps_per_second:
            assert (
                np.abs(data.actuator_force) < model.actuator_forcerange[:, 1]
            ).all()
            assert np.max(np.abs(data.qvel[6:])) < 0.01


def test_a1_model_and_native_link_contacts() -> None:
    base = TERRAIN_ROBOTS["a1"](ARENA)
    train = base.mj_model
    full = full_collision(train, base)
    feet = ("FR", "FL", "RR", "RL")
    joints = [
        f"{leg}_{axis}" for leg in feet for axis in ("hip", "thigh", "calf")
    ]
    assert [train.joint(i + 1).name for i in range(12)] == [
        f"{j}_joint" for j in joints
    ]
    assert [train.actuator(i).name for i in range(12)] == joints
    for m in (train, full, base.mjx_model):
        assert m.opt.timestep == pytest.approx(0.004)
        assert m.opt.integrator == mujoco.mjtIntegrator.mjINT_EULER
        assert m.opt.solver == mujoco.mjtSolver.mjSOL_NEWTON
        assert m.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL
        assert (m.opt.iterations, m.opt.ls_iterations, m.opt.impratio) == (
            4,
            8,
            100,
        )
        assert m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_EULERDAMP
        np.testing.assert_array_equal(m.actuator_trnid[:, 0], np.arange(1, 13))
        np.testing.assert_allclose(m.dof_armature[6:], 0.01)
        np.testing.assert_allclose(m.dof_frictionloss[6:], 0.2)
        np.testing.assert_allclose(m.actuator_ctrlrange, m.jnt_range[1:])
        np.testing.assert_array_equal(
            m.actuator_forcerange, [[-33.5, 33.5]] * 12
        )
    np.testing.assert_array_equal(train.body_inertia, full.body_inertia)
    np.testing.assert_array_equal(train.body_mass, full.body_mass)
    for m in (train, full):
        np.testing.assert_allclose(m.key("home").ctrl, [0, 0.9, -1.8] * 4)
        for leg in feet:
            foot, site = m.geom(leg), m.site(leg)
            assert foot.bodyid[0] == site.bodyid[0] == m.body(f"{leg}_calf").id
            np.testing.assert_array_equal(foot.pos, site.pos)
            assert foot.size[0] == pytest.approx(0.02)
            assert foot.priority[0] < m.geom("floor").priority[0]
            assert foot.margin[0] == 0
    assert colliding(train) == 5
    # Eight trunk geoms, six per leg and the source's extra FL hip cylinder.
    assert colliding(full) == colliding(train) + 33
    original = mujoco.MjModel.from_xml_path(
        str(mjx_env.MENAGERIE_PATH / "unitree_a1/a1.xml")
    )
    for field in (
        "geom_type",
        "geom_size",
        "geom_pos",
        "geom_quat",
        "geom_bodyid",
    ):
        np.testing.assert_allclose(
            getattr(full, field)[full.geom_group == 3],
            getattr(original, field)[original.geom_group == 3],
        )
    for friction in (0.4, 1.0):
        train.geom_friction[train.geom("floor").id, 0] = friction
        train.hfield_data[:] = 0.5
        contact_data = mujoco.MjData(train)
        mujoco.mj_resetDataKeyframe(train, contact_data, train.key("home").id)
        contact_data.qpos[2] -= 0.01
        mujoco.mj_forward(train, contact_data)
        assert contact_data.ncon > 0
        for contact in contact_data.contact:
            assert contact.dim == 3 and contact.friction[0] == pytest.approx(
                friction
            )
            np.testing.assert_allclose(
                contact.solimp, train.geom("floor").solimp
            )
    d = mujoco.MjData(train)
    mujoco.mj_resetDataKeyframe(train, d, train.key("home").id)
    d.ctrl[:] = d.qpos[7:] + 0.1
    d.qvel[6:] = [100, 0, -100] * 4
    mujoco.mj_forward(train, d)
    np.testing.assert_allclose(d.actuator_force, [-33.5, 3.5, 33.5] * 4)
    np.testing.assert_allclose(d.qfrc_passive[6:], [-1.0, 0, 1.0] * 4)


def test_b2_actuator_order_and_native_collisions() -> None:
    base = TERRAIN_ROBOTS["b2"](ARENA)
    train = base.mj_model
    full = full_collision(train, base)
    feet = ("FL", "FR", "RL", "RR")
    axes = ("hip", "thigh", "calf")
    home = [0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1, -1.5, -0.1, 1, -1.5]
    for model in (train, base.mjx_model, full):
        assert (model.opt.iterations, model.opt.ls_iterations) == (5, 3)
        assert model.opt.timestep == pytest.approx(0.02 / 10)
        assert model.opt.impratio == 1
        assert int(model.opt.cone) == int(mujoco.mjtCone.mjCONE_PYRAMIDAL)
        assert int(model.opt.disableflags) & int(
            mujoco.mjtDisableBit.mjDSBL_EULERDAMP
        )
        assert int(model.opt.integrator) == int(
            mujoco.mjtIntegrator.mjINT_EULER
        )
        np.testing.assert_array_equal(
            model.actuator_trnid[:, 0], np.arange(1, 13)
        )
        np.testing.assert_allclose(
            model.actuator_ctrlrange, model.jnt_range[1:]
        )
        limits = np.tile([200, 200, 320], 4)
        np.testing.assert_array_equal(
            model.actuator_forcerange, np.column_stack((-limits, limits))
        )
        np.testing.assert_allclose(model.dof_armature, 0.1)
        np.testing.assert_allclose(model.dof_damping, 1.0)
    for model, count in ((train, 5), (full, 33)):
        assert colliding(model) == count
        assert model.body_subtreemass[1] == pytest.approx(83.498292)
        np.testing.assert_allclose(model.key("home").ctrl, home)
        np.testing.assert_allclose(model.key("home").qpos[7:], home)
        assert (np.asarray(home) - 0.5 >= model.jnt_range[1:, 0]).all()
        assert (np.asarray(home) + 0.5 <= model.jnt_range[1:, 1]).all()
        for leg in feet:
            foot = model.geom(leg)
            assert (
                foot.bodyid[0]
                == model.site(leg).bodyid[0]
                == model.body(f"{leg}_calf").id
            )
            assert foot.size[0] == pytest.approx(0.032)
            np.testing.assert_array_equal(foot.pos, model.site(leg).pos)
            assert foot.priority[0] < model.geom("floor").priority[0]
            assert foot.margin[0] == 0
        names = [f"{leg}_{axis}" for leg in feet for axis in axes]
        assert [model.actuator(i).name for i in range(12)] == names
        assert [model.joint(i + 1).name for i in range(12)] == [
            f"{name}_joint" for name in names
        ]
    original = mujoco.MjModel.from_xml_path(str(b2.MODEL_DIR / "b2.xml"))
    np.testing.assert_array_equal(train.body_inertia, original.body_inertia)
    np.testing.assert_array_equal(train.body_mass, original.body_mass)
    for field in (
        "geom_type",
        "geom_size",
        "geom_pos",
        "geom_quat",
        "geom_bodyid",
    ):
        np.testing.assert_allclose(
            getattr(full, field)[full.geom_group == 3],
            getattr(original, field)[original.geom_group == 3],
        )
    for mu in (0.4, 1.0):
        train.geom_friction[0, 0] = mu
        train.hfield_data[:] = 0.5
        data = mujoco.MjData(train)
        mujoco.mj_resetDataKeyframe(train, data, train.key("home").id)
        data.qpos[2] -= 0.1
        mujoco.mj_forward(train, data)
        assert data.ncon > 0
        for contact in data.contact:
            assert contact.dim == 3 and contact.friction[0] == pytest.approx(mu)
            np.testing.assert_allclose(
                contact.solimp, train.geom("floor").solimp
            )
    data.ctrl[:] = data.qpos[7:] + 0.1
    data.qvel[6:] = [100, 0, -100] * 4
    mujoco.mj_forward(train, data)
    np.testing.assert_allclose(data.actuator_force, [-200, 40, 320] * 4)
    np.testing.assert_allclose(data.qfrc_passive[6:], [-100, 0, 100] * 4)


def test_b2_rl_gains_lose_the_stance() -> None:
    base = TERRAIN_ROBOTS["b2"](ARENA, gains=PDGains(kp=160, kd=5))
    m = base.mj_model
    m.hfield_data[:] = 0.5
    data = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, data, m.key("home").id)
    mujoco.mj_step(m, data, nstep=round(8 / m.opt.timestep))
    assert data.qpos[2] < FALL_HEIGHT_RATIO * base.STANDING_HEIGHT


def test_a2_model_order_contact_and_joint_friction() -> None:
    base = TERRAIN_ROBOTS["a2"](ARENA)
    m = base.mj_model
    full = full_collision(m, base)
    source = mujoco.MjModel.from_xml_path(str(a2.MODEL_DIR / "a2.xml"))
    legs = ("FL", "RL", "FR", "RR")
    axes = ("hip", "thigh", "calf")
    names = [f"{leg}_{axis}" for leg in legs for axis in axes]
    expected_pose = [
        v for hip in (-0.1, -0.1, 0.1, 0.1) for v in (hip, 0.9, -1.8)
    ]
    assert [m.actuator(i).name for i in range(12)] == names
    np.testing.assert_allclose(m.key("home").ctrl, expected_pose)
    np.testing.assert_allclose(m.key("home").qpos[7:], expected_pose)
    assert m.key("home").qpos[2] == 0.4
    for model in (m, base.mjx_model, full):
        assert (model.opt.iterations, model.opt.ls_iterations) == (6, 12)
        assert model.opt.timestep == pytest.approx(0.02 / 10)
        assert int(model.opt.integrator) == int(
            mujoco.mjtIntegrator.mjINT_EULER
        )
        assert int(model.opt.disableflags) & int(
            mujoco.mjtDisableBit.mjDSBL_EULERDAMP
        )
        assert int(model.opt.cone) == int(mujoco.mjtCone.mjCONE_PYRAMIDAL)
        assert model.opt.impratio == 1
        np.testing.assert_array_equal(
            model.actuator_trnid[:, 0], np.arange(1, 13)
        )
        np.testing.assert_allclose(
            model.actuator_ctrlrange, source.jnt_range[1:]
        )
        np.testing.assert_allclose(
            model.actuator_forcerange, source.jnt_actfrcrange[1:]
        )
        for field in (
            "dof_armature",
            "dof_damping",
            "dof_frictionloss",
            "body_mass",
            "body_inertia",
        ):
            np.testing.assert_allclose(
                getattr(model, field), getattr(source, field), rtol=1e-6
            )
    assert colliding(m) == 5
    assert colliding(full) == 1 + np.count_nonzero(source.geom_group == 3)
    for field in (
        "geom_type",
        "geom_size",
        "geom_pos",
        "geom_quat",
        "geom_bodyid",
    ):
        np.testing.assert_allclose(
            getattr(full, field)[full.geom_group == 3],
            getattr(source, field)[source.geom_group == 3],
        )
    for leg in legs:
        foot, site = m.geom(leg), m.site(leg)
        assert foot.bodyid[0] == site.bodyid[0] == m.body(f"{leg}_calf").id
        np.testing.assert_array_equal(foot.pos, site.pos)
        assert foot.size[0] == pytest.approx(0.032)
        assert foot.priority[0] < m.geom("floor").priority[0]
    m.hfield_data[:] = 0.5
    m.geom("floor").friction[0] = 0.4
    data = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, data, m.key("home").id)
    data.qpos[2] -= 0.1
    mujoco.mj_forward(m, data)
    assert data.ncon and data.nf == 12
    for contact in data.contact:
        assert contact.dim == 3 and contact.friction[0] == pytest.approx(0.4)
        np.testing.assert_allclose(contact.solimp, m.geom("floor").solimp)
    data.qpos[2] = 2.0
    data.ctrl[:] = data.qpos[7:] + 0.1
    data.qvel[6:] = [100, 0, -100] * 4
    mujoco.mj_forward(m, data)
    np.testing.assert_allclose(data.actuator_force, [-120, 10, 180] * 4)
    np.testing.assert_allclose(data.qfrc_passive[6:], [-20, 0, 100] * 4)
    # Use the same joint positions and velocities in MJX's actuation stage.
    stepped = jax.jit(mjx.fwd_actuation)(base.mjx_model, mjx.put_data(m, data))
    np.testing.assert_allclose(
        stepped.actuator_force, data.actuator_force, atol=1e-5
    )
