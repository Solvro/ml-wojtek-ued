"""Shared base of the Playground quadrupeds on the tiled UED arena
(docs/robots.md)."""

import abc
import dataclasses
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx
from mujoco_playground._src import mjx_env

from config.hfield_config import HFieldConfig
from env.overrides import WOJTEK_VX
from hfield.tiles import TileLayout
from wojtek_env.envs import height_scan

WOJTEK_HEIGHT = 0.10  # m, Wojtek's standing trunk height: scale 1
REFERENCE_STANCE_FRACTION = (
    0.59  # mean standing height / leg length of paper robots
)
FALL_HEIGHT_RATIO = 0.6  # Wojtek: fall.min_height 0.06 of 0.10
MAX_TILT_GZ = -0.4  # Wojtek: fall.max_tilt_gz
# eval commands are at least this much faster than the success threshold
EVAL_SPEED_MARGIN = 1.2
SCAN_X, SCAN_Y, SCAN_N, SCAN_CLIP = (0.65, 1.45), (-0.3, 0.3), 5, 0.3
# `robot.actor_scan`: the actor's grid sits around the feet, a memoryless
# policy forgets what the critic's far grid saw before it is underfoot
ACTOR_SCAN_X, ACTOR_SCAN_Y = (-0.12, 0.2), (-0.1, 0.1)
# m, Gaussian std on the actor's scan in train envs; flat, not x scale, as
# Playground's own obs noise
ACTOR_SCAN_NOISE = 0.02
# `robot.terrain_reward`: the swing peak above the terrain under each foot
TERRAIN_SWING_PEAK = "terrain_swing_peak"


def leg_length_scale(leg_length: float) -> float:
    return round(leg_length * REFERENCE_STANCE_FRACTION / WOJTEK_HEIGHT, 1)


def episode_scale(scale: float, top_vx: float) -> float:
    # A 0.2 increment is the smallest single-decimal multiplier for which
    # a 300-control level contains only whole 20-control unrolls.
    return max(1.0, round(5 * WOJTEK_VX[1] * scale / top_vx) / 5)


def arena_scene(
    name: str,
    robot_xml: str,
    config: HFieldConfig,
    *,
    sensors: str,
    spawn_z: float,
    home_pose: str,
) -> str:
    """The robot's MJX model plus the arena's one `hfield` geom (`floor`)."""
    layout = TileLayout(config)
    r, amp, n = layout.half, config.amplitude, layout.nodes
    return f"""<mujoco model="{name}_accel_scene">
  <include file="{robot_xml}"/>
  <asset>
    <hfield name="hfield" nrow="{n}" ncol="{n}"
      size="{r:.4f} {r:.4f} {2 * amp:.6f} {config.base_z:.4f}"/>
  </asset>
  <worldbody>
    <geom name="floor" type="hfield" hfield="hfield" pos="0 0 {-amp:.6f}"
      contype="1" conaffinity="0" priority="1" friction="1.0"/>
  </worldbody>
  {sensors}
  <keyframe>
    <key name="home" qpos="0 0 {spawn_z} 1 0 0 0 {home_pose}" ctrl="{home_pose}"/>
  </keyframe>
</mujoco>
"""  # noqa: E501 (MJCF template: one element per line)


def compile_scene(xml: str, assets: dict[str, bytes]) -> Any:
    # mujoco is a C extension that ty cannot introspect
    return mujoco.MjModel.from_xml_string(  # ty: ignore[unresolved-attribute]
        xml, assets=assets
    )


def playground_backend(backend: str) -> str:
    """jax: on warp, a foot's contact with the tiled arena's hfield blows up
    more often the farther its tile is from the arena origin (16 x 16 tiles:
    1.5-5 % of random-action steps for Go1, 0-0.5 % on a 2 x 2 arena), which
    ends those episodes and teaches the robot to stand still."""
    if backend == "warp":
        raise ValueError(
            "backend=warp is not supported for the Playground robots: their "
            "foot contacts with the tiled arena diverge on warp far from the "
            "arena origin (docs/robots.md). Use backend=jax or "
            "backend=auto (jax for these robots)"
        )
    if backend not in ("auto", "jax"):
        raise ValueError(f"backend must be jax, warp or auto, got {backend!r}")
    return "jax"


@dataclasses.dataclass(frozen=True)
class PDGains:
    """Overrides of the leg actuators; None keeps the robot's own value."""

    kp: float | None = None  # actuator position gain
    kd: float | None = None  # actuator velocity gain (kv)
    damping: float | None = None  # passive damping of the 12 leg joints

    def apply(self, model: Any) -> None:
        if self.kp is not None:
            model.actuator_gainprm[:, 0] = self.kp
            model.actuator_biasprm[:, 1] = -self.kp
        if self.kd is not None:
            model.actuator_biasprm[:, 2] = -self.kd
        if self.damping is not None:
            model.dof_damping[6:] = self.damping


OWN_GAINS = PDGains()


class TerrainRobot(abc.ABC):
    """Mixin over a Playground joystick env; put it first in the bases."""

    LEG_LENGTH: ClassVar[float]  # hip pitch to sole with a straight leg, m
    SCALE: ClassVar[float]  # arena length relative to Wojtek
    STANDING_HEIGHT: ClassVar[float]  # m, trunk above flat ground, settled
    # control steps per Wojtek `level_steps` step (`robots.scale.level_steps`)
    EPISODE_SCALE: ClassVar[float] = 1.0
    # (feet-only, full-collision) robot XML names for sim2sim's
    # full_collision variant; None: the model has no full-collision version
    FULL_COLLISION: ClassVar[tuple[str, str] | None] = None
    # (model, rng) -> (model, in_axes); None: Playground has none for it
    domain_randomize: ClassVar[Callable[..., Any] | None] = None

    # the Playground env this mixes into provides these
    mj_model: Any
    mjx_model: Any
    dt: Any
    _config: Any
    _feet_site_id: Any
    _init_q: jax.Array
    _mj_model: Any
    _mjx_model: Any

    @classmethod
    @abc.abstractmethod
    def scene_xml(cls, config: HFieldConfig) -> str: ...

    @classmethod
    @abc.abstractmethod
    def assets(cls) -> dict[str, bytes]: ...

    @abc.abstractmethod
    def _build_env(self, config: Any, hfield: HFieldConfig) -> None: ...

    @abc.abstractmethod
    def actor_obs(self, state: mjx_env.State) -> jax.Array:
        """The actor observation of `state`'s data and info as `step` builds
        it, without advancing the env; export/playground_obs.py shifts the
        inputs to measure the layout."""

    @abc.abstractmethod
    def _gravity_z(self, data: mjx.Data) -> jax.Array:
        """z of gravity in the trunk frame: -1 upright, > -0.4 is a fall."""

    def __init__(
        self,
        hfield: HFieldConfig,
        backend: str = "jax",
        episode_length: int = 1000,
        eval_travel: tuple[float, int] | None = None,
        *,
        scale: float | None = None,
        gains: PDGains = OWN_GAINS,
        terrain_reward: bool = False,
        actor_scan: bool = False,
        actor_scan_noise: float = 0.0,
    ):
        """`eval_travel`: (success threshold in m, steps per episode) of an
        eval env: straight-ahead commands (vy = wz = 0) whose vx starts where
        the threshold is reachable.
        `scale`: size relative to Wojtek (scan grid, travel bounds); `hfield`
        must be scaled by the same value. None: `SCALE`.
        `terrain_reward`: foot heights of the reward above the terrain under
        each foot.
        `actor_scan`: a height scan around the feet appended to the actor
        obs, with Gaussian noise of std `actor_scan_noise` m."""
        config = self.default_config()
        self._backend = playground_backend(backend)
        config.impl = self._backend
        config.episode_length = episode_length
        self._build_env(config, hfield)
        if gains != OWN_GAINS:
            gains.apply(self._mj_model)
            self._mjx_model = mjx.put_model(self._mj_model, impl=config.impl)
        self.scale = type(self).SCALE if scale is None else scale
        self.terrain_reward = terrain_reward
        self.actor_scan = actor_scan
        self.actor_scan_noise = actor_scan_noise
        self._hfield_config = hfield
        self._layout = TileLayout(hfield)
        # FunctionalEnv sets this to the env's tile centre around reset
        self.spawn_xy = jnp.zeros(2)
        self._scan_grid = self._grid(SCAN_X, SCAN_Y)
        self._actor_grid = self._grid(ACTOR_SCAN_X, ACTOR_SCAN_Y)
        low, high = self.native_command_range()
        # the forward slice of Playground's (vx, vy, wz) box
        low[0] = max(low[0], 0.0)
        if eval_travel is not None:
            meters, steps = eval_travel
            low[0] = max(low[0], EVAL_SPEED_MARGIN * meters / (steps * self.dt))
            # success scores straight-line travel: a turn or strafe command
            # bends the path and caps it below the threshold
            low[1:], high[1:] = [0.0, 0.0], [0.0, 0.0]
        if low[0] >= high[0]:
            raise ValueError(
                f"{type(self).__name__}: eval vx floor {low[0]:.2f} m/s is at "
                f"or past the top of its command range {high[0]:.2f} m/s; "
                "lower min_travel or raise level_steps"
            )
        self._cmd_low, self._cmd_high = jnp.array(low), jnp.array(high)

    @staticmethod
    @abc.abstractmethod
    def default_config() -> Any: ...

    @abc.abstractmethod
    def native_command_range(self) -> tuple[list[float], list[float]]:
        """(low, high) of (vx, vy, wz) in Playground's config of the env."""

    def _write_scene(self, hfield: HFieldConfig) -> str:
        # Playground's env classes read the scene from a path; its includes
        # resolve through `assets`
        scene = Path(tempfile.mkdtemp()) / "accel_scene.xml"
        scene.write_text(self.scene_xml(hfield))
        return scene.as_posix()

    def terrain_height(self, xy: jax.Array) -> jax.Array:
        """Bilinear height (m) of the live arena at world `xy` (..., 2)."""
        c, layout = self._hfield_config, self._layout
        n = layout.nodes
        grid = self.mjx_model.hfield_data.reshape(n, n)
        u = (xy + layout.half) / (2 * layout.half) * (n - 1)
        u = jnp.clip(u, 0.0, n - 1.000001)
        i0 = jnp.floor(u).astype(jnp.int32)
        f = u - i0
        col, row = i0[..., 0], i0[..., 1]
        fx, fy = f[..., 0], f[..., 1]
        top = grid[row, col] * (1 - fx) + grid[row, col + 1] * fx
        bottom = grid[row + 1, col] * (1 - fx) + grid[row + 1, col + 1] * fx
        level = top * (1 - fy) + bottom * fy
        return (2 * level - 1) * c.amplitude

    def command_frame_velocity(self, data: mjx.Data) -> jax.Array:
        """Linear velocity in the frame the reward tracks commands in: the
        `local_linvel` velocimeter's site (Barkour's faces the torso's -x)."""
        return mjx_env.get_sensor_data(self.mj_model, data, "local_linvel")

    def _forward_command(self, rng: jax.Array) -> jax.Array:
        return jax.random.uniform(
            rng, (3,), minval=self._cmd_low, maxval=self._cmd_high
        )

    def sample_command(self, rng: jax.Array, *_: Any) -> jax.Array:
        return self._forward_command(rng)

    def _with_command(
        self, state: mjx_env.State, rng: jax.Array
    ) -> mjx_env.State:
        """Envs whose reset does not draw through `sample_command` override."""
        del rng
        return state

    def _obs_dict(self, obs: Any) -> dict[str, jax.Array]:
        return dict(obs)

    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, cmd_rng = jax.random.split(rng)
        init_q = self._init_q
        self._init_q = init_q.at[0:2].add(self.spawn_xy)
        try:
            state = super().reset(rng)  # ty: ignore[unresolved-attribute]
        finally:
            self._init_q = init_q
        if self.terrain_reward and "swing_peak" in state.info:
            state.info[TERRAIN_SWING_PEAK] = jnp.zeros_like(
                state.info["swing_peak"]
            )
        return self._with_scan(self._with_command(state, cmd_rng))

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        state = super().step(state, action)  # ty: ignore[unresolved-attribute]
        info = state.info
        # restarts at contact, as Playground's `swing_peak`
        if self.terrain_reward and TERRAIN_SWING_PEAK in info:
            info[TERRAIN_SWING_PEAK] *= ~info["last_contact"]
        return self._with_scan(state)

    def _get_reward(
        self,
        data: mjx.Data,
        action: jax.Array,
        info: dict[str, Any],
        *rest: Any,
    ) -> dict[str, jax.Array]:
        """With `terrain_reward`, feet_clearance (feet sites' z in `data`)
        and feet_height (`swing_peak`) read heights above the terrain."""
        if self.terrain_reward and TERRAIN_SWING_PEAK in info:
            feet = self._feet_site_id
            xyz = data.site_xpos[feet]
            above = xyz[:, 2] - self.terrain_height(xyz[:, :2])
            # Playground's step passes its state.info: the peak persists
            info[TERRAIN_SWING_PEAK] = jnp.maximum(
                info[TERRAIN_SWING_PEAK], above
            )
            info = {**info, "swing_peak": info[TERRAIN_SWING_PEAK]}
            data = data.replace(site_xpos=data.site_xpos.at[feet, 2].set(above))
        return super()._get_reward(  # ty: ignore[unresolved-attribute]
            data, action, info, *rest
        )

    def _grid(
        self, x_range: tuple[float, float], y_range: tuple[float, float]
    ) -> jax.Array:
        return jnp.array(
            height_scan.body_grid(
                [x * self.scale for x in x_range],
                [y * self.scale for y in y_range],
                SCAN_N,
                SCAN_N,
            )
        )

    def _scan(self, data: mjx.Data, grid: jax.Array) -> jax.Array:
        yaw = height_scan.yaw_from_quat(data.qpos[3:7])
        xy = height_scan.world_xy(grid, data.qpos[0:2], yaw)
        ref_z = jnp.min(data.site_xpos[self._feet_site_id][:, 2])
        return height_scan.scan_values(
            self.terrain_height(xy), ref_z, SCAN_CLIP * self.scale
        )

    def _with_scan(self, state: mjx_env.State) -> mjx_env.State:
        obs, info = self._obs_dict(state.obs), state.info
        obs["privileged_state"] = jnp.concatenate(
            [obs["privileged_state"], self._scan(state.data, self._scan_grid)]
        )
        if self.actor_scan:
            feet = self._scan(state.data, self._actor_grid)
            if self.actor_scan_noise > 0:
                info = dict(info)
                info["rng"], key = jax.random.split(info["rng"])
                noise = jax.random.normal(key, feet.shape)
                feet = feet + self.actor_scan_noise * noise
            obs["state"] = jnp.concatenate([obs["state"], feet])
        return dataclasses.replace(state, obs=obs, info=info)

    def _get_termination(self, data: mjx.Data) -> jax.Array:
        height = data.qpos[2] - self.terrain_height(data.qpos[0:2])
        low = height < FALL_HEIGHT_RATIO * self.STANDING_HEIGHT
        tilted = self._gravity_z(data) > MAX_TILT_GZ
        return low | tilted
