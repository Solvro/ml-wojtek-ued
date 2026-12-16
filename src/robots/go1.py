"""Unitree Go1: Playground's Go1JoystickRoughTerrain on the tiled arena."""

import dataclasses
import xml.etree.ElementTree as ET
from typing import Any

import jax
from mujoco import mjx
from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.go1 import base as go1_base
from mujoco_playground._src.locomotion.go1 import joystick
from mujoco_playground._src.locomotion.go1 import randomize as go1_randomize

from config.hfield_config import HFieldConfig
from robots.terrain import PDGains, TerrainRobot, arena_scene, compile_scene

HOME_POSE = "0.1 0.9 -1.8 -0.1 0.9 -1.8 0.1 0.9 -1.8 -0.1 0.9 -1.8"


def joystick_sensors(root: ET.Element) -> ET.Element:
    """Create the sensors read by the Go1 joystick task at its IMU site."""
    sensors = ET.SubElement(root, "sensor")
    for kind, name in (
        ("accelerometer", "accelerometer"),
        ("gyro", "gyro"),
        ("velocimeter", "local_linvel"),
    ):
        ET.SubElement(sensors, kind, site="imu", name=name)
    for kind, name in (
        ("framezaxis", "upvector"),
        ("framelinvel", "global_linvel"),
        ("frameangvel", "global_angvel"),
    ):
        ET.SubElement(sensors, kind, objtype="site", objname="imu", name=name)
    return sensors


def joystick_foot(
    sensors: ET.Element, body: ET.Element, sphere: ET.Element, foot: str
) -> None:
    """Place the named site and its contact and velocity sensors on the foot."""
    sphere.set("name", foot)
    ET.SubElement(body, "site", name=foot, pos=sphere.attrib["pos"])
    ET.SubElement(
        sensors,
        "framelinvel",
        objtype="site",
        objname=foot,
        name=f"{foot}_global_linvel",
    )
    ET.SubElement(
        sensors,
        "contact",
        name=f"{foot}_floor_found",
        geom1=foot,
        geom2="floor",
        reduce="mindist",
        num="1",
        data="found",
    )


class Go1Terrain(TerrainRobot, joystick.Joystick):
    LEG_LENGTH = 0.449
    # standing trunk height 0.258 m (measured) over Wojtek's design 0.10 m
    SCALE = 2.5
    STANDING_HEIGHT = 0.258
    FULL_COLLISION = ("go1_mjx_feetonly.xml", "go1_mjx_fullcollisions.xml")
    domain_randomize = staticmethod(go1_randomize.domain_randomize)

    @classmethod
    def scene_xml(cls, config: HFieldConfig) -> str:
        return arena_scene(
            "go1",
            "go1_mjx_feetonly.xml",
            config,
            sensors='<include file="sensor_feet.xml"/>',
            spawn_z=0.35,
            home_pose=HOME_POSE,
        )

    @classmethod
    def assets(cls) -> dict[str, bytes]:
        return go1_base.get_assets()

    @staticmethod
    def default_config() -> Any:
        return joystick.default_config()

    def native_command_range(self) -> tuple[list[float], list[float]]:
        # go1/joystick.py: each component uniform in +-command_config.a
        a = [float(x) for x in self._config.command_config.a]
        return [-x for x in a], a

    def _build_env(self, config: Any, hfield: HFieldConfig) -> None:
        xml_path = self._write_scene(hfield)
        go1_base.Go1Env.__init__(self, xml_path=xml_path, config=config)
        self._post_init()

    def _build_position_model(
        self,
        config: Any,
        hfield: HFieldConfig,
        gains: PDGains,
        feet: tuple[str, ...],
    ) -> None:
        """Go1 joystick on a replacement model with its own position servos."""
        mjx_env.MjxEnv.__init__(self, config, None)
        self._xml_path = self._write_scene(hfield)
        self._model_assets = self.assets()
        model = compile_scene(self.scene_xml(hfield), self._model_assets)
        gains.apply(model)
        model.opt.timestep = config.sim_dt
        model.opt.ccd_iterations = 20
        model.vis.global_.offwidth = 3840
        model.vis.global_.offheight = 2160
        self._mj_model = model
        self._mjx_model = mjx.put_model(model, impl=config.impl)
        self._imu_site_id = model.site("imu").id
        self._feet_floor_found_sensor = [
            model.sensor(f"{foot}_floor_found").id for foot in feet
        ]
        self._post_init()

    def actor_obs(self, state: mjx_env.State) -> jax.Array:
        return self._get_obs(state.data, dict(state.info))["state"]

    def _gravity_z(self, data: mjx.Data) -> jax.Array:
        return self.get_gravity(data)[-1]

    def _with_command(
        self, state: mjx_env.State, rng: jax.Array
    ) -> mjx_env.State:
        # Playground's reset draws a command of its own range, not
        # `sample_command`; the obs it built holds that one
        state.info["command"] = self._forward_command(rng)
        obs = self._get_obs(state.data, state.info)
        return dataclasses.replace(state, obs=obs)
