"""Unitree A1 on Playground's Go1 joystick task and the tiled arena."""

import xml.etree.ElementTree as ET
from typing import Any

from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.go1 import go1_constants as consts

from config.hfield_config import HFieldConfig
from robots.go1 import Go1Terrain, joystick_foot, joystick_sensors
from robots.terrain import PDGains, arena_scene, episode_scale, leg_length_scale

FEET_ONLY = "a1_feetonly.xml"
FULL_MODEL = "a1_full_collision.xml"
HOME_POSE = " ".join(["0 0.9 -1.8"] * 4)
GAINS = PDGains(kp=35.0, kd=0.5, damping=0.01)


def required(root: ET.Element, path: str) -> ET.Element:
    node = root.find(path)
    if node is None:
        raise ValueError(f"pinned A1 model is missing {path}")
    return node


def collision_models(xml: bytes) -> tuple[bytes, bytes]:
    """Build the training and native models from the same collision classes."""
    root = ET.fromstring(xml)
    option = required(root, "option")
    option.attrib.update(cone="pyramidal", iterations="4", ls_iterations="8")
    ET.SubElement(option, "flag", eulerdamp="disable")
    root.remove(required(root, "keyframe"))
    trunk = required(root, "./worldbody/body[@name='trunk']")
    ET.SubElement(trunk, "site", name="imu")
    sensors = joystick_sensors(root)
    collision = required(root, ".//default[@class='collision']/geom")
    collision.attrib.update(contype="0", conaffinity="1", margin="0")
    foot = required(root, ".//default[@class='foot']/geom")
    foot.attrib.update(priority="0", condim="3", contype="0", conaffinity="1")
    for leg in consts.FEET_SITES:
        calf = required(trunk, f".//body[@name='{leg}_calf']")
        sphere = required(calf, "geom[@class='foot']")
        sphere.set("pos", foot.attrib["pos"])
        joystick_foot(sensors, calf, sphere, leg)
    full = ET.tostring(root)
    collision.set("conaffinity", "0")
    return ET.tostring(root), full


class A1Terrain(Go1Terrain):
    STANDING_HEIGHT = 0.239
    LEG_LENGTH = 0.420
    SCALE = leg_length_scale(LEG_LENGTH)
    EPISODE_SCALE = episode_scale(SCALE, top_vx=1.5)
    FULL_COLLISION = (FEET_ONLY, FULL_MODEL)

    @classmethod
    def scene_xml(cls, config: HFieldConfig) -> str:
        return arena_scene(
            "a1",
            FEET_ONLY,
            config,
            sensors="",
            spawn_z=0.27,
            home_pose=HOME_POSE,
        )

    @classmethod
    def assets(cls) -> dict[str, bytes]:
        path = mjx_env.MENAGERIE_PATH / "unitree_a1"
        assets: dict[str, bytes] = {}
        mjx_env.update_assets(assets, path / "assets")
        assets[FEET_ONLY], assets[FULL_MODEL] = collision_models(
            (path / "a1.xml").read_bytes()
        )
        return assets

    def _build_env(self, config: Any, hfield: HFieldConfig) -> None:
        self._build_position_model(
            config, hfield, GAINS, tuple(consts.FEET_SITES)
        )
