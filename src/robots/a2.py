"""Unitree A2 on Playground's Go1 joystick task (sources in docs/robots.md)."""

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from mujoco_playground._src.locomotion.go1 import go1_constants as consts

from config.hfield_config import HFieldConfig
from robots.go1 import Go1Terrain, joystick_foot, joystick_sensors
from robots.terrain import (
    OWN_GAINS,
    arena_scene,
    episode_scale,
    leg_length_scale,
)

MODEL_DIR = (
    Path(__file__).resolve().parents[2]
    / "assets/unitree_mujoco/unitree_robots/a2"
)
FEET_ONLY = "a2_feetonly.xml"
FULL_MODEL = "a2_full_collision.xml"
# Source joint order: FL, RL, FR, RR. Unitree MJLab's left hips are negative.
HOME_POSE = "-0.1 0.9 -1.8 -0.1 0.9 -1.8 0.1 0.9 -1.8 0.1 0.9 -1.8"


def required(root: ET.Element, path: str) -> ET.Element:
    node = root.find(path)
    if node is None:
        raise ValueError(f"pinned A2 model is missing {path}")
    return node


def collision_models(xml: bytes) -> tuple[bytes, bytes]:
    root = ET.fromstring(xml)
    root.remove(required(root, "sensor"))
    option = required(root, "option")
    option.attrib.update(
        integrator="Euler",
        cone="pyramidal",
        impratio="1",
        iterations="6",
        ls_iterations="12",
    )
    ET.SubElement(option, "flag", eulerdamp="disable")
    trunk = required(root, "./worldbody/body[@name='base_link']")
    trunk.set("name", "trunk")
    sensors = joystick_sensors(root)
    collision = required(root, ".//default[@class='collision']/geom")
    for geom in (collision, required(root, ".//default[@class='foot']/geom")):
        geom.attrib.update(
            contype="0", conaffinity="1", margin="0", priority="0", condim="3"
        )
    for leg in consts.FEET_SITES:
        calf = required(trunk, f".//body[@name='{leg}_calf']")
        joystick_foot(sensors, calf, required(calf, "geom[@class='foot']"), leg)

    actuators = required(root, "actuator")
    by_joint = {motor.attrib["joint"]: motor for motor in actuators}
    actuators.clear()
    for joint in trunk.findall(".//body/joint"):
        name = joint.attrib["name"]
        motor = by_joint.pop(name)
        kp, kv = (150, 6) if name.endswith("_calf_joint") else (100, 4)
        motor.tag = "position"
        motor.attrib.update(
            kp=str(kp),
            kv=str(kv),
            forcerange=motor.attrib["ctrlrange"],
            ctrlrange=joint.attrib["range"],
        )
        actuators.append(motor)
    if by_joint:
        raise ValueError(
            f"A2 actuators without corresponding hinges: {sorted(by_joint)}"
        )
    full = ET.tostring(root)
    collision.set("conaffinity", "0")
    return ET.tostring(root), full


class A2Terrain(Go1Terrain):
    STANDING_HEIGHT = 0.325
    LEG_LENGTH = 0.582
    SCALE = leg_length_scale(LEG_LENGTH)
    EPISODE_SCALE = episode_scale(SCALE, top_vx=1.5)
    FULL_COLLISION = (FEET_ONLY, FULL_MODEL)

    @staticmethod
    def default_config() -> Any:
        config = Go1Terrain.default_config()
        config.sim_dt = config.ctrl_dt / 10
        return config

    @classmethod
    def scene_xml(cls, config: HFieldConfig) -> str:
        return arena_scene(
            "a2",
            FEET_ONLY,
            config,
            sensors="",
            spawn_z=0.4,
            home_pose=HOME_POSE,
        )

    @classmethod
    def assets(cls) -> dict[str, bytes]:
        model = MODEL_DIR / "a2.xml"
        if not model.is_file():
            raise FileNotFoundError("A2 assets missing: run 'just fetch-a2'")
        assets = {
            p.name: p.read_bytes() for p in (MODEL_DIR / "meshes").glob("*.STL")
        }
        assets[FEET_ONLY], assets[FULL_MODEL] = collision_models(
            model.read_bytes()
        )
        return assets

    def _build_env(self, config: Any, hfield: HFieldConfig) -> None:
        self._build_position_model(
            config, hfield, OWN_GAINS, tuple(consts.FEET_SITES)
        )
