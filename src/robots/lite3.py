"""Deep Robotics Lite3 on the Go1 joystick task (sources in docs/robots.md)."""

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from mujoco_playground._src.locomotion.go1 import go1_constants as consts

from config.hfield_config import HFieldConfig
from env.overrides import WOJTEK_VX
from robots.go1 import Go1Terrain
from robots.terrain import PDGains, arena_scene

MODEL_DIR = (
    Path(__file__).resolve().parents[2]
    / "assets/deep_robotics_model/Lite3/mjcf"
)
FEET_ONLY = "lite3_feetonly.xml"
FULL_MODEL = "lite3_full_collision.xml"
HOME_POSE = " ".join(["0 -0.65 1.3"] * 4)
EFFORT_LIMIT = {"HipX": 24, "HipY": 24, "Knee": 36}
GAINS = PDGains(kp=100.0, kd=2.5, damping=0.0)


def element(root: ET.Element, path: str) -> ET.Element:
    node = root.find(path)
    if node is None:
        raise ValueError(f"pinned Lite3 MJCF is missing {path}")
    return node


def joystick_model(xml: str) -> ET.Element:
    root = ET.fromstring(xml)
    world = element(root, "worldbody")
    world.remove(element(world, "geom[@name='floor']"))
    root.remove(element(root, "contact"))
    root.remove(element(root, "sensor"))
    element(world, "body[@name='TORSO']").set("name", "trunk")
    element(world, ".//site[@name='imu_site']").set("name", "imu")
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
    for leg, foot in zip(
        ("FL", "FR", "HL", "HR"), ("FL", "FR", "RL", "RR"), strict=True
    ):
        body = element(world, f".//body[@name='{leg}_FOOT']")
        sphere = element(body, "geom[@class='collision'][@type='sphere']")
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
    for motor in root.findall("actuator/motor"):
        joint = element(world, f".//joint[@name='{motor.attrib['joint']}']")
        motor.tag = "position"
        _, joint_type, _ = joint.attrib["name"].split("_")
        limit = EFFORT_LIMIT[joint_type]
        motor.set("forcerange", f"{-limit} {limit}")
        motor.set("ctrlrange", joint.attrib["range"])
    ET.SubElement(
        root,
        "option",
        integrator="Euler",
        iterations="1",
        ls_iterations="5",
    )
    return root


class Lite3Terrain(Go1Terrain):
    STANDING_HEIGHT = 0.338
    SCALE = 3.4
    # Go1 joystick forward limit, using the same duration rule as Spot.
    EPISODE_SCALE = round(WOJTEK_VX[1] * SCALE / 1.5, 1)
    FULL_COLLISION = (FEET_ONLY, FULL_MODEL)

    @staticmethod
    def default_config() -> Any:
        config = Go1Terrain.default_config()
        config.sim_dt = 0.001
        return config

    @classmethod
    def scene_xml(cls, config: HFieldConfig) -> str:
        return arena_scene(
            "lite3",
            FEET_ONLY,
            config,
            sensors="",
            spawn_z=0.375,
            home_pose=HOME_POSE,
        )

    @classmethod
    def assets(cls) -> dict[str, bytes]:
        model = MODEL_DIR / "Lite3.xml"
        if not model.is_file():
            raise FileNotFoundError(
                "Lite3 assets missing: run 'just fetch-lite3'"
            )
        assets = {
            p.name: p.read_bytes() for p in (MODEL_DIR / "meshes").glob("*.STL")
        }
        robot = joystick_model(model.read_text())
        assets[FULL_MODEL] = ET.tostring(robot)
        for body in robot.iter("body"):
            for geom in body.findall("geom[@class='collision'][@type='mesh']"):
                body.remove(geom)
        assets[FEET_ONLY] = ET.tostring(robot)
        return assets

    def _build_env(self, config: Any, hfield: HFieldConfig) -> None:
        self._build_position_model(
            config, hfield, GAINS, tuple(consts.FEET_SITES)
        )
