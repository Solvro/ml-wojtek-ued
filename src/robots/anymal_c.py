"""ANYmal C on the Go1 joystick task, using Menagerie's MJX plant."""

import xml.etree.ElementTree as ET
from typing import Any

from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.go1 import go1_constants as consts

from config.hfield_config import HFieldConfig
from robots.go1 import Go1Terrain, joystick_foot, joystick_sensors
from robots.terrain import PDGains, arena_scene, episode_scale, leg_length_scale

FEET_ONLY = "anymal_c_feetonly.xml"
FULL_MODEL = "anymal_c_full_collision.xml"
# Menagerie's standing keyframe in LF, RF, LH, RH order.
HOME_POSE = " ".join(
    ["0 0.5235987755982988 -0.7853981"] * 2
    + ["0 -0.5235987755982988 0.7853981"] * 2
)
GAINS = PDGains(kp=200.0, damping=0.0)
# Rounded critical damping of each isolated hinge at the standing pose.
VELOCITY_GAINS = {"HAA": 15, "HFE": 15, "KFE": 4}


def element(root: ET.Element, path: str) -> ET.Element:
    node = root.find(path)
    if node is None:
        raise ValueError(f"pinned ANYmal C MJCF is missing {path}")
    return node


def joystick_model(xml: bytes) -> ET.Element:
    root = ET.fromstring(xml)
    option = element(root, "option")
    option.set("iterations", "4")
    option.set("ls_iterations", "8")
    root.remove(element(root, "keyframe"))
    root.remove(element(root, "contact"))
    trunk = element(root, "./worldbody/body[@name='base']")
    trunk.set("name", "trunk")
    ET.SubElement(trunk, "site", name="imu")
    sensors = joystick_sensors(root)
    for leg, foot in zip(
        ("LF", "RF", "LH", "RH"), ("FL", "FR", "RL", "RR"), strict=True
    ):
        shank = element(trunk, f".//body[@name='{leg}_SHANK']")
        sphere = element(shank, "geom[@class='foot']")
        sphere.set("priority", "0")
        sphere.set("contype", "0")
        sphere.set("conaffinity", "1")
        joystick_foot(sensors, shank, sphere, foot)
    for actuator in root.findall("./actuator/position"):
        joint = element(trunk, f".//joint[@name='{actuator.attrib['joint']}']")
        axis = joint.attrib["name"].rsplit("_", 1)[1]
        actuator.set("kv", str(VELOCITY_GAINS[axis]))
        actuator.set("ctrlrange", joint.attrib["range"])
    return root


def add_link_collisions(robot: ET.Element, full_xml: bytes) -> None:
    """Restore the native link collision primitives on the MJX bodies."""
    full = ET.fromstring(full_xml)
    for body in robot.iter("body"):
        name = body.attrib["name"]
        source_name = "base" if name == "trunk" else name
        source = element(full, f".//body[@name='{source_name}']")
        for i, geom in enumerate(source.findall("geom[@class='collision']")):
            geom.set("name", f"{name}_collision_{i}")
            # Native collision geoms inherit cylinder, MJX inherits capsule.
            geom.set("type", geom.get("type", "cylinder"))
            geom.set("contype", "0")
            geom.set("conaffinity", "1")
            body.append(geom)


class AnymalCTerrain(Go1Terrain):
    STANDING_HEIGHT = 0.550
    LEG_LENGTH = 0.660
    SCALE = leg_length_scale(LEG_LENGTH)
    EPISODE_SCALE = episode_scale(SCALE, top_vx=1.5)
    FULL_COLLISION = (FEET_ONLY, FULL_MODEL)

    @staticmethod
    def default_config() -> Any:
        config = Go1Terrain.default_config()
        config.sim_dt = 0.002
        return config

    @classmethod
    def scene_xml(cls, config: HFieldConfig) -> str:
        return arena_scene(
            "anymal_c",
            FEET_ONLY,
            config,
            sensors="",
            spawn_z=0.56,
            home_pose=HOME_POSE,
        )

    @classmethod
    def assets(cls) -> dict[str, bytes]:
        path = mjx_env.MENAGERIE_PATH / "anybotics_anymal_c"
        assets: dict[str, bytes] = {}
        mjx_env.update_assets(assets, path / "assets")
        robot = joystick_model((path / "anymal_c_mjx.xml").read_bytes())
        assets[FEET_ONLY] = ET.tostring(robot)
        add_link_collisions(robot, (path / "anymal_c.xml").read_bytes())
        assets[FULL_MODEL] = ET.tostring(robot)
        return assets

    def _build_env(self, config: Any, hfield: HFieldConfig) -> None:
        self._build_position_model(
            config, hfield, GAINS, tuple(consts.FEET_SITES)
        )
