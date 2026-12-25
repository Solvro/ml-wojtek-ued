"""`robot.kp` / `kd` / `damping` / `scale` reach the model, the arena and
the success threshold; null keeps each robot's own values."""

from collections.abc import Callable
from typing import Any

import mujoco
import numpy as np
import pytest

from config.hfield_config import HFieldConfig
from config.schema import Backend, Robot
from env.factory import make_env
from robots.registry import TERRAIN_ROBOTS
from robots.scale import (
    ROBOT_SCALE,
    default_robot,
    hfield_config,
    level_steps,
    min_travel,
    pd_gains,
    robot_scale,
)
from robots.terrain import REFERENCE_STANCE_FRACTION, WOJTEK_HEIGHT

Compose = Callable[..., Any]
ARENA = HFieldConfig(
    patch_radius=1.5,
    amplitude=0.3,
    pad_radius=0.55,
    pad_taper=0.2,
    tiles=2,
    reach=2.0,
)


def actuators(model: Any) -> tuple[np.ndarray, ...]:
    return (
        np.asarray(model.actuator_gainprm[:, 0]),
        np.asarray(model.actuator_biasprm[:, 1]),
        np.asarray(model.actuator_biasprm[:, 2]),
        np.asarray(model.dof_damping[6:]),
    )


def env_base(robot: Any) -> Any:
    config = hfield_config(robot, ARENA)
    env = make_env(robot, Backend.jax, config, num_envs=1, train=False)
    return env._env.unwrapped


@pytest.mark.parametrize("robot", list(TERRAIN_ROBOTS))
def test_robot_defaults_are_null(compose_cfg: Compose, robot: str) -> None:
    cfg = compose_cfg("train", "mode=dr", "name=t", f"robot={robot}")
    assert (cfg.robot.kp, cfg.robot.kd, cfg.robot.damping) == (None,) * 3
    assert cfg.robot.scale is None
    assert robot_scale(cfg.robot) == TERRAIN_ROBOTS[robot].SCALE


@pytest.mark.parametrize(
    "robot", ["go2", "lite3", "anymal_c", "a1", "b2", "a2"]
)
def test_gain_overrides_reach_mj_and_mjx_models(
    compose_cfg: Compose, robot: str
) -> None:
    cfg = compose_cfg(
        "eval",
        "checkpoint=c.pkl",
        "name=t",
        "out_dir=o",
        f"robot={robot}",
        "robot.kp=70",
        "robot.kd=0.8",
        "robot.damping=1.5",
    )
    base = env_base(cfg.robot)
    for model in (base.mj_model, base.mjx_model):
        kp, bias_kp, bias_kd, damping = actuators(model)
        np.testing.assert_allclose(kp, 70.0)
        np.testing.assert_allclose(bias_kp, -70.0)
        np.testing.assert_allclose(bias_kd, -0.8)
        np.testing.assert_allclose(damping, 1.5)


def test_one_gain_override_keeps_the_others(compose_cfg: Compose) -> None:
    cfg = compose_cfg("train", "mode=dr", "name=t", "robot=barkour")
    own = actuators(env_base(cfg.robot).mjx_model)
    cfg.robot.kp = 70.0
    kp, bias_kp, bias_kd, damping = actuators(env_base(cfg.robot).mjx_model)
    np.testing.assert_allclose(kp, 70.0)
    np.testing.assert_allclose(bias_kp, -70.0)
    np.testing.assert_array_equal(bias_kd, own[2])
    np.testing.assert_array_equal(damping, own[3])


# (kp, kv, joint damping) each robot compiles to with no robot.* override
OWN_GAINS = {
    "anymal_c": (200.0, np.tile([15.0, 15.0, 4.0], 4), 0.0),
    "a2": tuple(
        np.tile(v, 4)
        for v in ([100.0, 100.0, 150.0], [4.0, 4.0, 6.0], [0.2, 0.2, 1.0])
    ),
    "b2": (400.0, 8.0, 1.0),
    "a1": (35.0, 0.5, 0.01),
    "lite3": (100.0, 2.5, 0.0),
    "go1": (35.0, 0.0, 0.5),
    "go2": (100.0, 0.707, 2.828),
    "barkour": (50.0, 0.5, 0.024),
    "spot": (300.0, 20.0, 1.0),
}


@pytest.mark.parametrize("robot", list(OWN_GAINS))
def test_null_gains_compile_the_robots_own_gains(robot: str) -> None:
    kp_own, kd_own, damping_own = OWN_GAINS[robot]
    base = env_base(default_robot(Robot(robot)))
    for model in (base.mj_model, base.mjx_model):
        kp, bias_kp, bias_kd, damping = actuators(model)
        np.testing.assert_allclose(kp, kp_own, rtol=1e-6)
        np.testing.assert_allclose(bias_kp, -kp_own, rtol=1e-6)
        np.testing.assert_allclose(bias_kd, -kd_own, rtol=1e-6)
        np.testing.assert_allclose(damping, damping_own, rtol=1e-6)


@pytest.mark.parametrize(
    ("robot", "scale", "steps"),
    [
        ("wojtek", 1.0, 300),
        ("go1", 2.5, 300),
        ("go2", 2.7, 300),
        ("barkour", 2.5, 300),
        ("spot", 4.3, 780),
        ("lite3", 2.5, 300),
        ("anymal_c", 3.9, 480),
        ("a1", 2.5, 300),
        ("b2", 4.3, 540),
        ("a2", 3.4, 420),
    ],
)
def test_own_scale_threshold_and_level_length(
    robot: str, scale: float, steps: int
) -> None:
    own = default_robot(Robot(robot))
    assert robot_scale(own) == pytest.approx(scale)
    assert min_travel(own, 1.0) == pytest.approx(scale)
    assert level_steps(own, 300) == steps


def test_scale_override_keeps_the_level_length(compose_cfg: Compose) -> None:
    cfg = compose_cfg("train", "mode=dr", "name=t", "robot=spot")
    cfg.robot.scale = 2.0
    assert level_steps(cfg.robot, cfg.level_steps) == 780


def test_scale_override_reaches_arena_threshold_and_scan(
    compose_cfg: Compose,
) -> None:
    cfg = compose_cfg(
        "eval",
        "checkpoint=c.pkl",
        "name=t",
        "out_dir=o",
        "robot=go2",
        "robot.scale=1.5",
    )
    config = hfield_config(cfg.robot, ARENA)
    assert config.patch_radius == pytest.approx(1.5 * 1.5)
    assert config.amplitude == pytest.approx(0.3 * 1.5)
    assert config.reach == pytest.approx(2.0 * 1.5)
    assert min_travel(cfg.robot, cfg.min_travel) == pytest.approx(1.5)
    base = env_base(cfg.robot)
    own = env_base(default_robot(Robot.go2))
    assert base.scale == 1.5 and own.scale == ROBOT_SCALE["go2"]
    np.testing.assert_allclose(
        np.asarray(base._scan_grid),
        np.asarray(own._scan_grid) * 1.5 / ROBOT_SCALE["go2"],
    )


def test_scale_override_reaches_travel_bounds(compose_cfg: Compose) -> None:
    small = compose_cfg("train", "mode=dr", "name=t", "robot=go2")
    small.robot.scale = ROBOT_SCALE["go2"] / 2
    config = hfield_config(small.robot, ARENA)
    env = make_env(small.robot, Backend.jax, config, num_envs=1, train=True)
    own = default_robot(Robot.go2)
    own_env = make_env(
        own, Backend.jax, hfield_config(own, ARENA), num_envs=1, train=True
    )
    assert env.travel.sensing == pytest.approx(own_env.travel.sensing / 2)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("kp", 10.0),
        ("kd", 1.0),
        ("damping", 1.0),
        ("scale", 2.0),
        ("terrain_reward", True),
        ("actor_scan", True),
    ],
)
def test_wojtek_refuses_playground_overrides(
    compose_cfg: Compose, field: str, value: float
) -> None:
    cfg = compose_cfg("train", "mode=dr", "name=t", f"robot.{field}={value}")
    with pytest.raises(ValueError, match=f"robot.{field}|robot.kp/kd/damping"):
        config = hfield_config(cfg.robot, ARENA)
        make_env(cfg.robot, Backend.jax, config, num_envs=1, train=False)


def test_scale_must_be_positive(compose_cfg: Compose) -> None:
    cfg = compose_cfg("train", "mode=dr", "name=t", "robot=go1")
    cfg.robot.scale = 0.0
    with pytest.raises(ValueError, match="must be > 0"):
        robot_scale(cfg.robot)


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("kp", 0.0, "robot.kp=0.0 must be > 0"),
        ("kd", -0.1, "robot.kd=-0.1 must be >= 0"),
        ("damping", -1.0, "robot.damping=-1.0 must be >= 0"),
    ],
)
def test_gains_must_be_physical(
    compose_cfg: Compose, field: str, value: float, match: str
) -> None:
    cfg = compose_cfg("train", "mode=dr", "name=t", "robot=go2")
    setattr(cfg.robot, field, value)
    with pytest.raises(ValueError, match=match):
        pd_gains(cfg.robot)


def test_zero_kd_and_damping_are_allowed(compose_cfg: Compose) -> None:
    cfg = compose_cfg("train", "mode=dr", "name=t", "robot=go2")
    cfg.robot.kd = 0.0
    cfg.robot.damping = 0.0
    gains = pd_gains(cfg.robot)
    assert (gains.kd, gains.damping) == (0.0, 0.0)


@pytest.mark.parametrize("robot", list(Robot))
def test_default_level_contains_whole_ppo_unrolls(
    compose_cfg: Compose, robot: Robot
) -> None:
    cfg = compose_cfg("train", "mode=dr", "name=t", f"robot={robot.value}")
    assert level_steps(cfg.robot, cfg.level_steps) % cfg.ppo.unroll_length == 0


@pytest.mark.parametrize("name", list(TERRAIN_ROBOTS))
def test_leg_length_matches_each_compiled_leg(name: str) -> None:
    robot = TERRAIN_ROBOTS[name]
    model = robot(ARENA).mj_model
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    feet = np.flatnonzero(
        (model.geom_bodyid != 0)
        & ((model.geom_contype | model.geom_conaffinity) != 0)
    )
    assert len(feet) == 4
    for foot in feet:
        assert model.geom_type[foot] == mujoco.mjtGeom.mjGEOM_SPHERE
        body = model.geom_bodyid[foot]
        hinges = []
        while body:
            hinges.extend(
                np.flatnonzero(
                    (model.jnt_bodyid == body)
                    & (model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
                )
            )
            body = model.body_parentid[body]
        knee, hip_pitch, _ = hinges
        thigh = np.linalg.norm(data.xanchor[hip_pitch] - data.xanchor[knee])
        shank = np.linalg.norm(data.xanchor[knee] - data.geom_xpos[foot])
        assert thigh + shank + model.geom_size[foot, 0] == pytest.approx(
            robot.LEG_LENGTH, abs=0.0005
        )


def test_stance_fraction_matches_paper_robots() -> None:
    paper = [TERRAIN_ROBOTS[r] for r in ("go1", "go2", "barkour", "spot")]
    mean = np.mean([r.STANDING_HEIGHT / r.LEG_LENGTH for r in paper])
    assert round(mean, 2) == REFERENCE_STANCE_FRACTION == 0.59


@pytest.mark.parametrize("name", ["a1", "lite3", "anymal_c", "b2", "a2"])
def test_default_scale_uses_leg_length(name: str) -> None:
    robot = TERRAIN_ROBOTS[name]
    assert robot.SCALE == round(robot.LEG_LENGTH * 0.59 / WOJTEK_HEIGHT, 1)
