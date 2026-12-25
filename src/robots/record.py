import dataclasses
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import OmegaConf

from config.schema import EvalConfig, Sim2SimConfig, TrainConfig
from robots.registry import TERRAIN_ROBOTS
from robots.scale import level_steps, min_travel, robot_scale


@dataclasses.dataclass(frozen=True)
class RobotRecord:
    """The robot a checkpoint was trained as, written beside it. Gains are
    read off the compiled model; None for Wojtek (wojtek_env sets them)."""

    name: str
    kp: float | list[float] | None
    kd: float | list[float] | None
    damping: float | list[float] | None
    scale: float
    min_travel_m: float
    level_steps: int
    # False in records written before the switch: those actors were blind
    actor_scan: bool = False


def record_path(checkpoint: Path) -> Path:
    return checkpoint.with_suffix(".robot.yaml")


def joint_values(values: Any) -> float | list[float]:
    values = np.asarray(values)
    return float(values[0]) if np.all(values == values[0]) else values.tolist()


def robot_record(
    cfg: TrainConfig | EvalConfig | Sim2SimConfig, base: Any
) -> RobotRecord:
    """`base`: the robot env `make_env` built for `cfg.robot`."""
    robot = cfg.robot
    kp = damping = None
    kd: float | list[float] | None = None
    if robot.name in TERRAIN_ROBOTS:
        model = base.mj_model
        kp = joint_values(model.actuator_gainprm[:, 0])
        kd = joint_values(0.0 - model.actuator_biasprm[:, 2])
        damping = joint_values(model.dof_damping[6:])
    return RobotRecord(
        str(robot.name),
        kp,
        kd,
        damping,
        scale=robot_scale(robot),
        min_travel_m=min_travel(robot, cfg.min_travel),
        level_steps=level_steps(robot, cfg.level_steps),
        actor_scan=robot.actor_scan,
    )


def write_record(checkpoint: Path, record: RobotRecord) -> None:
    OmegaConf.save(
        OmegaConf.create(dataclasses.asdict(record)), record_path(checkpoint)
    )


def read_record(checkpoint: Path) -> RobotRecord | None:
    """None when the run left no record beside its checkpoint."""
    path = record_path(checkpoint)
    if not path.is_file():
        return None
    fields: Any = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if not isinstance(fields, dict):
        raise TypeError(f"{path} is not a mapping of robot settings")
    return RobotRecord(**fields)


def same(
    a: float | str | list[float] | None, b: float | str | list[float] | None
) -> bool:
    if isinstance(a, list) or isinstance(b, list):
        return (
            isinstance(a, list)
            and isinstance(b, list)
            and len(a) == len(b)
            and all(
                math.isclose(x, y, rel_tol=1e-6)
                for x, y in zip(a, b, strict=True)
            )
        )
    if a is None or b is None or isinstance(a, str) or isinstance(b, str):
        return a == b
    return math.isclose(a, b, rel_tol=1e-6)


def check_record(checkpoint: Path, record: RobotRecord) -> None:
    """Refuses an eval whose robot differs from the checkpoint's record."""
    trained = read_record(checkpoint)
    if trained is None:
        warnings.warn(
            f"no {record_path(checkpoint)}: cannot check that "
            f"robot={record.name} and its robot.* overrides match the "
            "checkpoint's training",
            stacklevel=2,
        )
        return
    diff = {
        f: (getattr(trained, f), getattr(record, f))
        for f in (f.name for f in dataclasses.fields(RobotRecord))
        if not same(getattr(trained, f), getattr(record, f))
    }
    if diff:
        lines = ", ".join(
            f"{f} trained {t} vs now {n}" for f, (t, n) in diff.items()
        )
        raise ValueError(
            f"{checkpoint} was trained with a different robot ({lines}); "
            f"see {record_path(checkpoint)} and pass the run's robot.* "
            "overrides (ROBOT_ARGS in slurm/), min_travel and level_steps"
        )
