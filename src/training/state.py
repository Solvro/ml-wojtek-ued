"""Full, trusted training checkpoints at completed iteration boundaries."""

import math
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from config.schema import PAIRED, TrainConfig, as_dict
from training.atomic import atomic_file
from training.budget import iteration_steps
from training.buffer import LevelBuffer
from training.context import Streams, TrainContext
from training.controls import ControlState, DonorReference
from training.student import StudentState
from training.summary import SummaryWindow
from training.trace import TraceRecorder


def state_schedule(cfg: TrainConfig) -> set[int]:
    """Completed iteration counts that first reach each budget fraction."""
    if any(not 0 < f <= 1 for f in cfg.state_fractions):
        raise ValueError("state_fractions must lie in (0, 1]")
    return {
        math.ceil(f * cfg.num_timesteps / iteration_steps(cfg))
        for f in cfg.state_fractions
        if cfg.checkpoint_dir
    }


def state_directory(cfg: TrainConfig) -> Path:
    assert cfg.checkpoint_dir is not None
    return Path(cfg.checkpoint_dir) / f"{cfg.name}.states" / uuid4().hex


@dataclass
class Counters:
    iteration: int = 0  # next iteration to execute
    env_steps: int = 0
    sim_steps: int = 0
    student_train_steps: int = 0

    def add(self, cfg: TrainConfig, replay: int) -> None:
        steps = iteration_steps(cfg)
        self.iteration += 1
        self.env_steps += steps
        self.sim_steps += (2 if cfg.mode.curriculum in PAIRED else 1) * steps
        self.student_train_steps += replay * steps


@dataclass
class CurriculumState:
    buffer: LevelBuffer
    children: np.ndarray
    child_parent_ids: np.ndarray
    terrain: tuple[np.ndarray, np.ndarray] | None
    control: ControlState | DonorReference | None
    adversary: bytes | None

    @classmethod
    def capture(
        cls, ctx: TrainContext, buffer: LevelBuffer
    ) -> "CurriculumState":
        return cls(
            buffer,
            ctx.children,
            ctx.child_parent_ids,
            ctx.terrain.state() if ctx.terrain else None,
            ctx.control.state if ctx.control else None,
            ctx.adversary.state() if ctx.adversary else None,
        )

    def restore(self, ctx: TrainContext) -> None:
        ctx.children, ctx.child_parent_ids = (
            self.children,
            self.child_parent_ids,
        )
        if self.terrain is not None and ctx.terrain is not None:
            ctx.terrain.restore(self.terrain)
        if self.adversary is not None and ctx.adversary is not None:
            ctx.adversary.restore(self.adversary)


# These fields describe outputs and tracking. Changing one does not change
# the student's trajectory.
OUTPUT = {
    "name",
    "project",
    "entity",
    "tags",
    "checkpoint_dir",
    "num_snapshots",
    "state_fractions",
    "resume",
    "export_dir",
    "curriculum_trace",
}


def is_fork(parent: dict[str, Any], cfg: TrainConfig) -> bool:
    current = as_dict(cfg)
    for field in (
        "robot",
        "network",
        "arena",
        "num_lanes",
        "envs_per_lane",
        "level_steps",
    ):
        if current[field] != parent[field]:
            raise ValueError(
                f"resume: incompatible {field}: "
                f"{parent[field]} -> {current[field]}"
            )
    if current["level_space"]["kind"] != parent["level_space"]["kind"]:
        raise ValueError("resume: incompatible level_space.kind")
    if (
        cfg.mode.curriculum in PAIRED
        and parent["mode"]["curriculum"] not in PAIRED
    ):
        raise ValueError(
            "resume: single-student state has no PAIRED antagonist"
        )
    return any(
        parent.get(k) != v for k, v in current.items() if k not in OUTPUT
    )


@dataclass
class TrainingState:
    config: dict[str, Any]
    student: StudentState
    antagonist: StudentState | None
    streams: Streams
    curriculum: CurriculumState
    counters: Counters
    elapsed: float
    window: SummaryWindow
    trace: TraceRecorder | None
    checkpoint_parent: Path

    @classmethod
    def read(cls, cfg: TrainConfig) -> "TrainingState":
        with Path(str(cfg.resume)).open("rb") as file:
            state = pickle.load(file)
        if not isinstance(state, cls):
            raise TypeError(f"resume={cfg.resume} is not a full training state")
        if cfg.curriculum_trace and cfg.checkpoint_dir and state.trace is None:
            raise ValueError("resume: state has no curriculum trace prefix")
        if state.counters.env_steps >= cfg.num_timesteps and is_fork(
            state.config, cfg
        ):
            raise ValueError("resume: fork budget has no remaining iterations")
        return state

    def restore(self, ctx: TrainContext, fork: bool) -> LevelBuffer:
        ctx.student.restore(self.student)
        if ctx.antagonist is not None:
            assert self.antagonist is not None
            ctx.antagonist.restore(self.antagonist)
        if fork:
            buffer = LevelBuffer(ctx.cfg.mode.buffer_size)
            # IDs already present in the prefix stay unique across a fork.
            buffer.next_id = self.curriculum.buffer.next_id
            return buffer
        self.streams.restore(ctx.next_key, ctx.rng)
        self.curriculum.restore(ctx)
        return self.curriculum.buffer


def save_state(
    directory: Path,
    ctx: TrainContext,
    buffer: LevelBuffer,
    counters: Counters,
    elapsed: float,
    window: SummaryWindow,
    trace: TraceRecorder | None,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    state = TrainingState(
        as_dict(ctx.cfg),
        ctx.student.state(),
        ctx.antagonist.state() if ctx.antagonist else None,
        Streams.capture(ctx.next_key, ctx.rng),
        CurriculumState.capture(ctx, buffer),
        counters,
        elapsed,
        window,
        trace,
        directory.parent.parent.resolve(),
    )
    path = directory / f"iteration-{counters.iteration:08d}.state"
    with atomic_file(path) as file:
        pickle.dump(state, file, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Training state: {path}", flush=True)
