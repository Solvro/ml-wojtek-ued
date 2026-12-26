"""Full, trusted training checkpoints at completed iteration boundaries."""

import json
import logging
import math
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from config.schema import PAIRED, TrainConfig, as_dict
from training.archive import Archive
from training.atomic import atomic_file
from training.budget import iteration_steps
from training.buffer import LevelBuffer
from training.context import Streams, TrainContext
from training.controls import ControlState, DonorReference
from training.ncc import Ascent
from training.novelty import CoverageState
from training.path import PathHeads
from training.restart import check_request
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


def mode_buffer(cfg: TrainConfig) -> LevelBuffer:
    """An empty level buffer with the run's replay settings."""
    mode = cfg.mode
    teacher = (
        Ascent(mode.ncc_lr, mode.ncc_entropy_coef, mode.ncc_floor)
        if mode.ncc_lr
        else None
    )
    return LevelBuffer(
        mode.buffer_size,
        temperature=mode.replay_temperature,
        staleness=mode.replay_staleness,
        novelty_coef=mode.novelty_coef,
        colearn_coef=mode.colearn_coef,
        teacher=teacher,
    )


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
    # None also in a state saved before CENIE
    coverage: CoverageState | None = None
    # TRACED's transition model; None also in a state saved before TRACED
    transition: bytes | None = None
    # DORAEMON's Beta and whether its success rate reached the bound once;
    # None also in a state saved before DORAEMON
    doraemon: tuple[np.ndarray, np.ndarray, bool] | None = None
    # PATH's path heads; None also in a state saved before PATH
    path: PathHeads | None = None
    # RSDR's mixture and its update state; None also in a state saved
    # before RSDR
    rsdr: dict[str, np.ndarray] | None = None
    # QD's archive; None also in a state saved before QD
    qd: Archive | None = None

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
            ctx.coverage.state() if ctx.coverage else None,
            ctx.transition.state() if ctx.transition else None,
            ctx.doraemon.state() if ctx.doraemon else None,
            ctx.path,
            ctx.rsdr.state() if ctx.rsdr else None,
            ctx.qd,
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
        if self.coverage is not None and ctx.coverage is not None:
            ctx.coverage.restore(self.coverage)
        if self.transition is not None and ctx.transition is not None:
            ctx.transition.restore(self.transition)
        if self.doraemon is not None and ctx.doraemon is not None:
            ctx.doraemon.restore(self.doraemon)
        if self.rsdr is not None and ctx.rsdr is not None:
            ctx.rsdr.restore(self.rsdr)
        self.restore_whole(ctx)

    def restore_whole(self, ctx: TrainContext) -> None:
        """PATH's heads and QD's archive, kept as they were saved."""
        for name in ("path", "qd"):
            if (
                getattr(self, name) is not None
                and getattr(ctx, name) is not None
            ):
                setattr(ctx, name, getattr(self, name))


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
    commit: str | None = None
    git_dirty: bool | None = None

    @classmethod
    def read(cls, cfg: TrainConfig) -> "TrainingState":
        if cfg.resume is not None and cfg.fork_from is not None:
            raise ValueError("specify only one of resume and fork_from")
        option = "fork_from" if cfg.fork_from is not None else "resume"
        path = Path(str(cfg.fork_from if option == "fork_from" else cfg.resume))
        try:
            with path.open("rb") as file:
                state = pickle.load(file)
        except Exception as error:
            raise ValueError(
                f"{option}={path}: cannot read training state: {error}"
            ) from error
        if not isinstance(state, cls):
            raise TypeError(f"{option}={path} is not a full training state")
        if state.trace is not None:
            provenance = json.loads(state.trace.meta).get("provenance", {})
            state.commit = state.commit or provenance.get("git_commit")
            if state.git_dirty is None:
                state.git_dirty = provenance.get("git_dirty")
        check_request(state.config, cfg)
        if cfg.curriculum_trace and cfg.checkpoint_dir and state.trace is None:
            raise ValueError(
                f"{option}={path}: state has no curriculum trace prefix"
            )
        if cfg.fork_from is not None:
            state.check_fork_destination(cfg)
        return state

    def check_fork_destination(self, cfg: TrainConfig) -> None:
        if self.counters.env_steps >= cfg.num_timesteps:
            raise ValueError(
                f"fork_from={cfg.fork_from}: no remaining iterations"
            )
        if cfg.checkpoint_dir:
            name = Path(self.config["name"]).name
            original = self.checkpoint_parent / f"{name}.pkl"
            target = Path(cfg.checkpoint_dir) / f"{cfg.name}.pkl"
            if target.resolve() == original.resolve():
                raise ValueError(
                    f"fork_from={cfg.fork_from}: would overwrite {original}"
                )

    def check_commit(
        self, cfg: TrainConfig, current: str | None, dirty: bool | None
    ) -> None:
        different = self.commit and current and current != self.commit
        if cfg.resume and (different or self.git_dirty or dirty):
            logging.getLogger(__name__).warning(
                "resume=%s was written by %s (git_dirty=%s), running %s "
                "(git_dirty=%s). Equality with the uninterrupted run "
                "is not guaranteed.",
                cfg.resume,
                self.commit,
                self.git_dirty,
                current,
                dirty,
            )

    def restore(
        self, ctx: TrainContext, replace_curriculum: bool
    ) -> LevelBuffer:
        ctx.student.restore(self.student)
        if ctx.antagonist is not None:
            assert self.antagonist is not None
            ctx.antagonist.restore(self.antagonist)
        if replace_curriculum:
            buffer = mode_buffer(ctx.cfg)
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
    provenance: dict[str, Any],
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
        provenance["git_commit"],
        provenance["git_dirty"],
    )
    path = directory / f"iteration-{counters.iteration:08d}.state"
    with atomic_file(path) as file:
        pickle.dump(state, file, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Training state: {path}", flush=True)
