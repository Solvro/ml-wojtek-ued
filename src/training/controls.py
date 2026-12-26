"""Diagnostic controls of Terrain-CL: its lanes (a fixed column each, run
at a row in 0..TOP_ROW), with every iteration's rows taken from a donor
run's curriculum trace or a time schedule, never from the student's
results."""

import hashlib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from config.schema import Curriculum, Robot, RobotConfig, TrainConfig, as_dict
from hfield.level_space import LevelSpace
from robots.scale import level_steps, robot_scale
from training.budget import iteration_steps, run_iterations
from training.terrain_cl import TOP_ROW
from training.trace import CurriculumTrace, load_trace

CONTROLS = (
    Curriculum.cl_yoked,
    Curriculum.cl_matched,
    Curriculum.cl_static,
    Curriculum.cl_scheduled,
)
# controls that replay or resample a donor run's trace
DONOR = (Curriculum.cl_yoked, Curriculum.cl_matched, Curriculum.cl_static)
# donor controls that resample the donor's rows
ROW_DONOR = (Curriculum.cl_matched, Curriculum.cl_static)

# (iteration, rng) -> each lane's row, [L]; T = iterations, L = lanes
RowRule = Callable[[int, np.random.Generator], NDArray[np.integer]]


def row_histogram(rows: np.ndarray) -> np.ndarray:
    """q(r) = mean over iterations of the fraction of lanes on row r."""
    counts = [np.bincount(r, minlength=TOP_ROW + 1) for r in rows]
    return (np.stack(counts) / rows.shape[1]).mean(axis=0)


def static_rows(
    histogram: np.ndarray, lanes: int, rng: np.random.Generator
) -> np.ndarray:
    return rng.choice(TOP_ROW + 1, lanes, p=histogram)


def scheduled_difficulty(start: float, end: float, progress: float) -> float:
    return start + (end - start) * progress


def scheduled_rows(
    difficulty: float, lanes: int, rng: np.random.Generator
) -> np.ndarray:
    """`TOP_ROW * difficulty` stochastically rounded to a neighbouring row
    per lane: the expected row is `TOP_ROW * difficulty`."""
    target = TOP_ROW * difficulty
    low = np.floor(target)
    return (low + (rng.random(lanes) < target - low)).astype(int)


def held_permutation(
    seed: int, block: int, lanes: int
) -> NDArray[np.int64]:  # [L]
    """The lane permutation of a block of iterations: a function of the
    run's seed and the block alone, so a restart draws the same one. The
    spawn key keeps it off the trainer's `default_rng(seed)` stream."""
    sequence = np.random.SeedSequence(seed, spawn_key=(block,))
    return np.random.default_rng(sequence).permutation(lanes)


def matched_rule(
    cfg: TrainConfig,
    rows: NDArray[np.integer],  # [T, L]
) -> RowRule:
    """The donor's rows of each iteration under a lane permutation redrawn
    every `mode.shuffle_every` iterations (0: one for the whole run)."""
    seed, every = cfg.seed, cfg.mode.shuffle_every
    if every == 1:
        return lambda it, rng: rng.permutation(rows[it])

    def held(it: int, _: np.random.Generator) -> NDArray[np.integer]:  # [L]
        block = it // every if every else 0
        return rows[it][held_permutation(seed, block, rows.shape[1])]

    return held


class ControlState(NamedTuple):
    columns: np.ndarray | None
    levels: np.ndarray | None
    replay: np.ndarray | None
    rows: np.ndarray | None


class DonorReference(NamedTuple):
    path: Path
    sha256: str


def row_rule(
    cfg: TrainConfig,
    rows: NDArray[np.integer] | None,  # [T, L]
) -> RowRule:
    curriculum, lanes = cfg.mode.curriculum, cfg.num_lanes
    if curriculum == Curriculum.cl_scheduled:
        start, end = cfg.mode.schedule_start, cfg.mode.schedule_end
        # the fraction of `num_timesteps` done before an iteration
        per_iteration = iteration_steps(cfg) / cfg.num_timesteps

        def scheduled(
            it: int, rng: np.random.Generator
        ) -> NDArray[np.integer]:  # [L]
            d = scheduled_difficulty(start, end, it * per_iteration)
            return scheduled_rows(d, lanes, rng)

        return scheduled
    if rows is None:
        raise ValueError(f"mode.curriculum={curriculum} needs donor rows")
    if curriculum == Curriculum.cl_yoked:
        return lambda it, _: np.array(rows[it])
    if curriculum == Curriculum.cl_matched:
        return matched_rule(cfg, rows)
    histogram = row_histogram(rows[: run_iterations(cfg)])
    return lambda _, rng: static_rows(histogram, lanes, rng)


class ControlLanes:
    """The lanes of a control: columns (the donor's, else a uniform draw
    as `TerrainLanes` makes it) and the rule that picks their rows."""

    def __init__(
        self,
        cfg: TrainConfig,
        space: LevelSpace,
        rng: np.random.Generator,
        state: ControlState | DonorReference | None = None,
    ) -> None:
        self.space = space
        self.state: ControlState | DonorReference
        yoked = cfg.mode.curriculum == Curriculum.cl_yoked
        if isinstance(state, ControlState) and not yoked:
            inputs = state
            self.state = state
            if inputs.rows is not None and len(inputs.rows) < run_iterations(
                cfg
            ):
                raise ValueError(
                    "saved control has too few donor iterations for this budget"
                )
        else:
            reference = state if isinstance(state, DonorReference) else None
            donor, reference = read_donor(cfg, space, reference)
            columns = (
                space.uniform(rng, cfg.num_lanes)
                if donor is None
                else donor.columns
            )
            inputs = ControlState(
                columns,
                donor.levels if yoked and donor else None,
                donor.replay if yoked and donor else None,
                donor.rows if donor else None,
            )
            if isinstance(state, ControlState) and not all(
                np.array_equal(old, new)
                for old, new in zip(state, inputs, strict=True)
            ):
                raise ValueError(
                    f"mode.donor={cfg.mode.donor} differs from saved levels"
                )
            self.state = reference or inputs
        self.columns, self.replayed, self.replay, rows = inputs
        self.rule = None if yoked and rows is None else row_rule(cfg, rows)

    def trains(self, it: int) -> bool:
        """Whether the student's PPO updates on iteration `it`: always,
        except where a yoked donor did not (ACCEL/PLR explore)."""
        return self.replay is None or bool(self.replay[it])

    def iteration(
        self, it: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Iteration `it`'s levels and their rows (None: a yoked donor
        without rows)."""
        rows = None if self.rule is None else self.rule(it, rng)
        if self.replayed is not None:
            return np.array(self.replayed[it]), rows
        if self.columns is None or rows is None:
            raise ValueError("a resampled row needs the donor's columns")
        return self.space.shrink(self.columns, rows / TOP_ROW), rows


def check_controls(cfg: TrainConfig) -> None:
    """The control fields, before anything is built."""
    mode = cfg.mode
    if mode.curriculum in DONOR and not mode.donor:
        raise ValueError(
            f"mode={mode.curriculum} replays a donor run's curriculum: pass "
            "mode.donor=<checkpoint_dir>/<terrain_cl run>.curriculum.npz"
        )
    if mode.curriculum not in DONOR and mode.donor:
        raise ValueError(
            f"mode.donor is read by {', '.join(DONOR)}, not by "
            f"mode.curriculum={mode.curriculum}: drop the override"
        )
    bounds = (mode.schedule_start, mode.schedule_end)
    if not all(0.0 <= d <= 1.0 for d in bounds):
        raise ValueError(
            f"mode.schedule_start={bounds[0]}, mode.schedule_end="
            f"{bounds[1]}: difficulties lie in [0, 1] (0 = flat, 1 = the "
            "full column)"
        )
    if mode.shuffle_every < 0:
        raise ValueError(
            f"mode.shuffle_every={mode.shuffle_every} must be >= 0 (0 = one "
            "lane permutation for the whole run)"
        )
    if mode.shuffle_every != 1 and mode.curriculum != Curriculum.cl_matched:
        raise ValueError(
            f"mode.shuffle_every={mode.shuffle_every} is read by cl_matched, "
            f"not by mode.curriculum={mode.curriculum}: drop the override"
        )


def load_donor(cfg: TrainConfig, space: LevelSpace) -> CurriculumTrace | None:
    donor, _ = read_donor(cfg, space)
    return donor


def read_donor(
    cfg: TrainConfig, space: LevelSpace, saved: DonorReference | None = None
) -> tuple[CurriculumTrace | None, DonorReference | None]:
    """Load and validate a control's input. Yoked pins the donor bytes."""
    if cfg.mode.curriculum not in DONOR:
        return None, None
    path = saved.path if saved else Path(str(cfg.mode.donor)).absolute()
    if not path.is_file():
        if saved is not None:
            state = (
                f"resume={cfg.resume}"
                if cfg.resume is not None
                else f"fork_from={cfg.fork_from}"
            )
            raise FileNotFoundError(
                f"{state}: missing Yoked donor. Restore the donor at "
                f"{path} with SHA-256 {saved.sha256}"
            )
        raise FileNotFoundError(
            f"mode.donor={path} does not exist: train the donor with "
            "checkpoint_dir set (and curriculum_trace=true), then pass its "
            "<checkpoint_dir>/<run>.curriculum.npz"
        )
    reference = None
    with path.open("rb") as file:
        if cfg.mode.curriculum == Curriculum.cl_yoked:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
            reference = DonorReference(path, digest)
            if saved and digest != saved.sha256:
                raise ValueError(
                    f"mode.donor={path}: SHA-256 {digest} differs from "
                    f"saved {saved.sha256}"
                )
            file.seek(0)
        donor = load_trace(path, file)
    check_donor(cfg, space, donor, path)
    return donor, reference


def recorded_robot(config: Mapping[str, Any], path: Path) -> RobotConfig:
    """The robot a trace's run used, as far as the terrain and the level
    length depend on it."""
    robot = config.get("robot")
    if not isinstance(robot, Mapping) or robot.get("name") not in set(Robot):
        key, value = "robot", robot
        if isinstance(robot, Mapping):
            key, value = "robot.name", robot.get("name")
        raise ValueError(
            f"mode.donor={path}: its meta has {key}={value!r}, not one of "
            f"{', '.join(Robot)}: use a donor trace that train() wrote"
        )
    recorded = RobotConfig(name=Robot(robot["name"]), scale=robot.get("scale"))
    try:
        robot_scale(recorded)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"mode.donor={path}: its meta robot.scale: {error}; use a donor "
            "trace that train() wrote"
        ) from None
    return recorded


def thawed(value: Any) -> Any:
    """A trace config value as plain JSON (`trace.frozen` undone)."""
    if isinstance(value, Mapping):
        return {k: thawed(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [thawed(v) for v in value]
    return value


def donor_clashes(
    cfg: TrainConfig, space: LevelSpace, donor: CurriculumTrace, path: Path
) -> list[str]:
    """What renders a genome or sizes an iteration differently in the
    donor and this run: robot and its effective scale, level space kind and
    genome shape, the arena geometry, lanes, envs per lane, steps per
    level. Student-side settings (`ppo`, `network`, entropy, seed) may
    differ."""
    config, run = donor.config, as_dict(cfg)
    robot = recorded_robot(config, path)
    _, lanes, *shape = donor.levels.shape
    # field -> (donor's, this run's)
    pairs = {
        "robot.name": (str(robot.name), str(cfg.robot.name)),
        "robot scale": (robot_scale(robot), robot_scale(cfg.robot)),
        "level_space.kind": (
            config.get("level_space", {}).get("kind"),
            str(cfg.level_space.kind),
        ),
        "level shape": (tuple(shape), tuple(space.shape)),
        **{
            f"arena.{key}": (thawed(config.get("arena", {}).get(key)), value)
            for key, value in run["arena"].items()
        },
        "num_lanes": (lanes, cfg.num_lanes),
        "envs_per_lane": (config.get("envs_per_lane"), cfg.envs_per_lane),
        "steps per level": (
            level_steps(robot, config.get("level_steps", 0)),
            level_steps(cfg.robot, cfg.level_steps),
        ),
    }
    return [
        f"{name} {theirs!r} vs {ours!r}"
        for name, (theirs, ours) in pairs.items()
        if theirs != ours
    ]


def check_donor(
    cfg: TrainConfig, space: LevelSpace, donor: CurriculumTrace, path: Path
) -> None:
    config, curriculum = donor.config, cfg.mode.curriculum
    flags = sorted({int(v) for v in np.unique(donor.replay)} - {0, 1})
    if flags:
        raise ValueError(
            f"mode.donor={path}: field replay holds {flags}, not 0/1 train "
            "flags: use a donor trace that train() wrote"
        )
    clashes = donor_clashes(cfg, space, donor, path)
    if clashes:
        raise ValueError(
            f"mode.donor={path} does not match this run (donor vs run: "
            f"{'; '.join(clashes)}): give the control the donor's robot, "
            "level_space, arena, num_lanes, envs_per_lane and level_steps"
        )
    rows = donor.rows
    if rows is None and curriculum in ROW_DONOR:
        ran = config.get("mode", {}).get("curriculum")
        raise ValueError(
            f"mode={curriculum} resamples the donor's Terrain-CL rows; "
            f"mode.donor={path} (mode.curriculum={ran}) has none: use a "
            "terrain_cl run (or a control's trace with rows) as donor"
        )
    if rows is not None and ((rows < 0) | (rows > TOP_ROW)).any():
        raise ValueError(
            f"mode.donor={path} has rows outside 0..{TOP_ROW}: not a "
            "Terrain-CL trace"
        )
    need = run_iterations(cfg)
    if donor.iterations < need:
        raise ValueError(
            f"mode.donor={path} holds {donor.iterations} iterations; this "
            f"run executes {need} (num_timesteps={cfg.num_timesteps}, "
            f"{iteration_steps(cfg)} env steps each): lower num_timesteps "
            "or pick a donor trained at least as long"
        )
    if donor.iterations > need:
        print(
            f"mode.donor={path} holds {donor.iterations} iterations; this "
            f"run executes {need}: {curriculum} uses the donor's first "
            f"{need} only",
            flush=True,
        )
