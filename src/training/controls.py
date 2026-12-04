"""Diagnostic controls of Terrain-CL: its lanes (a fixed column each, run
at a row in 0..TOP_ROW), with every iteration's rows taken from a donor
run's curriculum trace or a time schedule, never from the student's
results."""

from collections.abc import Callable
from pathlib import Path

import numpy as np

from config.schema import Curriculum, TrainConfig
from hfield.level_space import LevelSpace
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

# (iteration, rng) -> each lane's row
RowRule = Callable[[int, np.random.Generator], np.ndarray]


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


def row_rule(cfg: TrainConfig, donor: CurriculumTrace | None) -> RowRule:
    curriculum, lanes = cfg.mode.curriculum, cfg.num_lanes
    if curriculum == Curriculum.cl_scheduled:
        start, end = cfg.mode.schedule_start, cfg.mode.schedule_end
        # the fraction of `num_timesteps` done before an iteration
        per_iteration = iteration_steps(cfg) / cfg.num_timesteps

        def scheduled(it: int, rng: np.random.Generator) -> np.ndarray:
            d = scheduled_difficulty(start, end, it * per_iteration)
            return scheduled_rows(d, lanes, rng)

        return scheduled
    rows = None if donor is None else donor.rows
    if rows is None:
        raise ValueError(f"mode.curriculum={curriculum} needs donor rows")
    if curriculum == Curriculum.cl_yoked:
        return lambda it, _: np.array(rows[it])
    if curriculum == Curriculum.cl_matched:
        return lambda it, rng: rng.permutation(rows[it])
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
        donor: CurriculumTrace | None,
    ) -> None:
        self.space = space
        self.columns: np.ndarray | None = None
        if donor is None:
            self.columns = space.uniform(rng, cfg.num_lanes)
        elif donor.columns is not None:
            self.columns = np.array(donor.columns)
        yoked = cfg.mode.curriculum == Curriculum.cl_yoked
        # Yoked runs the donor's levels as stored, rows or not
        self.replayed = donor.levels if yoked and donor else None
        self.rule: RowRule | None = None
        if not (yoked and donor and donor.rows is None):
            self.rule = row_rule(cfg, donor)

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


def load_donor(cfg: TrainConfig, space: LevelSpace) -> CurriculumTrace | None:
    """The donor trace a control replays, checked against this run; None
    for every other curriculum."""
    if cfg.mode.curriculum not in DONOR:
        return None
    path = Path(str(cfg.mode.donor))
    if not path.is_file():
        raise FileNotFoundError(
            f"mode.donor={path} does not exist: train the donor with "
            "checkpoint_dir set (and curriculum_trace=true), then pass its "
            "<checkpoint_dir>/<run>.curriculum.npz"
        )
    donor = load_trace(path)
    check_donor(cfg, space, donor, path)
    return donor


def check_donor(
    cfg: TrainConfig, space: LevelSpace, donor: CurriculumTrace, path: Path
) -> None:
    config, curriculum = donor.config, cfg.mode.curriculum
    _, lanes, *shape = donor.levels.shape
    # field -> (donor's, this run's)
    pairs = {
        "robot.name": (
            config.get("robot", {}).get("name"),
            str(cfg.robot.name),
        ),
        "level_space.kind": (
            config.get("level_space", {}).get("kind"),
            str(cfg.level_space.kind),
        ),
        "level shape": (tuple(shape), tuple(space.shape)),
        "num_lanes": (lanes, cfg.num_lanes),
    }
    clashes = [
        f"{name} {theirs!r} vs {ours!r}"
        for name, (theirs, ours) in pairs.items()
        if theirs != ours
    ]
    if clashes:
        raise ValueError(
            f"mode.donor={path} does not match this run (donor vs run: "
            f"{'; '.join(clashes)}): pick a donor trained with this run's "
            "robot, level_space and num_lanes"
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
