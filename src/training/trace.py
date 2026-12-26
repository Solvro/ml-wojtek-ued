"""A run's curriculum history, written beside its checkpoint: every
iteration's levels and lane outcomes, the rows of Terrain-CL and its
controls, Terrain-CL's moves, DORAEMON's Beta, PATH's stages, RSDR's
mixture, QD's archive cells, and the in-training eval curve."""

import dataclasses
import json
import logging
import os
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, BinaryIO

import numpy as np

from config.schema import BUFFERED, PAIRED
from hfield.level_space import PARAMS
from training.atomic import atomic_file
from training.rsdr import COMPONENTS, MIXTURE
from training.trace_segments import join_segments

if TYPE_CHECKING:
    from training.evaluate import EvalBatch

# per-lane float outputs of an iteration, as `run_iteration` returns them
LANE_KEYS = (
    "lane_success",
    "lane_travel",
    "lane_cmd_distance",
    "lane_episode_return",
    "regret",
    "score",
    "lane_roughness",
)
# Terrain-CL and its controls: the row each lane ran
ROW_KEY = "lane_row"
# Terrain-CL's moves: trace array <- `terrain_iteration` key
MOVE_KEYS = {
    "promote": "lane_promote",
    "demote": "lane_demote",
    "top_reset": "lane_top_reset",
}
# npz members every trace has; the row-based curricula's, and Terrain-CL's
# moves (only with rows): each group all or none
REQUIRED = (
    "levels",
    "replay",
    "env_steps",
    *LANE_KEYS,
    "eval_iteration",
    "eval_env_steps",
    "eval_names",
    "eval_values",
    "meta",
)
ROWS = ("columns", "rows")
MOVES = tuple(MOVE_KEYS)
LINEAGE = ("lane_level_id", "lane_parent_id", "lane_origin")
ANTAGONIST = (
    "lane_prot_mean_return",
    "lane_antag_max_return",
    "lane_antag_success",
    "lane_antag_travel",
)
FALLS = ("lane_fall_rate",)
# CENIE (`mode.novelty_coef` > 0): each level's novelty on this visit
NOVELTY = ("lane_novelty",)
# TRACED (`mode.transition_coef` > 0): each level's transition prediction
# loss on this visit
TRANSITION = ("lane_atpl",)
# NCC (`mode.ncc_lr` > 0): each level's probability under the teacher's y
# after the iteration's step, NaN once evicted
NCC = ("lane_ncc_prob",)
# DORAEMON: the Beta (a, b per param level parameter) each iteration's
# levels were drawn from, before its update
DORAEMON_BETA = ("doraemon_a", "doraemon_b")
# DORAEMON, PATH and RSDR: each lane's command-tracking success, what
# DORAEMON updates its Beta on, PATH's mastery and RSDR's J
TRACKED = ("lane_tracked",)
DORAEMON = (*DORAEMON_BETA, *TRACKED)
# PATH: each iteration's stage (1: growing paths, 2: ACCEL on them)
PATH_STAGE = ("path_stage",)
PATH_FIELDS = (*PATH_STAGE, *TRACKED)
# RSDR: the mixture (log-weights, latent means and Cholesky factors) each
# iteration's levels were drawn from, before its update
RSDR_MIXTURE = tuple(f"rsdr_{name}" for name in MIXTURE)
RSDR = (*RSDR_MIXTURE, *TRACKED)
# QD: each lane's archive cell (`archive.describe`); with the lineage and
# the success, the archive's contents
QD_CELL = ("lane_qd_cell",)
EPISODES = ("eval_difficulties", "eval_levels", "eval_fell", "eval_travel")
SNAPSHOTS = ("snapshot_iteration", "snapshot_env_steps", "snapshot_path")
# The episode index and snapshot paths were added to existing groups.
OPTIONAL = (
    ROWS,
    MOVES,
    LINEAGE,
    ANTAGONIST,
    FALLS,
    NOVELTY,
    TRANSITION,
    NCC,
    DORAEMON_BETA,
    TRACKED,
    PATH_STAGE,
    RSDR_MIXTURE,
    QD_CELL,
    EPISODES,
    ("eval_episode_iteration",),
    SNAPSHOTS[:2],
    ("snapshot_path",),
)


def trace_path(checkpoint: Path) -> Path:
    return checkpoint.with_suffix(".curriculum.npz")


@dataclasses.dataclass(frozen=True)
class CurriculumTrace:
    """A run's curriculum, read-only. T iterations, L lanes, E evals."""

    config: Mapping[str, Any]  # the run's `as_dict(cfg)`
    levels: np.ndarray  # (T, L, *space.shape) float64, as run
    replay: np.ndarray  # (T,) 1 when the student's PPO updated
    env_steps: np.ndarray  # (T,) cumulative after the iteration
    lane_success: np.ndarray  # (T, L), and the rest of LANE_KEYS
    lane_travel: np.ndarray
    lane_cmd_distance: np.ndarray
    lane_episode_return: np.ndarray
    regret: np.ndarray
    score: np.ndarray
    lane_roughness: np.ndarray
    eval_iteration: np.ndarray  # (E,)
    eval_env_steps: np.ndarray  # (E,)
    eval: Mapping[str, np.ndarray]  # `eval/...` metric -> (E,)
    # Terrain-CL and its controls, None elsewhere
    columns: np.ndarray | None  # (L, *space.shape) each lane's column
    rows: np.ndarray | None  # (T, L) the row each lane ran
    # Terrain-CL only, None elsewhere
    promote: np.ndarray | None  # (T, L) bool, moves decided after t
    demote: np.ndarray | None
    top_reset: np.ndarray | None

    lane_level_id: np.ndarray | None = None
    lane_parent_id: np.ndarray | None = None
    lane_origin: np.ndarray | None = None
    lane_prot_mean_return: np.ndarray | None = None
    lane_antag_max_return: np.ndarray | None = None
    lane_antag_success: np.ndarray | None = None
    lane_antag_travel: np.ndarray | None = None
    lane_fall_rate: np.ndarray | None = None
    lane_novelty: np.ndarray | None = None
    lane_atpl: np.ndarray | None = None
    lane_ncc_prob: np.ndarray | None = None
    doraemon_a: np.ndarray | None = None  # (T, len(PARAMS))
    doraemon_b: np.ndarray | None = None
    lane_tracked: np.ndarray | None = None  # (T, L)
    path_stage: np.ndarray | None = None  # (T,)
    rsdr_log_weights: np.ndarray | None = None  # (T, COMPONENTS)
    rsdr_means: np.ndarray | None = None  # (T, COMPONENTS, P), P = len(PARAMS)
    rsdr_chols: np.ndarray | None = None  # (T, COMPONENTS, P, P)
    lane_qd_cell: np.ndarray | None = None  # (T, L)
    eval_difficulties: np.ndarray | None = None
    eval_levels: np.ndarray | None = None
    eval_fell: np.ndarray | None = None
    eval_travel: np.ndarray | None = None
    eval_episode_iteration: np.ndarray | None = None
    snapshot_iteration: np.ndarray | None = None
    snapshot_env_steps: np.ndarray | None = None
    snapshot_path: np.ndarray | None = None

    segments: tuple[Mapping[str, np.ndarray], ...] = ()

    @property
    def iterations(self) -> int:
        return len(self.replay)


class TraceRecorder:
    """Collects the curriculum one iteration at a time; observes only."""

    def __init__(
        self,
        config: dict[str, Any],
        columns: np.ndarray | None,
        moves: bool,
    ) -> None:
        """`columns`: the lanes' columns of a row-based curriculum, whose
        iterations then carry `lane_row`; `moves`: they also carry
        Terrain-CL's moves."""
        self.history: list[dict[str, np.ndarray]] = []
        self.meta = json.dumps(config)
        self.columns = (
            None if columns is None else np.array(columns, dtype=np.float64)
        )
        self.moves = moves
        curriculum = config["mode"]["curriculum"]
        self.lane_fields = (
            *FALLS,
            *(ANTAGONIST if curriculum in PAIRED else ()),
            *(LINEAGE if curriculum in (*BUFFERED, "qd") else ()),
            *(NOVELTY if config["mode"].get("novelty_coef") else ()),
            *(TRANSITION if config["mode"].get("transition_coef") else ()),
            *(NCC if config["mode"].get("ncc_lr") else ()),
            *(DORAEMON if curriculum == "doraemon" else ()),
            *(PATH_FIELDS if curriculum == "path" else ()),
            *(RSDR if curriculum == "rsdr" else ()),
            *((*QD_CELL, *TRACKED) if curriculum == "qd" else ()),
        )
        self.steps: defaultdict[str, list[np.ndarray]] = defaultdict(list)
        self.snapshots: list[tuple[int, int, Path]] = []
        self.eval_levels: np.ndarray | None = None
        self.eval_difficulties: np.ndarray | None = None
        self.warned_eval_change = False
        self.evals: list[tuple[int, int, dict[str, float]]] = []

    def __len__(self) -> int:
        return len(self.steps["replay"]) + sum(
            len(s["replay"]) for s in self.history
        )

    def add(self, out: dict[str, Any], env_steps: int) -> None:
        """One iteration's `run_iteration` output, before it is logged."""
        steps = self.steps
        steps["levels"].append(np.array(out["levels"], dtype=np.float64))
        steps["replay"].append(np.array(out["replay"]))
        steps["env_steps"].append(np.array(env_steps))
        for key in LANE_KEYS:
            steps[key].append(np.array(out[key], dtype=np.float64))
        for name in self.lane_fields:
            steps[name].append(np.array(out[name]))
        if self.columns is not None:
            steps["rows"].append(np.array(out[ROW_KEY]))
        if self.moves:
            for name, key in MOVE_KEYS.items():
                steps[name].append(np.array(out[key]))

    def continue_from(
        self,
        parent: "TraceRecorder",
        source: Path,
        destination: Path,
        *,
        fork: bool,
    ) -> "TraceRecorder":
        """Carry the prefix and its policy references to a new checkpoint."""
        if source != destination:

            def relative(path: Path | str) -> Path:
                return Path(os.path.relpath(source / path, destination))

            parent.snapshots = [
                (it, steps, relative(path))
                for it, steps, path in parent.snapshots
            ]
            for segment in parent.history:
                segment["snapshot_path"] = np.array(
                    [str(relative(p)) for p in segment["snapshot_path"]], str
                )
        if fork:
            self.history = parent.segments()
            return self
        parent.meta = self.meta
        return parent

    def add_snapshot(self, iteration: int, env_steps: int, path: Path) -> None:
        self.snapshots.append((iteration, env_steps, path))

    def add_eval(
        self,
        iteration: int,
        env_steps: int,
        metrics: dict[str, float],
        episodes: list["EvalBatch"] | None = None,
    ) -> None:
        self.evals.append((iteration, env_steps, dict(metrics)))
        if episodes is None:
            return
        ds = np.array([b.difficulty for b in episodes])
        if self.eval_levels is None:
            self.eval_levels = np.stack([b.levels for b in episodes])
            self.eval_difficulties = ds
        elif not np.array_equal(self.eval_difficulties, ds) or any(
            not np.array_equal(levels, batch.levels)
            for levels, batch in zip(self.eval_levels, episodes, strict=True)
        ):
            if not self.warned_eval_change:
                logging.getLogger(__name__).warning(
                    "Eval levels changed at iteration %d. Skipping episode "
                    "capture for evaluations that differ from the first.",
                    iteration,
                )
                self.warned_eval_change = True
            return
        self.steps["eval_episode_iteration"].append(np.array(iteration))
        self.steps["eval_fell"].append(np.stack([b.fell for b in episodes]))
        self.steps["eval_travel"].append(np.stack([b.travel for b in episodes]))

    def arrays(self) -> dict[str, np.ndarray]:
        if not self.history:
            return self.segment()
        return join_segments(self.segments(), OPTIONAL)

    def segments(self) -> list[dict[str, np.ndarray]]:
        suffix = [self.segment()] if self.steps.get("replay") else []
        return [*self.history, *suffix]

    def segment(self) -> dict[str, np.ndarray]:
        """Arrays recorded during one curriculum regime."""
        out = {name: np.stack(rows) for name, rows in self.steps.items()}
        if self.columns is not None:
            out["columns"] = self.columns
        names = sorted({key for _, _, row in self.evals for key in row})
        out["eval_iteration"] = np.array([e[0] for e in self.evals], int)
        out["eval_env_steps"] = np.array([e[1] for e in self.evals], int)
        out["eval_names"] = np.array(names, dtype=str)
        out["eval_values"] = np.array(
            [
                [row.get(name, np.nan) for name in names]
                for _, _, row in self.evals
            ],
            float,
        ).reshape(len(self.evals), len(names))
        if self.eval_levels is not None and self.eval_difficulties is not None:
            out["eval_levels"] = self.eval_levels
            out["eval_difficulties"] = self.eval_difficulties
        for column, key in enumerate(SNAPSHOTS[:2]):
            out[key] = np.array([s[column] for s in self.snapshots], int)
        out["snapshot_path"] = np.array(
            [str(s[2]) for s in self.snapshots], str
        )
        out["meta"] = np.array(self.meta)
        return out

    def save(self, path: Path) -> None:
        """Stage beside `path`, then rename: an interrupted save leaves
        `path` as it was."""
        arrays: dict[str, Any] = self.arrays()
        with atomic_file(path) as file:
            np.savez_compressed(file, **arrays)


def load_trace(path: Path, file: BinaryIO | None = None) -> CurriculumTrace:
    """The trace at `path`. Raises ValueError (TypeError for a `meta` that
    is not a JSON object) naming the path and field when its layout is not
    one `TraceRecorder` writes; reads only the fields it returns."""
    with np.load(file if file is not None else path, allow_pickle=False) as npz:
        names = trace_fields(path, set(npz.files))
        arrays = {name: member(path, npz, name) for name in names}
        segments = []
        for i in range(len(npz.files)):
            prefix = f"segment_{i}/"
            if prefix + "start" not in npz.files:
                break
            segments.append(
                MappingProxyType(
                    {
                        key: read_only(member(path, npz, prefix + key))
                        for key in (
                            "start",
                            "meta",
                            *(k for g in OPTIONAL for k in g),
                        )
                        if prefix + key in npz.files
                    }
                )
            )
    check_layout(path, arrays, segmented=bool(segments))
    return to_trace(arrays, tuple(segments))


def trace_fields(path: Path, fields: set[str]) -> list[str]:
    missing = [name for name in REQUIRED if name not in fields]
    if missing:
        raise ValueError(f"{path}: missing field(s) {missing}")
    names = list(REQUIRED)
    for group in OPTIONAL:
        present = [name for name in group if name in fields]
        if present and len(present) != len(group):
            lacking = sorted(set(group) - set(present))
            raise ValueError(f"{path}: field(s) {present} without {lacking}")
        names.extend(present)
    if MOVES[0] in names and ROWS[0] not in names:
        raise ValueError(
            f"{path}: Terrain-CL moves {list(MOVES)} without {list(ROWS)}"
        )
    return names


def member(path: Path, npz: Any, name: str) -> np.ndarray:
    try:
        return npz[name]
    except ValueError as error:  # an object array, pickle disabled
        raise ValueError(f"{path}: field {name}: {error}") from error


def parse_meta(path: Path, meta: np.ndarray) -> dict[str, Any]:
    try:
        config = json.loads(str(meta))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path}: field meta is not JSON: {error}") from error
    if not isinstance(config, dict):
        raise TypeError(f"{path}: field meta is not a JSON object")
    return config


def check_field(
    path: Path, name: str, array: np.ndarray, shape: tuple[int, ...], kinds: str
) -> None:
    if array.shape != shape or array.dtype.kind not in kinds:
        raise ValueError(
            f"{path}: field {name} is {array.dtype}{list(array.shape)}, "
            f"expected kind {kinds!r} of shape {list(shape)}"
        )


def episode_layout(
    path: Path,
    arrays: dict[str, np.ndarray],
    evals: int,
    genome: tuple[int, ...],
) -> dict[str, tuple[tuple[int, ...], str]]:
    ds = arrays["eval_difficulties"].size
    shape = arrays["eval_levels"].shape
    if len(shape) < 2:
        raise ValueError(f"{path}: field eval_levels has shape {shape}")
    n = shape[1]
    return {
        "eval_difficulties": ((ds,), "f"),
        "eval_levels": ((ds, n, *genome), "f"),
        "eval_fell": ((evals, ds, n, 2), "b"),
        "eval_travel": ((evals, ds, n, 2), "f"),
    }


def capture_layout(
    path: Path, arrays: dict[str, np.ndarray], genome: tuple[int, ...]
) -> dict[str, tuple[tuple[int, ...], str]]:
    expected: dict[str, tuple[tuple[int, ...], str]] = {}
    if "snapshot_iteration" in arrays:
        count = arrays["snapshot_iteration"].size
        expected.update({key: ((count,), "iu") for key in SNAPSHOTS[:2]})
        expected["snapshot_path"] = ((count,), "U")
    elif "snapshot_path" in arrays:
        raise ValueError(f"{path}: snapshot_path without snapshot_iteration")
    episode_count = arrays["eval_iteration"].size
    if "eval_episode_iteration" in arrays:
        index = arrays["eval_episode_iteration"]
        if "eval_levels" not in arrays or not np.array_equal(
            index,
            arrays["eval_iteration"][np.isin(arrays["eval_iteration"], index)],
        ):
            raise ValueError(f"{path}: invalid eval_episode_iteration")
        episode_count = index.size
        expected["eval_episode_iteration"] = ((episode_count,), "iu")
    if "eval_levels" in arrays:
        expected.update(episode_layout(path, arrays, episode_count, genome))
    return expected


def check_layout(
    path: Path, arrays: dict[str, np.ndarray], *, segmented: bool = False
) -> None:
    levels = arrays["levels"]
    if levels.ndim < 3:
        raise ValueError(
            f"{path}: field levels has shape {levels.shape}, "
            "expected (T, L, *genome)"
        )
    t, lanes, genome = levels.shape[0], levels.shape[1], levels.shape[2:]
    evals = arrays["eval_iteration"].size
    metrics = arrays["eval_names"].size
    # field -> (shape, allowed dtype kinds)
    expected = {
        "levels": (levels.shape, "f"),
        "replay": ((t,), "iu"),
        "env_steps": ((t,), "iu"),
        **{key: ((t, lanes), "f") for key in LANE_KEYS},
        "eval_iteration": ((evals,), "iu"),
        "eval_env_steps": ((evals,), "iu"),
        "eval_names": ((metrics,), "U"),
        "eval_values": ((evals, metrics), "f"),
        "meta": ((), "U"),
        "columns": ((lanes, *genome), "f"),
        "rows": ((t, lanes), "iu"),
        **{key: ((t, lanes), "b") for key in MOVES},
    }
    expected.update(
        {
            key: ((t, lanes), "f")
            for key in (
                *ANTAGONIST,
                *FALLS,
                *NOVELTY,
                *TRANSITION,
                *NCC,
                *TRACKED,
            )
        }
    )
    expected.update({key: ((t, lanes), "iu") for key in (*LINEAGE, *QD_CELL)})
    expected.update({key: ((t, len(PARAMS)), "f") for key in DORAEMON_BETA})
    expected.update({key: ((t,), "iu") for key in PATH_STAGE})
    k, p = COMPONENTS, len(PARAMS)
    shapes = ((t, k), (t, k, p), (t, k, p, p))
    expected.update(
        {key: (s, "f") for key, s in zip(RSDR_MIXTURE, shapes, strict=True)}
    )
    expected.update(capture_layout(path, arrays, genome))
    for name, array in arrays.items():
        check_field(path, name, array, *expected[name])
    # the genome seeds a param level's noise: a narrower float changes it
    for name in ("levels", "columns", "eval_levels"):
        if name in arrays and arrays[name].dtype != np.float64:
            raise ValueError(
                f"{path}: field {name} is {arrays[name].dtype}, not float64"
            )
    config = parse_meta(path, arrays["meta"])
    mode = config.get("mode")
    curriculum = mode.get("curriculum") if isinstance(mode, dict) else None
    # its controls trace rows alone; Terrain-CL's moves are its decisions
    if (
        curriculum == "terrain_cl"
        and not segmented
        and not all(m in arrays for m in MOVES)
    ):
        raise ValueError(
            f"{path}: a terrain_cl trace without its moves {list(MOVES)}"
        )


def to_trace(
    arrays: dict[str, np.ndarray],
    segments: tuple[Mapping[str, np.ndarray], ...] = (),
) -> CurriculumTrace:
    """Read-only views of the npz contents (`TraceRecorder.arrays`)."""
    arrays = {name: read_only(array) for name, array in arrays.items()}
    names = arrays["eval_names"].tolist()
    values = arrays["eval_values"]
    optional = {name: arrays.get(name) for group in OPTIONAL for name in group}
    return CurriculumTrace(
        config=frozen(json.loads(str(arrays["meta"]))),
        segments=segments,
        levels=arrays["levels"],
        replay=arrays["replay"],
        env_steps=arrays["env_steps"],
        **{key: arrays[key] for key in LANE_KEYS},
        eval_iteration=arrays["eval_iteration"],
        eval_env_steps=arrays["eval_env_steps"],
        eval=MappingProxyType(
            {name: values[:, i] for i, name in enumerate(names)}
        ),
        **optional,
    )


def read_only(array: np.ndarray) -> np.ndarray:
    view = array.view()
    view.flags.writeable = False
    return view


def frozen(value: Any) -> Any:
    """JSON with every object a read-only mapping, every array a tuple."""
    if isinstance(value, dict):
        return MappingProxyType({k: frozen(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(frozen(v) for v in value)
    return value
