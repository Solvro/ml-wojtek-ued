"""A run's curriculum history, written beside its checkpoint: every
iteration's levels and lane outcomes, the rows of Terrain-CL and its
controls, Terrain-CL's moves, and the in-training eval curve."""

import dataclasses
import json
import os
import tempfile
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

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
        self.meta = json.dumps(config)
        self.columns = (
            None if columns is None else np.array(columns, dtype=np.float64)
        )
        self.moves = moves
        self.steps: defaultdict[str, list[np.ndarray]] = defaultdict(list)
        self.evals: list[tuple[int, int, dict[str, float]]] = []

    def __len__(self) -> int:
        return len(self.steps["replay"])

    def add(self, out: dict[str, Any], env_steps: int) -> None:
        """One iteration's `run_iteration` output, before it is logged."""
        steps = self.steps
        steps["levels"].append(np.array(out["levels"], dtype=np.float64))
        steps["replay"].append(np.array(out["replay"]))
        steps["env_steps"].append(np.array(env_steps))
        for key in LANE_KEYS:
            steps[key].append(np.array(out[key], dtype=np.float64))
        if self.columns is not None:
            steps["rows"].append(np.array(out[ROW_KEY]))
        if self.moves:
            for name, key in MOVE_KEYS.items():
                steps[name].append(np.array(out[key]))

    def add_eval(
        self, iteration: int, env_steps: int, metrics: dict[str, float]
    ) -> None:
        self.evals.append((iteration, env_steps, dict(metrics)))

    def arrays(self) -> dict[str, np.ndarray]:
        """The npz contents."""
        out = {name: np.stack(rows) for name, rows in self.steps.items()}
        if self.columns is not None:
            out["columns"] = self.columns
        names = sorted(self.evals[0][2]) if self.evals else []
        out["eval_iteration"] = np.array([e[0] for e in self.evals], int)
        out["eval_env_steps"] = np.array([e[1] for e in self.evals], int)
        out["eval_names"] = np.array(names, dtype=str)
        out["eval_values"] = np.array(
            [[e[2][name] for name in names] for e in self.evals], float
        ).reshape(len(self.evals), len(names))
        out["meta"] = np.array(self.meta)
        return out

    def save(self, path: Path) -> None:
        """Stage beside `path`, then rename: an interrupted save leaves
        `path` as it was."""
        arrays: dict[str, Any] = self.arrays()
        fd, staged = tempfile.mkstemp(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
        )
        try:
            # mkstemp makes the file private: give it the mode an ordinary
            # creation would, so the group can read published donors
            os.fchmod(fd, 0o666 & ~current_umask())
            with os.fdopen(fd, "wb") as file:
                np.savez_compressed(file, **arrays)
                file.flush()
                os.fsync(file.fileno())
            os.replace(staged, path)
        except BaseException:
            Path(staged).unlink(missing_ok=True)
            raise


def current_umask() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return mask


def load_trace(path: Path) -> CurriculumTrace:
    """The trace at `path`. Raises ValueError (TypeError for a `meta` that
    is not a JSON object) naming the path and field when its layout is not
    one `TraceRecorder` writes; reads only the fields it returns."""
    with np.load(path, allow_pickle=False) as npz:
        missing = [name for name in REQUIRED if name not in npz.files]
        if missing:
            raise ValueError(f"{path}: missing field(s) {missing}")
        rows = [name for name in ROWS if name in npz.files]
        moves = [name for name in MOVES if name in npz.files]
        for group, present in ((ROWS, rows), (MOVES, moves)):
            if present and len(present) < len(group):
                lacking = sorted(set(group) - set(present))
                raise ValueError(
                    f"{path}: field(s) {present} without {lacking}"
                )
        if moves and not rows:
            raise ValueError(
                f"{path}: Terrain-CL moves {moves} without {list(ROWS)}"
            )
        arrays = {
            name: member(path, npz, name) for name in (*REQUIRED, *rows, *moves)
        }
    check_layout(path, arrays)
    return to_trace(arrays)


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


def check_layout(path: Path, arrays: dict[str, np.ndarray]) -> None:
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
    for name, array in arrays.items():
        shape, kinds = expected[name]
        if array.shape != shape or array.dtype.kind not in kinds:
            raise ValueError(
                f"{path}: field {name} is {array.dtype}{list(array.shape)}, "
                f"expected kind {kinds!r} of shape {list(shape)}"
            )
    # the genome seeds a param level's noise: a narrower float changes it
    for name in ("levels", "columns"):
        if name in arrays and arrays[name].dtype != np.float64:
            raise ValueError(
                f"{path}: field {name} is {arrays[name].dtype}, not float64"
            )
    mode = parse_meta(path, arrays["meta"]).get("mode")
    curriculum = mode.get("curriculum") if isinstance(mode, dict) else None
    # its controls trace rows alone; Terrain-CL's moves are its decisions
    if curriculum == "terrain_cl" and not all(m in arrays for m in MOVES):
        raise ValueError(
            f"{path}: a terrain_cl trace without its moves {list(MOVES)}"
        )


def to_trace(arrays: dict[str, np.ndarray]) -> CurriculumTrace:
    """Read-only views of the npz contents (`TraceRecorder.arrays`)."""
    arrays = {name: read_only(array) for name, array in arrays.items()}
    names = arrays["eval_names"].tolist()
    values = arrays["eval_values"]
    terrain = {name: arrays.get(name) for name in (*ROWS, *MOVES)}
    return CurriculumTrace(
        config=frozen(json.loads(str(arrays["meta"]))),
        levels=arrays["levels"],
        replay=arrays["replay"],
        env_steps=arrays["env_steps"],
        **{key: arrays[key] for key in LANE_KEYS},
        eval_iteration=arrays["eval_iteration"],
        eval_env_steps=arrays["eval_env_steps"],
        eval=MappingProxyType(
            {name: values[:, i] for i, name in enumerate(names)}
        ),
        **terrain,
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
