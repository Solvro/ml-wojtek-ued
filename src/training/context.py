import dataclasses
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from config.schema import TrainConfig
from env.functional import FunctionalEnv
from hfield.level_space import LevelSpace
from hfield.tiles import TileLayout
from training.adversary import Adversary
from training.archive import Archive
from training.controls import ControlLanes
from training.doraemon import Doraemon
from training.novelty import Coverage
from training.path import PathHeads
from training.rsdr import Rsdr
from training.student import Student
from training.terrain_cl import TerrainLanes
from training.transition import TransitionModel
from training.unroll import Unroll


class KeyStream:
    """A fresh jax key per call, split off one seeded key."""

    def __init__(self, seed: int) -> None:
        self._key = jax.random.key(seed)

    def state(self) -> np.ndarray:
        return np.asarray(jax.random.key_data(self._key))

    def restore(self, data: np.ndarray) -> None:
        self._key = jax.random.wrap_key_data(jnp.asarray(data))

    def __call__(self) -> jax.Array:
        self._key, key = jax.random.split(self._key)
        return key


@dataclasses.dataclass
class Streams:
    key: np.ndarray
    numpy: dict[str, Any]

    @classmethod
    def capture(cls, keys: KeyStream, rng: np.random.Generator) -> "Streams":
        return cls(keys.state(), dict(rng.bit_generator.state))

    def restore(self, keys: KeyStream, rng: np.random.Generator) -> None:
        keys.restore(self.key)
        rng.bit_generator.state = self.numpy


@dataclasses.dataclass
class TrainContext:
    cfg: TrainConfig
    env: FunctionalEnv
    student: Student
    # PAIRED's second student and learned level designer, None elsewhere
    antagonist: Student | None
    adversary: Adversary | None
    space: LevelSpace
    layout: TileLayout
    assemble: Callable[[jax.Array], jax.Array]
    rng: np.random.Generator
    next_key: KeyStream
    reset: Callable[..., Any]
    eval_reset: Callable[..., Any]
    unroll: Unroll
    eval_unroll: Unroll
    # ACCEL mutations queued for the next explore iteration
    children: np.ndarray
    child_parent_ids: np.ndarray
    # Terrain-CL's lanes, None elsewhere
    terrain: TerrainLanes | None
    # a Terrain-CL control's lanes (training/controls.py), None elsewhere
    control: ControlLanes | None
    # CENIE's state-action coverage, None unless mode.novelty_coef > 0
    coverage: Coverage | None
    # TRACED's transition model, None unless mode.transition_coef > 0
    transition: TransitionModel | None
    # DORAEMON's training distribution, None elsewhere
    doraemon: Doraemon | None = None
    # PATH's stage-1 path heads, None elsewhere
    path: PathHeads | None = None
    # RSDR's training distribution, None elsewhere
    rsdr: Rsdr | None = None
    # QD's MAP-Elites archive, None elsewhere
    qd: Archive | None = None
