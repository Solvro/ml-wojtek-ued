import functools

import jax
import jax.numpy as jnp
import numpy as np
from brax.training import types
from brax.training.acme import running_statistics

from config.schema import ModeConfig
from training.gmm import GMM, fit_gmm, log_likelihood
from training.ppo import Normalizer

# the window's pairs, its GMM, and the GMM's size and silhouette score
CoverageState = tuple[jax.Array | None, GMM | None, int, float]


@functools.partial(jax.jit, static_argnames=("lanes", "per_lane"))
def sample_pairs(
    key: jax.Array,
    normalizer: Normalizer,
    data: types.Transition,
    *,
    lanes: int,
    per_lane: int,
) -> jax.Array:
    """(lanes, per_lane, features) random (env, step) samples of an
    env-major unroll, lane by lane: the actor's observation as the policy
    reads it (brax's normalize) next to the action it took."""
    action = data.action
    idx = jax.random.randint(
        key, (lanes, per_lane), 0, action.shape[0] // lanes * action.shape[1]
    )

    def pick(x: jax.Array) -> jax.Array:
        x = x.reshape(lanes, -1, x.shape[-1])
        return jnp.take_along_axis(x, idx[..., None], axis=1)

    # the policy's own preprocessing (training/ppo.py)
    obs = running_statistics.normalize(
        jax.tree.map(pick, data.observation), normalizer
    )
    return jnp.concatenate([obs["state"], pick(action)], axis=-1)


class Coverage:
    """CENIE's state-action coverage (Teoh et al. 2024): a FIFO window of
    the pairs the student met on its latest trained-on levels, and the GMM
    fit to them that scores how novel a level's pairs are."""

    def __init__(self, mode: ModeConfig) -> None:
        self.window = mode.novelty_window
        self.k_min, self.k_max = mode.novelty_components
        self.pairs: jax.Array | None = None
        self.gmm: GMM | None = None
        self.components = 0
        self.silhouette = 0.0

    def add(self, pairs: jax.Array, key: jax.Array) -> None:
        """Append levels (levels, pairs, features), keep the latest
        `window` of them and refit the GMM."""
        if self.pairs is not None:
            pairs = jnp.concatenate([self.pairs, pairs])
        self.pairs = pairs[-self.window :]
        flat = self.pairs.reshape(-1, self.pairs.shape[-1])
        self.gmm, k, score = fit_gmm(key, flat, self.k_min, self.k_max)
        self.components, self.silhouette = int(k), float(score)

    def novelty(self, pairs: jax.Array) -> np.ndarray:
        """Per level: the negative mean log-likelihood of its pairs."""
        if self.gmm is None:
            raise ValueError("Coverage.novelty needs a GMM: add levels first")
        flat = pairs.reshape(-1, pairs.shape[-1])
        nll = -log_likelihood(self.gmm, flat).reshape(pairs.shape[:2])
        return np.asarray(nll.mean(axis=1))

    def score(
        self, pairs: jax.Array, train: bool, key: jax.Array
    ) -> np.ndarray:
        """Novelty against the window as it stood; the levels of a training
        iteration then join it (CENIE updates it on replay). The first call
        seeds the window, as CENIE's initial levels do."""
        if self.gmm is None:
            self.add(pairs, key)
            return self.novelty(pairs)
        novelty = self.novelty(pairs)
        if train:
            self.add(pairs, key)
        return novelty

    def state(self) -> CoverageState:
        return self.pairs, self.gmm, self.components, self.silhouette

    def restore(self, state: CoverageState) -> None:
        self.pairs, self.gmm, self.components, self.silhouette = state

    def stats(self) -> dict[str, float]:
        return {
            "gmm_components": self.components,
            "gmm_silhouette": self.silhouette,
        }
