"""QD's learned descriptors (`mode.qd_descriptor`): an autoencoder over a
level's heightmap (`ParamSpace.heights` / robot scale, average-pooled to
32 x 32, standardized) maps it to the hand descriptor's cell layout, a
latent slot in the place of an axis. `sae`: TopK sparse, 7 latents, slot =
dominant latent, magnitude = its activation, background = the others'
sum. `aurora`: dense, 3 latents, slot = z1, magnitude = z2, background =
z3. Every coordinate is binned by quantiles of the training set."""

import functools
import itertools
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.stats import rankdata

from config.schema import Descriptor
from hfield.level_space import AXES, PARAMS, ParamSpace
from training.archive import BACKGROUND, magnitudes
from training.atomic import atomic_file

POOL = 32
HIDDEN = 256
TOPK = 2
LATENTS = {
    Descriptor.sae: len(AXES),
    Descriptor.sae_detrend: len(AXES),
    Descriptor.aurora: 3,
}
# uniform box levels every fit keeps, the scored levels it remembers and
# the iterations between fits (pre-registered, notes/qd-design.md H9)
PRIOR = 1024
RECENT = 4096
RETRAIN_EVERY = 20
# ACCEL mutations a learned stepping stone picks from
STONE_CANDIDATES = 16
# a latent dominant on fewer training levels bins its range evenly
MIN_DOMINANT = 20
STEPS = 1000
BATCH = 256
LEARNING_RATE = 1e-3
MAX_GRAD_NORM = 1.0
EPS = 1e-6

Layers = list[tuple[Any, Any]]
Params = dict[str, Layers]


def descriptor_path(checkpoint: Path) -> Path:
    return checkpoint.with_suffix(".descriptor.npz")


def detrended(x: np.ndarray) -> np.ndarray:
    """Pooled heightmaps minus each one's least-squares plane a + bx + cy."""
    u = np.linspace(-1.0, 1.0, POOL)
    rows, cols = np.meshgrid(u, u, indexing="ij")
    plane = np.stack([np.ones(POOL * POOL), rows.ravel(), cols.ravel()], 1)
    coef = np.linalg.lstsq(plane, x.T, rcond=None)[0]
    return (x - (plane @ coef).T).astype(np.float32)


def pooled(space: ParamSpace, levels: np.ndarray) -> np.ndarray:
    """(n, POOL x POOL) float32: each heightmap in robot lengths, averaged
    over near-equal blocks."""
    size = space.d.shape[0]
    starts = np.linspace(0, size, POOL + 1).round().astype(int)
    area = np.outer(*[np.diff(starts)] * 2)
    out = np.empty((len(levels), POOL * POOL), np.float32)
    for i, level in enumerate(levels):
        h = space.heights(level) / space.robot_scale
        rows = np.add.reduceat(h, starts[:-1], axis=0)
        out[i] = (np.add.reduceat(rows, starts[:-1], axis=1) / area).ravel()
    return out


def init_layers(key: jax.Array, sizes: list[int]) -> Layers:
    keys = jax.random.split(key, len(sizes) - 1)
    return [
        (jax.random.normal(k, (i, o)) * jnp.sqrt(2.0 / i), jnp.zeros(o))
        for k, (i, o) in zip(keys, itertools.pairwise(sizes), strict=True)
    ]


def mlp(layers: Layers, x: Any) -> Any:
    """ReLU between layers; numpy and jax arrays alike."""
    for i, (w, b) in enumerate(layers):
        x = x @ w + b
        if i < len(layers) - 1:
            x = x * (x > 0)
    return x


def encode(params: Params, x: Any, sparse: bool, xp: Any) -> Any:
    z = mlp(params["encoder"], x)
    if not sparse:
        return z
    kth = xp.sort(z, axis=1)[:, -TOPK, None]
    z = xp.where(z >= kth, z, 0.0)
    relu = z * (z > 0)
    if xp is np:
        return relu
    # straight-through ReLU on the kept latents: with the plain gradient
    # every latent dies within the first steps (all-zero codes)
    return z + jax.lax.stop_gradient(relu - z)


def loss(params: Params, x: jax.Array, sparse: bool) -> jax.Array:
    recon = mlp(params["decoder"], encode(params, x, sparse, jnp))
    return jnp.mean((recon - x) ** 2)


@functools.partial(jax.jit, static_argnames="sparse")
def train_steps(
    params: Params, data: jax.Array, batches: jax.Array, sparse: bool
) -> Params:
    """Adam on the reconstruction error, one minibatch of `data` rows per
    row of `batches`."""
    optimizer = optax.chain(
        optax.clip_by_global_norm(MAX_GRAD_NORM), optax.adam(LEARNING_RATE)
    )

    def step(carry: tuple, rows: jax.Array) -> tuple[tuple, None]:
        params, state = carry
        grads = jax.grad(loss)(params, data[rows], sparse)
        updates, state = optimizer.update(grads, state, params)
        return (optax.apply_updates(params, updates), state), None

    init = (params, optimizer.init(params))
    (params, _), _ = jax.lax.scan(step, init, batches)
    return params


def quantile_edges(values: np.ndarray, bins: int) -> np.ndarray:
    return np.quantile(values, np.linspace(0.0, 1.0, bins + 1)[1:-1])


def binned(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Per value the bin of its (row of) `edges`, in [0, len(edges)]."""
    return (values[:, None] >= edges).sum(axis=1)


def spearman(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(i, j) rank correlations of `a`'s and `b`'s columns; 0 where a
    column is constant."""
    ra, rb = (rankdata(x, axis=0) for x in (a, b))
    ra, rb = ra - ra.mean(axis=0), rb - rb.mean(axis=0)
    norm = np.outer(np.linalg.norm(ra, axis=0), np.linalg.norm(rb, axis=0))
    return np.divide(ra.T @ rb, norm, out=np.zeros_like(norm), where=norm > 0)


class LearnedDescriptor:
    """The autoencoder, its standardization and bin edges, the uniform
    prior and the recently scored levels it trains on, and the iteration
    of its last fit (-1: never fit)."""

    def __init__(self, kind: Descriptor, space: ParamSpace, bins: int):
        self.kind = kind
        self.space = space
        self.bins = bins
        self.sparse = kind in (Descriptor.sae, Descriptor.sae_detrend)
        self.detrend = kind == Descriptor.sae_detrend
        self.params: Params | None = None
        self.mean = np.zeros(POOL * POOL, np.float32)
        self.std = np.ones(POOL * POOL, np.float32)
        self.slot_edges = np.zeros(0)
        self.magnitude_edges = np.zeros((len(AXES), bins - 1))
        self.background_edges = np.zeros(BACKGROUND - 1)
        self.prior = np.zeros((0, len(PARAMS) + 1))
        self.recent = np.zeros((0, len(PARAMS) + 1))
        self.fitted_at = -1

    def due(self, it: int) -> bool:
        return self.fitted_at >= 0 and it - self.fitted_at >= RETRAIN_EVERY

    def remember(self, levels: np.ndarray) -> None:
        self.recent = np.concatenate([self.recent, levels])[-RECENT:]

    def inputs(self, levels: np.ndarray) -> np.ndarray:
        x = pooled(self.space, levels)
        return detrended(x) if self.detrend else x

    def latents(self, levels: np.ndarray) -> np.ndarray:
        assert self.params is not None, "fit the descriptor first"
        x = (self.inputs(levels) - self.mean) / self.std
        return encode(self.params, x, self.sparse, np)

    def coordinates(
        self, z: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per level its slot and the values its magnitude and background
        bins read."""
        if not self.sparse:
            return binned(z[:, 0], self.slot_edges), z[:, 1], z[:, 2]
        slot = z.argmax(axis=1)
        own = z[np.arange(len(z)), slot]
        return slot, own, z.sum(axis=1) - own

    def cells(self, z: np.ndarray) -> np.ndarray:
        slot, value, rest = self.coordinates(z)
        magnitude = (value[:, None] >= self.magnitude_edges[slot]).sum(1)
        background = binned(rest, self.background_edges)
        return (
            (slot * self.bins + magnitude) * BACKGROUND + background
        ).astype(np.int64)

    def describe(self, levels: np.ndarray) -> np.ndarray:
        return self.cells(self.latents(levels))

    def fit(
        self, archived: np.ndarray, rng: np.random.Generator, it: int
    ) -> dict[str, float]:
        """Train (from the last fit's weights) on the prior, the recent
        and the `archived` levels; then restandardize and rebin."""
        if not len(self.prior):
            self.prior = self.space.uniform(rng, PRIOR)
        x = self.inputs(np.concatenate([self.prior, self.recent, archived]))
        self.mean, self.std = x.mean(axis=0), np.maximum(x.std(axis=0), EPS)
        x = (x - self.mean) / self.std
        params = self.params or self.init_params(rng)
        # padding to a power of two bounds the shapes jit compiles for
        data = np.zeros(
            (1 << (len(x) - 1).bit_length(), x.shape[1]), np.float32
        )
        data[: len(x)] = x
        batches = rng.integers(len(x), size=(STEPS, BATCH))
        trained = train_steps(params, jnp.asarray(data), batches, self.sparse)
        self.params = jax.tree.map(np.asarray, trained)
        z = encode(self.params, x, self.sparse, np)
        self.rebin(z)
        self.fitted_at = it
        recon = mlp(self.params["decoder"], z)
        return {"qd/ae_loss": float(np.mean((recon - x) ** 2))}

    def init_params(self, rng: np.random.Generator) -> Params:
        key = jax.random.key(int(rng.integers(2**31)))
        enc, dec = jax.random.split(key)
        k = LATENTS[self.kind]
        return {
            "encoder": init_layers(enc, [POOL * POOL, HIDDEN, k]),
            "decoder": init_layers(dec, [k, HIDDEN, POOL * POOL]),
        }

    def rebin(self, z: np.ndarray) -> None:
        if not self.sparse:
            self.slot_edges = quantile_edges(z[:, 0], len(AXES))
        slot, value, rest = self.coordinates(z)
        for k in range(len(AXES)):
            own = value[slot == k]
            if self.sparse and len(own) < MIN_DOMINANT:
                span = np.linspace(z[:, k].min(), z[:, k].max(), self.bins + 1)
                self.magnitude_edges[k] = span[1:-1]
            else:
                self.magnitude_edges[k] = quantile_edges(
                    own if self.sparse else value, self.bins
                )
        self.background_edges = quantile_edges(rest, BACKGROUND)

    def correlations(self, levels: np.ndarray) -> dict[str, float]:
        """Spearman of each latent with each hand axis' magnitude over
        `levels`: `qd/latent_axis_corr/<latent>/<axis>`."""
        rho = spearman(self.latents(levels), magnitudes(levels))
        names = [
            str(k) if self.sparse else f"z{k + 1}" for k in range(len(rho))
        ]
        return {
            f"qd/latent_axis_corr/{name}/{axis}": float(rho[k, a])
            for k, name in enumerate(names)
            for a, (axis, _, _) in enumerate(AXES)
        }

    def save(self, path: Path) -> None:
        assert self.params is not None
        layers = {
            f"encoder_{part}{i}": array
            for i, (w, b) in enumerate(self.params["encoder"])
            for part, array in (("w", w), ("b", b))
        }
        with atomic_file(path) as file:
            np.savez(
                file,
                kind=np.array(str(self.kind)),
                mean=self.mean,
                std=self.std,
                slot_edges=self.slot_edges,
                magnitude_edges=self.magnitude_edges,
                background_edges=self.background_edges,
                fitted_at=np.array(self.fitted_at),
                **layers,
            )
