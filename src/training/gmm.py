import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp

# PyCave's GaussianMixture defaults, the fit CENIE uses (Teoh et al. 2024,
# Table 7: convergence 1e-3; covariance floor 1e-6 on BipedalWalker)
TOLERANCE = 1e-3
VARIANCE_FLOOR = 1e-6
MAX_ITERATIONS = 100
# the silhouette score is quadratic in the points: scored on a subset
SILHOUETTE_POINTS = 1024


class GMM(NamedTuple):
    """Diagonal-covariance Gaussian mixture; a component switched off has
    log weight -inf."""

    log_weights: jax.Array
    means: jax.Array
    variances: jax.Array


# EM loop carry: mixture, previous and current mean log-likelihood, step
EMState = tuple[GMM, jax.Array, jax.Array, jax.Array]


def squared_distances(x: jax.Array, y: jax.Array) -> jax.Array:
    """(N, M) squared Euclidean distances between the rows of x and y."""
    cross = x @ y.T
    return (x**2).sum(1)[:, None] - 2 * cross + (y**2).sum(1)[None]


def component_log_prob(gmm: GMM, x: jax.Array) -> jax.Array:
    """(N, K) log weight + log density of every point under every
    component; one component at a time, so memory stays (N, D)."""

    def spread(component: tuple[jax.Array, jax.Array]) -> jax.Array:
        mean, variance = component
        return ((x - mean) ** 2 / variance).sum(1) + jnp.log(variance).sum()

    spreads = jax.lax.map(spread, (gmm.means, gmm.variances))
    constant = x.shape[1] * jnp.log(2 * jnp.pi)
    return gmm.log_weights - 0.5 * (spreads.T + constant)


@jax.jit
def log_likelihood(gmm: GMM, x: jax.Array) -> jax.Array:
    """(N,) log density of every point under the mixture."""
    return jax.nn.logsumexp(component_log_prob(gmm, x), axis=1)


def expectation(gmm: GMM, x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Responsibilities (N, K) and the mean log-likelihood of the points."""
    log_prob = component_log_prob(gmm, x)
    total = jax.nn.logsumexp(log_prob, axis=1)
    return jnp.exp(log_prob - total[:, None]), total.mean()


def maximization(resp: jax.Array, x: jax.Array, on: jax.Array) -> GMM:
    """The mixture the responsibilities imply; components not `on` stay
    off."""
    counts = resp.sum(0) + 10 * jnp.finfo(x.dtype).eps
    means = resp.T @ x / counts[:, None]
    variances = resp.T @ x**2 / counts[:, None] - means**2
    log_weights = jnp.where(on, jnp.log(counts / x.shape[0]), -jnp.inf)
    variances = jnp.maximum(variances, 0.0) + VARIANCE_FLOOR
    return GMM(log_weights, means, variances)


def kmeans_plus_plus(key: jax.Array, x: jax.Array, k: int) -> jax.Array:
    """k seed centres, each drawn with probability proportional to its
    squared distance from the nearest centre drawn before it."""
    keys = jax.random.split(key, k)
    first = x[jax.random.randint(keys[0], (), 0, x.shape[0])]
    centres = jnp.zeros((k, x.shape[1]), x.dtype).at[0].set(first)

    def draw(
        i: jax.Array, carry: tuple[jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        centres, nearest = carry
        centre = x[jax.random.categorical(keys[i], jnp.log(nearest))]
        distance = ((x - centre) ** 2).sum(1)
        return centres.at[i].set(centre), jnp.minimum(nearest, distance)

    nearest = ((x - first) ** 2).sum(1)
    centres, _ = jax.lax.fori_loop(1, k, draw, (centres, nearest))
    return centres


def initial_gmm(key: jax.Array, x: jax.Array, on: jax.Array) -> GMM:
    """Every point assigned to its nearest k-means++ seed."""
    k_max = on.shape[0]
    centres = kmeans_plus_plus(key, x, k_max)
    distance = jnp.where(on, squared_distances(x, centres), jnp.inf)
    resp = jax.nn.one_hot(distance.argmin(1), k_max, dtype=x.dtype)
    return maximization(resp, x, on)


def fit(key: jax.Array, x: jax.Array, k: jax.Array, k_max: int) -> GMM:
    """EM from k-means++ seeds with components k.. off, until the mean
    log-likelihood moves by less than TOLERANCE."""
    on = jnp.arange(k_max) < k

    def running(carry: EMState) -> jax.Array:
        _, previous, current, step = carry
        moving = jnp.abs(current - previous) > TOLERANCE
        return moving & (step < MAX_ITERATIONS)

    def em_step(carry: EMState) -> EMState:
        gmm, _, current, step = carry
        resp, total = expectation(gmm, x)
        return maximization(resp, x, on), current, total, step + 1

    inf = jnp.asarray(jnp.inf, x.dtype)
    start = (initial_gmm(key, x, on), -inf, inf, jnp.asarray(0))
    gmm, *_ = jax.lax.while_loop(running, em_step, start)
    return gmm


def silhouette(x: jax.Array, labels: jax.Array, k_max: int) -> jax.Array:
    """Mean silhouette coefficient of a hard clustering; a point alone in
    its cluster scores 0, as in scikit-learn."""
    distance = jnp.sqrt(jnp.maximum(squared_distances(x, x), 0.0))
    member = jax.nn.one_hot(labels, k_max, dtype=x.dtype)
    sizes = member.sum(0)
    totals = distance @ member
    own = sizes[labels]
    inner = jnp.take_along_axis(totals, labels[:, None], axis=1)[:, 0]
    a = inner / jnp.maximum(own - 1, 1)
    elsewhere = (member == 0) & (sizes > 0)
    b = jnp.where(elsewhere, totals / jnp.maximum(sizes, 1), jnp.inf).min(1)
    tiny = jnp.finfo(x.dtype).tiny
    s = (b - a) / jnp.maximum(jnp.maximum(a, b), tiny)
    return jnp.where((own > 1) & jnp.isfinite(b), s, 0.0).mean()


@functools.partial(jax.jit, static_argnames=("k_min", "k_max"))
def fit_gmm(
    key: jax.Array, x: jax.Array, k_min: int, k_max: int
) -> tuple[GMM, jax.Array, jax.Array]:
    """CENIE's fit: one mixture per K in [k_min, k_max], the one with the
    best silhouette score on a random subset kept; with its K and score."""
    fit_key, subset_key = jax.random.split(key)
    ks = jnp.arange(k_min, k_max + 1)
    keys = jax.random.split(fit_key, ks.shape[0])
    fit_k = functools.partial(fit, k_max=k_max)
    gmms = jax.vmap(fit_k, in_axes=(0, None, 0))(keys, x, ks)
    n = min(SILHOUETTE_POINTS, x.shape[0])
    subset = x[jax.random.choice(subset_key, x.shape[0], (n,), replace=False)]

    def score(gmm: GMM) -> jax.Array:
        labels = component_log_prob(gmm, subset).argmax(1)
        return silhouette(subset, labels, k_max)

    scores = jax.vmap(score)(gmms)
    best = scores.argmax()
    gmm = jax.tree.map(lambda leaf: leaf[best], gmms)
    return gmm, ks[best], scores[best]
