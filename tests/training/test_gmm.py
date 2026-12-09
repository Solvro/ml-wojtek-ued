import jax
import jax.numpy as jnp
import numpy as np
import pytest

from training.gmm import GMM, fit, fit_gmm, log_likelihood, silhouette


def blobs(k: int, n: int = 200, dim: int = 6, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centres = rng.normal(0.0, 10.0, (k, dim))
    points = [c + rng.normal(0.0, 1.0, (n, dim)) for c in centres]
    return np.concatenate(points).astype(np.float32)


def reference_silhouette(x: np.ndarray, labels: np.ndarray) -> float:
    """scikit-learn's definition, point by point."""
    distance = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
    scores = []
    for i, label in enumerate(labels):
        same = labels == label
        if same.sum() == 1:
            scores.append(0.0)
            continue
        a = distance[i, same].sum() / (same.sum() - 1)
        b = min(
            distance[i, labels == other].mean()
            for other in set(labels)
            if other != label
        )
        scores.append((b - a) / max(a, b))
    return float(np.mean(scores))


@pytest.mark.parametrize("k", [3, 5])
def test_the_silhouette_picks_the_number_of_blobs(k: int) -> None:
    gmm, chosen, score = fit_gmm(jax.random.key(0), jnp.asarray(blobs(k)), 2, 7)
    assert int(chosen) == k
    assert float(score) > 0.7
    weights = np.exp(np.asarray(gmm.log_weights))
    assert np.count_nonzero(weights) == k
    assert weights.sum() == pytest.approx(1.0, rel=1e-5)


def test_switched_off_components_keep_no_weight() -> None:
    x = jnp.asarray(blobs(2))
    gmm = fit(jax.random.key(0), x, jnp.asarray(2), 5)
    assert np.isneginf(np.asarray(gmm.log_weights[2:])).all()
    assert np.isfinite(np.asarray(log_likelihood(gmm, x))).all()


def test_log_likelihood_is_the_diagonal_gaussian_mixture_density() -> None:
    rng = np.random.default_rng(1)
    means = rng.normal(size=(2, 3))
    variances = rng.uniform(0.5, 2.0, (2, 3))
    weights = np.array([0.3, 0.7])
    x = rng.normal(size=(50, 3))
    density = sum(
        w
        * np.prod(np.exp(-((x - m) ** 2) / (2 * v)) / np.sqrt(2 * np.pi * v), 1)
        for w, m, v in zip(weights, means, variances, strict=True)
    )
    gmm = GMM(
        jnp.log(jnp.asarray(weights)),
        jnp.asarray(means),
        jnp.asarray(variances),
    )
    np.testing.assert_allclose(
        log_likelihood(gmm, jnp.asarray(x)), np.log(density), rtol=1e-4
    )


def test_points_off_the_data_are_less_likely() -> None:
    x = blobs(3)
    gmm, _, _ = fit_gmm(jax.random.key(0), jnp.asarray(x), 2, 5)
    near = log_likelihood(gmm, jnp.asarray(x[:50])).mean()
    far = log_likelihood(gmm, jnp.asarray(x[:50] + 50.0)).mean()
    assert far < near


def test_silhouette_matches_its_definition() -> None:
    x = blobs(3, n=20, seed=2)
    labels = np.random.default_rng(3).integers(0, 3, len(x))
    ours = silhouette(jnp.asarray(x), jnp.asarray(labels), 4)
    assert float(ours) == pytest.approx(reference_silhouette(x, labels), 1e-4)


def test_a_point_alone_in_its_cluster_scores_zero() -> None:
    x = np.array([[0.0], [0.1], [10.0]], np.float32)
    labels = np.array([0, 0, 1])
    ours = silhouette(jnp.asarray(x), jnp.asarray(labels), 3)
    expected = np.mean([(10.0 - 0.1) / 10.0, (9.9 - 0.1) / 9.9, 0.0])
    assert float(ours) == pytest.approx(expected, rel=1e-4)
