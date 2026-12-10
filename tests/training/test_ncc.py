import numpy as np
import pytest

from training.ncc import Ascent, entropy, project_simplex


@pytest.mark.parametrize(
    ("x", "floor", "expected"),
    [
        ([0.5, 0.5, 0.5], 0.0, [1 / 3, 1 / 3, 1 / 3]),
        ([2.0, 0.0, 0.0], 0.1, [0.8, 0.1, 0.1]),
        ([0.2, 0.3, 0.5], 0.05, [0.2, 0.3, 0.5]),
        ([1.0, 0.9, -4.0], 0.0, [0.55, 0.45, 0.0]),
    ],
)
def test_projection_of_known_points(
    x: list[float], floor: float, expected: list[float]
) -> None:
    np.testing.assert_allclose(project_simplex(np.array(x), floor), expected)


@pytest.mark.parametrize("seed", range(5))
def test_projection_is_the_nearest_point_of_the_truncated_simplex(
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    x, floor = rng.normal(0.0, 0.3, 50), 1e-3
    y = project_simplex(x, floor)
    assert y.sum() == pytest.approx(1.0)
    assert y.min() >= floor - 1e-12
    # optimality: one shift theta moves every entry above the floor, and an
    # entry held at the floor would have dropped below it
    free = y > floor + 1e-12
    theta = x[free] - y[free]
    np.testing.assert_allclose(theta, theta[0])
    assert np.all(x[~free] - floor <= theta[0] + 1e-12)


def ascend(
    scores: np.ndarray, steps: int, entropy_coef: float = 0.05
) -> np.ndarray:
    teacher = Ascent(0.1, entropy_coef, 1e-5)
    n = len(scores)
    y, m, v, powers = np.full(n, 1 / n), np.zeros(n), np.zeros(n), (1.0, 1.0)
    for _ in range(steps):
        y, m, v, powers = teacher.step(y, m, v, powers, scores)
    return y


def test_ascent_moves_mass_to_the_higher_scores() -> None:
    scores = np.array([0.0, 0.25, 0.1, 0.2])
    y = ascend(scores, 200)
    assert y.sum() == pytest.approx(1.0)
    np.testing.assert_array_equal(np.argsort(y), np.argsort(scores))


def test_equal_scores_keep_the_teacher_uniform() -> None:
    y = ascend(np.full(6, 0.2), 50)
    np.testing.assert_allclose(y, np.full(6, 1 / 6))


def test_the_entropy_term_spreads_the_mass() -> None:
    scores = np.array([0.0, 0.25, 0.1, 0.2])
    sharp, spread = ascend(scores, 200, 0.0), ascend(scores, 200, 1.0)
    assert entropy(spread) > entropy(sharp)
    assert spread.max() < sharp.max()


def test_entropy_of_the_uniform_distribution() -> None:
    assert entropy(np.full(8, 1 / 8)) == pytest.approx(np.log(8))
