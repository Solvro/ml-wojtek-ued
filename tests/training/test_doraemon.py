import numpy as np
import pytest
from scipy import integrate, stats

from hfield.level_space import PARAMS
from training.doraemon import (
    Doraemon,
    Problem,
    Update,
    beta_entropy,
    beta_kl,
    shape_bounds,
    start,
)

FLAT = np.array([p.flat for p in PARAMS])


def gradient(f, z: np.ndarray, h: float = 1e-6) -> np.ndarray:
    """Central differences of a scalar f at z."""
    out = np.zeros_like(z)
    for i in range(len(z)):
        step = np.zeros_like(z)
        step[i] = h
        out[i] = (f(z + step) - f(z - step)) / (2 * h)
    return out


def test_entropy_and_kl_match_the_beta_integrals() -> None:
    a, b = np.array([2.0, 0.7]), np.array([5.0, 1.3])
    assert beta_entropy(a, b) == pytest.approx(
        sum(stats.beta(*ab).entropy() for ab in zip(a, b, strict=True))
    )
    p, q = stats.beta(2.0, 5.0), stats.beta(3.0, 3.0)
    kl, _ = integrate.quad(
        lambda x: p.pdf(x) * np.log(p.pdf(x) / q.pdf(x)), 0, 1
    )
    assert beta_kl(*[np.array([v]) for v in (2.0, 5.0, 3.0, 3.0)]) == (
        pytest.approx(kl, rel=1e-6)
    )
    assert beta_kl(a, b, a, b) == pytest.approx(0.0, abs=1e-12)


def test_start_sits_at_flat_with_the_authors_variance() -> None:
    a, b = start(FLAT, 100.0)
    var = a * b / ((a + b) ** 2 * (a + b + 1))
    np.testing.assert_allclose(var, 1 / (4 * 201))
    edge = FLAT == 0
    # interior flat values: the mean; flat at 0: shape 1 there, mode at 0
    np.testing.assert_allclose((a / (a + b))[~edge], FLAT[~edge])
    np.testing.assert_array_equal(a[edge], 1.0)
    np.testing.assert_array_equal(a[FLAT == 0.5], 100.0)
    # the centre gets the authors' default start and range
    centre = start(np.full(3, 0.5), 100.0)
    np.testing.assert_array_equal(centre, np.full((2, 3), 100.0))
    assert shape_bounds(*centre, 100.0) == (1.0, 110.0)
    low, high = shape_bounds(a, b, 100.0)
    assert low < a.min() and high > max(a.max(), b.max())


def make_problem(success: np.ndarray, seed: int = 0) -> Problem:
    teacher = Doraemon(100.0, 0.005, 0.5)
    x = teacher.sample(np.random.default_rng(seed), len(success))
    return Problem(teacher, x, success)


def test_gradients_match_finite_differences() -> None:
    rng = np.random.default_rng(1)
    problem = make_problem(rng.random(64))
    z = problem.z(problem.a, problem.b) + rng.normal(0, 0.05, 16)
    np.testing.assert_allclose(
        problem.negative_entropy(z)[1],
        gradient(lambda v: problem.negative_entropy(v)[0], z),
        rtol=1e-4,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        problem.kl_jac(z), gradient(problem.kl, z), rtol=1e-4, atol=1e-7
    )
    np.testing.assert_allclose(
        problem.estimate_jac(z),
        gradient(problem.estimate, z),
        rtol=1e-4,
        atol=1e-7,
    )


def test_variables_round_trip_and_the_start_estimates_the_raw_rate() -> None:
    success = np.linspace(0, 1, 32)
    problem = make_problem(success)
    z = problem.z(problem.a, problem.b)
    np.testing.assert_allclose(
        np.concatenate(problem.params(z)),
        np.concatenate([problem.a, problem.b]),
    )
    assert problem.estimate(z) == pytest.approx(success.mean())
    assert problem.kl(z) == pytest.approx(0.0, abs=1e-9)


def test_no_update_before_the_success_rate_first_reaches_the_bound() -> None:
    teacher = Doraemon(100.0, 0.005, 0.5)
    before = teacher.state()
    x = teacher.sample(np.random.default_rng(0), 64)
    stats_ = teacher.update(x, np.full(64, 0.4))
    assert stats_["doraemon/update"] == Update.SKIPPED
    assert stats_["doraemon/kl_step"] == 0.0
    np.testing.assert_array_equal(teacher.a, before[0])
    assert not teacher.reached


def test_a_successful_batch_grows_the_entropy_within_the_trust_region() -> None:
    teacher = Doraemon(100.0, 0.005, 0.5)
    entropy = beta_entropy(teacher.a, teacher.b)
    x = teacher.sample(np.random.default_rng(0), 256)
    stats_ = teacher.update(x, np.ones(256))
    assert stats_["doraemon/update"] == Update.STEP and teacher.reached
    assert stats_["doraemon/entropy"] > entropy
    assert 0 < stats_["doraemon/kl_step"] <= 0.005 + 1e-6
    assert stats_["doraemon/est_success"] >= 0.5 - 1e-4
    # the step widens every gap / block / roughness Beta off flat
    edge = FLAT == 0
    assert np.all((teacher.a / (teacher.a + teacher.b))[edge] > 0.0366)


def test_a_batch_below_the_bound_moves_toward_its_successes() -> None:
    teacher = Doraemon(100.0, 0.005, 0.5)
    teacher.reached = True
    rng = np.random.default_rng(0)
    x = teacher.sample(rng, 256)
    # only the levels nearest flat in gap width succeed
    gap = [p.name for p in PARAMS].index("gap_width_m")
    success = (x[:, gap] < np.quantile(x[:, gap], 0.3)).astype(float)
    mean = teacher.a / (teacher.a + teacher.b)
    stats_ = teacher.update(x, success)
    assert stats_["doraemon/update"] in (Update.RECOVERED, Update.BACKUP)
    assert stats_["doraemon/est_success"] > success.mean()
    assert (teacher.a / (teacher.a + teacher.b))[gap] < mean[gap]
    assert stats_["doraemon/kl_step"] <= 0.005 + 1e-6


def test_state_restores_the_beta_and_the_reached_flag() -> None:
    teacher = Doraemon(100.0, 0.005, 0.5)
    x = teacher.sample(np.random.default_rng(0), 64)
    teacher.update(x, np.ones(64))
    saved = teacher.state()
    other = Doraemon(100.0, 0.005, 0.5)
    other.restore(saved)
    np.testing.assert_array_equal(other.a, teacher.a)
    np.testing.assert_array_equal(other.b, teacher.b)
    assert other.reached
    rng_a, rng_b = np.random.default_rng(3), np.random.default_rng(3)
    np.testing.assert_array_equal(
        teacher.sample(rng_a, 4), other.sample(rng_b, 4)
    )


def test_stats_name_every_param() -> None:
    teacher = Doraemon(100.0, 0.005, 0.5)
    x = teacher.sample(np.random.default_rng(0), 8)
    stats_ = teacher.update(x, np.zeros(8))
    for p in PARAMS:
        assert 0 < stats_[f"doraemon/mean/{p.name}"] < 1
        assert stats_[f"doraemon/std/{p.name}"] == pytest.approx(
            np.sqrt(1 / (4 * 201))
        )
