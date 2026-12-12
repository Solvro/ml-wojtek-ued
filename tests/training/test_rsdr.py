from collections.abc import Callable

import numpy as np
import pytest
from scipy import stats
from scipy.special import logsumexp

from hfield.level_space import PARAMS
from training import rsdr
from training.rsdr import (
    COMPONENTS,
    INIT_SCALE,
    REGULARIZER,
    Component,
    Rsdr,
    fit_quadratic,
    to_box,
)

DIMS = len(PARAMS)


def drive(
    sampler: Rsdr,
    success: Callable[[np.ndarray], np.ndarray],
    updates: int,
    seed: int = 0,
) -> np.ndarray:
    """`updates` steps on 256 draws scored by `success`; the last draws."""
    rng = np.random.default_rng(seed)
    for _ in range(updates):
        z, comps = sampler.sample(rng, 256)
        sampler.update(z, comps, success(to_box(z)))
    return to_box(sampler.sample(rng, 4096)[0])


def test_it_starts_as_the_authors_narrow_mixture_at_the_box_centre() -> None:
    sampler = Rsdr(-20.0, np.random.default_rng(0))
    assert sampler.means.shape == (COMPONENTS, DIMS)
    np.testing.assert_allclose(np.exp(sampler.log_weights), 1 / COMPONENTS)
    np.testing.assert_array_equal(sampler.chols[3], INIT_SCALE * np.eye(DIMS))
    assert np.abs(sampler.means).max() < 5 * INIT_SCALE
    z, comps = sampler.sample(np.random.default_rng(1), 4096)
    x = to_box(z)
    assert x.shape == (4096, DIMS) and set(comps) <= set(range(COMPONENTS))
    assert np.abs(x.mean(axis=0) - 0.5).max() < 0.05
    assert (x.std(axis=0) < 0.1).all()


def test_its_box_density_is_the_latent_mixture_through_the_tanh() -> None:
    sampler = Rsdr(-20.0, np.random.default_rng(0))
    sampler.chols[:] = 0.6 * np.eye(DIMS)
    sampler.log_weights = np.log(
        np.random.default_rng(2).dirichlet(np.ones(COMPONENTS))
    )
    z = np.random.default_rng(3).normal(0, 0.8, (50, DIMS))
    cov = 0.36 * np.eye(DIMS)
    latent = sum(
        np.exp(w) * stats.multivariate_normal(m, cov).pdf(z)
        for w, m in zip(sampler.log_weights, sampler.means, strict=True)
    )
    # x = (tanh(z) + 1) / 2: dz/dx = 2 / (1 - tanh(z)^2) per dimension
    jacobian = np.prod(2 / (1 - np.tanh(z) ** 2), axis=1)
    np.testing.assert_allclose(
        sampler.log_density(z), np.log(latent * jacobian), rtol=1e-6
    )


def test_its_density_stays_exact_deep_in_the_tanhs_saturation() -> None:
    # draws whose genomes are exactly 0 or 1: read back from the genome
    # (the authors' clipped arctanh) they would land 7.25 out, at a
    # density hundreds of nats too low, and the update would chase them
    sampler = Rsdr(-20.0, np.random.default_rng(0))
    sampler.means[0] = 20.0
    sampler.chols[0] = 10.0 * np.eye(DIMS)
    z = np.random.default_rng(3).normal(20.0, 10.0, (50, DIMS))
    z[:, 0] = 30.0
    assert (to_box(z[:, 0]) == 1.0).all()
    covs = np.einsum("kij,klj->kil", sampler.chols, sampler.chols)
    latent = np.array(
        [
            stats.multivariate_normal(sampler.means[k], covs[k]).logpdf(z)
            for k in range(COMPONENTS)
        ]
    )
    # dz/dx = 2 cosh(z)^2 per dimension
    jacobian = np.sum(np.log(2.0) + 2.0 * np.log(np.cosh(z)), axis=1)
    mixture = logsumexp(latent + sampler.log_weights[:, None], axis=0)
    np.testing.assert_allclose(
        sampler.log_density(z), mixture + jacobian, rtol=1e-9
    )


def test_the_quadratic_fit_recovers_an_exact_quadratic() -> None:
    rng = np.random.default_rng(0)
    root = rng.normal(size=(DIMS, DIMS))
    hessian = root @ root.T + np.eye(DIMS)
    lin = rng.normal(size=DIMS)
    z = rng.normal(0.3, 1.0, (400, DIMS))
    targets = -0.5 * np.einsum("ni,ij,nj->n", z, hessian, z) + z @ lin + 2.0
    mean, chol = np.full(DIMS, 0.3), 0.5 * np.eye(DIMS)
    quad, fitted = fit_quadratic(
        0.0, z, targets, rng.uniform(0.5, 1, 400), mean, chol
    )
    np.testing.assert_allclose(quad, hessian, atol=1e-6)
    np.testing.assert_allclose(fitted, lin, atol=1e-6)


def test_a_component_step_keeps_to_its_kl_bound() -> None:
    rng = np.random.default_rng(0)
    mean, chol = rng.normal(size=DIMS), 0.3 * np.eye(DIMS)
    # a target far from the component: an unbounded step would jump
    quad, lin = 50 * np.eye(DIMS), 50 * np.full(DIMS, 3.0)
    component = Component(mean, chol, quad, lin)
    out = component.update(0.05, -1.0)
    assert out is not None
    new_mean, new_chol, kl, eta = out
    assert kl == pytest.approx(0.05, rel=0.1) and eta >= 1.0
    # the closed form of KL(new || old)
    old_cov, new_cov = chol @ chol.T, new_chol @ new_chol.T
    inv = np.linalg.inv(old_cov)
    diff = new_mean - mean
    closed = 0.5 * (
        np.trace(inv @ new_cov)
        + diff @ inv @ diff
        - DIMS
        + np.log(np.linalg.det(old_cov) / np.linalg.det(new_cov))
    )
    assert kl == pytest.approx(closed, rel=1e-6)
    assert np.linalg.norm(new_mean - 3.0) < np.linalg.norm(mean - 3.0)


def test_a_step_inside_the_bound_stops_where_the_authors_search_does() -> None:
    mean, chol = np.zeros(DIMS), 0.3 * np.eye(DIMS)
    component = Component(mean, chol, 1e-3 * np.eye(DIMS), np.zeros(DIMS))
    # every bisection point keeps inside the bound: upper falls 80 -> 30
    # -> 5, then eta -7.5 sits closer than 0.1 to the lower end and the
    # search stops at log eta 5, as `_bracketing_search` does
    out = component.update(1.0, -1.0)
    assert out is not None
    *_, kl, eta = out
    assert eta == pytest.approx(np.exp(5.0)) and kl < 1e-6


@pytest.mark.parametrize(
    ("beta", "mean", "std"),
    [
        # exp(-20 (1 - x0)) on [0, 1]: mean 0.95, std 0.05
        (-20.0, 0.95, 0.05),
        # risk-neutral: the uniform box
        (0.0, 0.5, 0.289),
    ],
)
def test_it_reaches_the_tilted_target(
    beta: float, mean: float, std: float
) -> None:
    sampler = Rsdr(beta, np.random.default_rng(0))
    x = drive(sampler, lambda x: 1.0 - x[:, 0], 40)
    assert x[:, 0].mean() == pytest.approx(mean, abs=0.02)
    assert x[:, 0].std() == pytest.approx(std, abs=0.02)
    # the other parameters do not change success: uniform
    np.testing.assert_allclose(x[:, 1:].mean(axis=0), 0.5, atol=0.03)
    np.testing.assert_allclose(x[:, 1:].std(axis=0), 0.289, atol=0.03)


def test_the_first_update_shrinks_every_kl_bound() -> None:
    # no reward yet: -inf >= -inf counts as no improvement, as the
    # authors' `update_component_stepsize_adaptive`
    sampler = Rsdr(-20.0, np.random.default_rng(0))
    z, comps = sampler.sample(np.random.default_rng(1), 256)
    x = to_box(z)
    out = sampler.update(z, comps, 1.0 - x[:, 0])
    np.testing.assert_allclose(sampler.stepsizes, 0.9)
    assert np.isfinite(sampler.rewards[:, 1]).all()
    assert np.isinf(sampler.rewards[:, 0]).all()
    assert out["rsdr/updated"] == COMPONENTS
    assert out["rsdr/train_success"] == pytest.approx(np.mean(1 - x[:, 0]))
    assert out["rsdr/kl_to_uniform"] > 5  # the narrow start
    names = {f"rsdr/{s}/{p.name}" for s in ("mean", "std") for p in PARAMS}
    assert names <= set(out)


def test_a_failed_fit_keeps_its_component(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sampler = Rsdr(-20.0, np.random.default_rng(0))
    means, chols = sampler.means.copy(), sampler.chols.copy()

    def singular(*_: object) -> None:
        raise np.linalg.LinAlgError

    monkeypatch.setattr(rsdr, "fit_quadratic", singular)
    z, comps = sampler.sample(np.random.default_rng(1), 256)
    out = sampler.update(z, comps, 1.0 - to_box(z)[:, 0])
    assert out["rsdr/updated"] == 0 and out["rsdr/kl_step"] == 0.0
    np.testing.assert_array_equal(sampler.means, means)
    np.testing.assert_array_equal(sampler.chols, chols)
    # the authors' regularizer after a failure: min(1e-6, 10 x)
    np.testing.assert_allclose(
        sampler.regularizers, min(1e-6, 10 * REGULARIZER)
    )
    assert (sampler.etas == -1).all()
    # the weights still step
    assert not np.allclose(np.exp(sampler.log_weights), 1 / COMPONENTS)


def test_its_state_round_trips() -> None:
    sampler = Rsdr(-20.0, np.random.default_rng(0))
    drive(sampler, lambda x: 1.0 - x[:, 0], 3)
    saved = sampler.state()
    copy = Rsdr(-20.0, np.random.default_rng(9))
    copy.restore(saved)
    for name in Rsdr.FIELDS:
        np.testing.assert_array_equal(getattr(copy, name), saved[name])
    a = drive(sampler, lambda x: x[:, 1], 2, seed=5)
    b = drive(copy, lambda x: x[:, 1], 2, seed=5)
    np.testing.assert_array_equal(a, b)
    # the saved state is a copy, not the live arrays
    assert not np.array_equal(saved["means"], sampler.means)
