"""RSDR (Jeong & Yang 2026, "Distributionally Robust Domain Randomization
with Learned Risk-Sensitive Dynamics Samplers", NeurIPS; the authors' code
github.com/jeongsukchul/risk-sensitive-domain-randomization, `gmmppo`): DR
from a Gaussian mixture over the `param` genome, mapped onto [0, 1] by a
tanh, fitted after every iteration by reverse KL to the tilted target
exp(`beta` J) on the box, J each level's command-tracking success. The fit
is the authors' GMMVI step (`make_gmm_update`): a MORE estimate of each
component's natural gradient, a trust-region component update, then a
weight update; component adaptation is off, as in theirs. The update reads
each draw's latent point, where theirs maps the genome back through an
arctanh clipped 1e-6 from the box's faces (`inv_bijector`): past that clip a
draw's density is read far too low, and the fit stretches the component
further into the tanh's saturation, until every genome sits on a corner."""

from typing import Any

import numpy as np
from scipy.linalg import cho_solve
from scipy.special import logsumexp

from hfield.level_space import PARAMS

# the authors' sampler (`create_gmm_network_and_state`, gmmvi.yaml)
COMPONENTS = 20
# means ~ N(0, INIT_SCALE^2 I), covariances INIT_SCALE^2 I, in the latent
# space whose tanh is the genome (networks.py's prior_scale)
INIT_SCALE = 0.1
TEMPERATURE = 1.0
WEIGHT_STEPSIZE = 1.0  # `initial_stepsize`, the weights' fixed step
COMPONENT_STEPSIZE = 1.0  # each component's starting KL bound
MIN_STEPSIZE, MAX_STEPSIZE = 1e-4, 1.0
STEPSIZE_INC, STEPSIZE_DEC = 1.1, 0.9
REGULARIZER = 1e-5  # the quadratic regression's starting l2 weight
LOGIT_FLOOR = -69.07  # the weight update's floor on its log-softmax logits
# the eta search (`_bracketing_search`)
SEARCH_STEPS = 1000
FIRST_BRACKET = (-20.0, 80.0)  # log eta before a component's first update
BRACKET = 3.0  # later: log of the last eta +- this
# the mixture the curriculum trace keeps each iteration (`rsdr_<name>`)
MIXTURE = ("log_weights", "means", "chols")


def to_box(z: np.ndarray) -> np.ndarray:
    return 0.5 * (np.tanh(z) + 1.0)


def log_jacobian(z: np.ndarray) -> np.ndarray:
    """log |dz / dx| at the genome x = to_box(z) of each row of z, summed
    over the dimensions; exact deep in the saturation, where x is 0 or 1."""
    a = np.abs(z)
    return np.sum(2.0 * (a + np.log1p(np.exp(-2.0 * a))) - np.log(2.0), -1)


def component_log_densities(
    means: np.ndarray, chols: np.ndarray, z: np.ndarray
) -> np.ndarray:
    """(K, n): each component's latent log-density at each row of z."""
    diffs = z[None] - means[:, None]  # (K, n, D)
    whitened = np.linalg.solve(chols, diffs.transpose(0, 2, 1))  # (K, D, n)
    logdet = np.sum(np.log(np.abs(np.diagonal(chols, axis1=1, axis2=2))), 1)
    const = -logdet - 0.5 * means.shape[1] * np.log(2 * np.pi)
    return -0.5 * np.sum(whitened**2, axis=1) + const[:, None]


def log_softmax(logits: np.ndarray, axis: int) -> np.ndarray:
    """Log-softmax over `axis`; all -inf where none is finite."""
    finite = np.isfinite(logits)
    shifted = np.where(finite, logits, -np.inf)
    with np.errstate(invalid="ignore"):
        out = shifted - logsumexp(shifted, axis=axis, keepdims=True)
    return np.where(finite.any(axis=axis, keepdims=True), out, -np.inf)


def floor_logits(logits: np.ndarray) -> np.ndarray:
    """The weight update's logits: finite ones floored at LOGIT_FLOOR, the
    rest -inf (its `_safe_log_softmax`)."""
    finite = np.isfinite(logits)
    return np.where(finite, np.maximum(logits, LOGIT_FLOOR), -np.inf)


def fit_quadratic(
    regularizer: float,
    z: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray,
    mean: np.ndarray,
    chol: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """The weighted least-squares quadratic fit of `targets` over z,
    whitened by the component (`fit_quadratic`): its negative Hessian and
    linear term in z."""
    dims = len(mean)
    valid = np.isfinite(targets)
    targets = np.where(valid, targets, 0.0)
    inv_chol = np.linalg.inv(chol)
    u = (z - mean) @ inv_chol.T
    rows, cols = np.triu_indices(dims)
    features = np.concatenate(
        [u[:, rows] * u[:, cols], u, np.ones((len(u), 1))], axis=1
    )
    weighted = (weights * valid)[:, None] * features
    reg = np.eye(features.shape[1]) * regularizer
    reg[-1, -1] = 0.0  # the constant is not regularized
    params = np.linalg.solve(weighted.T @ features + reg, weighted.T @ targets)
    upper = np.zeros((dims, dims))
    upper[rows, cols] = params[: len(rows)]
    quad = -upper - upper.T
    lin = params[len(rows) : len(rows) + dims]
    quad = inv_chol.T @ quad @ inv_chol
    return quad, inv_chol.T @ lin + quad @ mean


class Component:
    """One component's trust-region update in natural parameters
    (`apply_ng_update`): eta * old + (quad, lin), divided by eta."""

    def __init__(
        self,
        mean: np.ndarray,
        chol: np.ndarray,
        quad: np.ndarray,
        lin: np.ndarray,
    ) -> None:
        self.mean, self.quad, self.lin = mean, quad, lin
        self.inv_chol = np.linalg.inv(chol)
        self.precision = self.inv_chol.T @ self.inv_chol
        self.old_lin = self.precision @ mean
        logdet = 2 * np.sum(np.log(np.diag(chol)))
        self.const = logdet - len(mean)

    def step(self, eta: float) -> tuple[float, np.ndarray, np.ndarray] | None:
        """KL(new || old), the new mean and the new precision's inverse
        Cholesky factor at `eta`; None where the precision is not positive
        definite."""
        precision = (eta * self.precision + self.quad) / eta
        lin = (eta * self.old_lin + self.lin) / eta
        if not np.all(np.isfinite(precision)) or not np.all(np.isfinite(lin)):
            return None
        try:
            chol = np.linalg.cholesky(precision)
        except np.linalg.LinAlgError:
            return None
        mean = cho_solve((chol, True), lin)
        inv = np.linalg.inv(chol)
        logdet = -2 * np.sum(np.log(np.diag(chol)))
        trace = np.sum((inv @ self.inv_chol.T) ** 2)
        mahal = np.sum((self.inv_chol @ (self.mean - mean)) ** 2)
        return 0.5 * (self.const - logdet + trace + mahal), mean, inv

    def kl(self, log_eta: float) -> float:
        out = self.step(float(np.exp(log_eta)))
        return np.inf if out is None else out[0]

    def search(self, bound: float, last_eta: float) -> tuple[float, float]:
        """The authors' bisection on log eta for KL ~= `bound`: (lower,
        upper) eta, equal when it settled (`_bracketing_search`)."""
        lower, upper = (
            FIRST_BRACKET
            if last_eta < 0
            else (
                max(0.0, np.log(last_eta) - BRACKET),
                np.log(last_eta) + BRACKET,
            )
        )
        eta, kl, satisfied = 0.5 * (lower + upper), -1000.0, False
        for _ in range(SEARCH_STEPS):
            gap = min(np.exp(upper) - np.exp(eta), np.exp(eta) - np.exp(lower))
            close = abs(bound - kl) < 0.1 * bound
            if gap < 0.1 or (close and not np.isnan(kl)):
                break
            kl = self.kl(eta)
            if abs(bound - kl) < 0.1 * bound:
                lower = upper = eta
                continue
            if bound > kl:
                upper, satisfied = eta, True
            else:
                lower, satisfied = eta, False
            eta = 0.5 * (upper + lower)
        if satisfied:
            lower = upper
        return float(np.exp(lower)), float(np.exp(upper))

    def update(
        self, bound: float, last_eta: float
    ) -> tuple[np.ndarray, np.ndarray, float, float] | None:
        """The new mean and Cholesky factor, the step's KL and its eta;
        None when the search or the step failed (the component stays)."""
        lower, upper = self.search(bound, last_eta)
        if lower != upper:
            return None
        eta = max(lower, TEMPERATURE)
        out = self.step(eta)
        if out is None or not np.isfinite(out[0]):
            return None
        kl, mean, inv = out
        try:
            chol = np.linalg.cholesky(inv.T @ inv)
        except np.linalg.LinAlgError:
            return None
        return mean, chol, float(kl), eta


class Rsdr:
    """The training distribution over the `param` genome (the noise seed
    stays uniform) and its GMMVI update after every iteration."""

    def __init__(self, beta: float, rng: np.random.Generator) -> None:
        dims = len(PARAMS)
        self.beta = beta
        self.means = INIT_SCALE * rng.standard_normal((COMPONENTS, dims))
        self.chols = np.tile(INIT_SCALE * np.eye(dims), (COMPONENTS, 1, 1))
        self.log_weights = np.full(COMPONENTS, -np.log(COMPONENTS))
        self.stepsizes = np.full(COMPONENTS, COMPONENT_STEPSIZE)
        self.regularizers = np.full(COMPONENTS, REGULARIZER)
        self.etas = np.full(COMPONENTS, -1.0)  # -1: no successful update
        # each component's last two rewards (`reward_history[-2:]`)
        self.rewards = np.full((COMPONENTS, 2), -np.inf)

    FIELDS = (
        "means",
        "chols",
        "log_weights",
        "stepsizes",
        "regularizers",
        "etas",
        "rewards",
    )

    def state(self) -> dict[str, np.ndarray]:
        return {name: getattr(self, name).copy() for name in self.FIELDS}

    def restore(self, state: dict[str, np.ndarray]) -> None:
        for name in self.FIELDS:
            setattr(self, name, state[name].copy())

    def sample(
        self, rng: np.random.Generator, n: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """n latent draws (their genomes are `to_box` of them) and the
        component each was drawn from."""
        comps = rng.choice(COMPONENTS, n, p=np.exp(self.log_weights))
        noise = rng.standard_normal((n, self.means.shape[1]))
        z = self.means[comps] + np.einsum(
            "nij,nj->ni", self.chols[comps], noise
        )
        return z, comps

    def log_density(self, z: np.ndarray) -> np.ndarray:
        """The log-density on the box of the genome of each row of z."""
        comp = component_log_densities(self.means, self.chols, z)
        mixture = logsumexp(comp + self.log_weights[:, None], axis=0)
        return mixture + log_jacobian(z)

    def background(self, z: np.ndarray, comps: np.ndarray) -> np.ndarray:
        """The density the samples came from: the drawn components weighted
        by their counts (`get_newest_samples`)."""
        counts = np.bincount(comps, minlength=COMPONENTS)
        used = counts > 0
        comp = component_log_densities(self.means[used], self.chols[used], z)
        share = np.log(counts[used] / counts.sum())
        return logsumexp(comp + share[:, None], axis=0)

    def update(
        self, z: np.ndarray, comps: np.ndarray, success: np.ndarray
    ) -> dict[str, float]:
        """One GMMVI step on the iteration's latent draws `z` (n, dims),
        from the current mixture by components `comps`, and the success
        rates of their genomes; the logged stats."""
        target = self.beta * np.asarray(success, dtype=float)
        background = self.background(z, comps)
        log_q = self.log_density(z)
        self.adapt_stepsizes()
        kls = self.update_components(z, target - log_q, background)
        self.update_weights(z, target, background)
        return self.stats(to_box(z), success, log_q, kls)

    def adapt_stepsizes(self) -> None:
        """Each component's KL bound shrinks unless its reward improved
        (`update_component_stepsize_adaptive`)."""
        worse = self.rewards[:, 0] >= self.rewards[:, 1]
        self.stepsizes = np.where(
            worse,
            np.maximum(STEPSIZE_DEC * self.stepsizes, MIN_STEPSIZE),
            np.minimum(STEPSIZE_INC * self.stepsizes, MAX_STEPSIZE),
        )

    def update_components(
        self, z: np.ndarray, log_ratios: np.ndarray, background: np.ndarray
    ) -> list[float]:
        """MORE (`get_more_expected_hessian_and_grad`) and the trust-region
        step of every component; the successful steps' KLs."""
        comp = component_log_densities(self.means, self.chols, z)
        weights = np.exp(log_softmax(comp - background[None], axis=1))
        kls = []
        for k in range(COMPONENTS):
            out = self.step_component(k, z, log_ratios, weights[k])
            if out is None:
                self.regularizers[k] = min(1e-6, 10 * self.regularizers[k])
                self.etas[k] = -1.0
                continue
            self.means[k], self.chols[k], kl, self.etas[k] = out
            self.regularizers[k] = max(0.5 * self.regularizers[k], REGULARIZER)
            kls.append(kl)
        return kls

    def step_component(
        self,
        k: int,
        z: np.ndarray,
        log_ratios: np.ndarray,
        weights: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float, float] | None:
        try:
            quad, lin = fit_quadratic(
                self.regularizers[k],
                z,
                log_ratios,
                weights,
                self.means[k],
                self.chols[k],
            )
        except np.linalg.LinAlgError:
            return None
        component = Component(self.means[k], self.chols[k], quad, lin)
        return component.update(self.stepsizes[k], self.etas[k])

    def update_weights(
        self, z: np.ndarray, target: np.ndarray, background: np.ndarray
    ) -> None:
        """The weights' step on each component's expected log-ratio
        (`get_expected_log_ratios_and_update`), after the components'."""
        log_ratios = target - TEMPERATURE * self.log_density(z)
        finite = np.isfinite(log_ratios)
        log_ratios = np.where(finite, log_ratios, 0.0)
        comp = component_log_densities(self.means, self.chols, z)
        logits = comp - background[None]
        weights = np.exp(log_softmax(floor_logits(logits), 1)) * finite[None]
        expected = weights @ log_ratios
        reward = TEMPERATURE * self.log_weights + expected
        self.rewards = np.stack([self.rewards[:, 1], reward], axis=1)
        step = self.log_weights + WEIGHT_STEPSIZE / TEMPERATURE * expected
        self.log_weights = log_softmax(floor_logits(step), axis=0)

    def stats(
        self,
        x: np.ndarray,
        success: np.ndarray,
        log_q: np.ndarray,
        kls: list[float],
    ) -> dict[str, Any]:
        """The update's logged stats; the genome moments are the
        iteration's levels', drawn before it."""
        weights = np.exp(self.log_weights)
        names = [p.name for p in PARAMS]
        return {
            "rsdr/train_success": float(np.mean(success)),
            # KL(sampler || uniform) on the box, estimated on its draws
            "rsdr/kl_to_uniform": float(np.mean(log_q)),
            "rsdr/updated": len(kls),
            "rsdr/kl_step": float(np.mean(kls)) if kls else 0.0,
            "rsdr/stepsize": float(np.mean(self.stepsizes)),
            "rsdr/weight_entropy": float(
                -np.sum(weights * np.where(weights > 0, self.log_weights, 0))
            ),
            **{
                f"rsdr/mean/{n}": float(m)
                for n, m in zip(names, x.mean(axis=0), strict=True)
            },
            **{
                f"rsdr/std/{n}": float(s)
                for n, s in zip(names, x.std(axis=0), strict=True)
            },
        }
