"""DORAEMON (Tiboni et al. 2024, "Domain Randomization via Entropy
Maximization", ICLR; the authors' code github.com/gabrieletiboni/doraemon):
an independent Beta over [0, 1] per `param` level parameter, whose entropy
grows by steps of KL <= `kl_bound` while the student's estimated success
rate under it stays >= `success`. The step mirrors their `DORAEMON.step`
with the flags of every paper run (`train_until_lb`,
`hard_performance_constraint`)."""

from collections.abc import Callable
from enum import IntEnum
from typing import Any

import numpy as np
from scipy.optimize import NonlinearConstraint, brentq, minimize
from scipy.special import betaln, digamma, polygamma

from hfield.level_space import PARAMS

# the authors' trust-constr options and tolerances
OPTIONS = {"gtol": 1e-4, "xtol": 1e-6}
SUCCESS_SLACK = 1e-4  # the solver's success bound sits this far below
BACKUP_SLACK = 1e-5  # the backup's trust region stays this far inside
# a sample this close to 0 or 1 is read there: keeps its log-density finite
EDGE = 1e-12


class Update(IntEnum):
    """An update's outcome, numbered as the authors log it ("update")."""

    SKIPPED = -1  # the success rate has never reached `success` yet
    STEP = 0  # the current distribution is feasible: entropy step
    RECOVERED = 1  # the backup found a feasible start: entropy step from it
    BACKUP = -2  # nothing feasible in the trust region: its most successful
    FAILED = -3  # the backup's solver failed: unchanged


def beta_entropy(a: np.ndarray, b: np.ndarray) -> float:
    return float(
        np.sum(
            betaln(a, b)
            - (a - 1) * digamma(a)
            - (b - 1) * digamma(b)
            + (a + b - 2) * digamma(a + b)
        )
    )


def entropy_grad(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    shared = (a + b - 2) * polygamma(1, a + b)
    return (
        shared - (a - 1) * polygamma(1, a),
        shared - (b - 1) * polygamma(1, b),
    )


def beta_kl(
    a1: np.ndarray, b1: np.ndarray, a2: np.ndarray, b2: np.ndarray
) -> float:
    """KL(Beta(a1, b1) || Beta(a2, b2)), summed over the dimensions."""
    return float(
        np.sum(
            betaln(a2, b2)
            - betaln(a1, b1)
            + (a1 - a2) * digamma(a1)
            + (b1 - b2) * digamma(b1)
            + (a2 - a1 + b2 - b1) * digamma(a1 + b1)
        )
    )


def kl_grad(
    a1: np.ndarray, b1: np.ndarray, a2: np.ndarray, b2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """d KL(Beta(a1, b1) || Beta(a2, b2)) / d(a2, b2)."""
    old, new = digamma(a1 + b1), digamma(a2 + b2)
    return (
        digamma(a2) - new - digamma(a1) + old,
        digamma(b2) - new - digamma(b1) + old,
    )


def log_density(x: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Each sample's (rows of x) log-density, summed over dimensions."""
    x = np.clip(x, EDGE, 1 - EDGE)
    return ((a - 1) * np.log(x) + (b - 1) * np.log1p(-x) - betaln(a, b)).sum(
        axis=1
    )


def edge_shape(var: float) -> float:
    """b of the Beta(1, b) with variance `var`."""
    return brentq(lambda b: b / ((b + 1) ** 2 * (b + 2)) - var, 1.0, 1 / var)


def start(mean: np.ndarray, init: float) -> tuple[np.ndarray, np.ndarray]:
    """The authors' starting Beta off the box centre
    (`get_starting_beta_parameters`): mean `mean`, the variance of
    Beta(init, init). Their moments have no Beta for a mean on an edge
    (flat terrain: no roughness, gaps or blocks); there the Beta has shape
    1 on that edge, its mode on it, at the same variance."""
    var = 1 / (4 * (2 * init + 1))
    mean = np.asarray(mean, dtype=float)
    edge = mean * (1 - mean) <= var
    k = np.where(edge, 0.0, mean * (1 - mean) / var - 1)
    a, b = mean * k, (1 - mean) * k
    wide = edge_shape(var)
    a = np.where(edge, np.where(mean < 0.5, 1.0, wide), a)
    b = np.where(edge, np.where(mean < 0.5, wide, 1.0), b)
    return a, b


def shape_bounds(
    a: np.ndarray, b: np.ndarray, init: float
) -> tuple[float, float]:
    """The authors' range of a and b for a start off the centre
    (`beta_param_bounds`): the start's, 10 % wider, within [<= 1, >= init +
    10]; a start at the centre gets their default [1, init + 10]."""
    lo = float(min(a.min(), b.min()))
    hi = float(max(a.max(), b.max()))
    margin = 0.1 * (hi - lo)
    return min(1.0, max(0.0, lo - margin)), max(init + 10, hi + margin)


class Problem:
    """One update's optimisation in the authors' variables: z per shape
    parameter, a or b = low + (high - low) sigmoid(z); `x` the iteration's
    levels' parameters, drawn from Beta(a, b), and `success` each one's
    success rate."""

    def __init__(
        self,
        teacher: "Doraemon",
        x: np.ndarray,
        success: np.ndarray,
    ) -> None:
        self.teacher = teacher
        self.a, self.b = teacher.a, teacher.b
        self.x, self.success = x, success
        self.drawn = log_density(x, self.a, self.b)
        self.dims = len(self.a)

    def params(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        low, high = self.teacher.low, self.teacher.high
        shape = low + (high - low) / (1 + np.exp(-z))
        return shape[: self.dims], shape[self.dims :]

    def z(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        low, high = self.teacher.low, self.teacher.high
        shape = np.concatenate([a, b])
        return -np.log((high - low) / (shape - low) - 1)

    def chain(
        self, z: np.ndarray, grads: tuple[np.ndarray, np.ndarray]
    ) -> np.ndarray:
        """A gradient in (a, b) as one in z."""
        low, high = self.teacher.low, self.teacher.high
        sig = 1 / (1 + np.exp(-z))
        return np.concatenate(grads) * (high - low) * sig * (1 - sig)

    def negative_entropy(self, z: np.ndarray) -> tuple[float, np.ndarray]:
        """KL(Beta(a, b) || uniform), the authors' objective."""
        a, b = self.params(z)
        grad = entropy_grad(a, b)
        return -beta_entropy(a, b), -self.chain(z, grad)

    def kl(self, z: np.ndarray) -> float:
        """KL(current || proposed): the authors' trust region."""
        return beta_kl(self.a, self.b, *self.params(z))

    def kl_jac(self, z: np.ndarray) -> np.ndarray:
        a, b = self.params(z)
        return self.chain(z, kl_grad(self.a, self.b, a, b))

    def weighted(self, z: np.ndarray) -> np.ndarray:
        a, b = self.params(z)
        weights = np.exp(log_density(self.x, a, b) - self.drawn)
        return weights * self.success

    def estimate(self, z: np.ndarray) -> float:
        """The importance-sampled success rate under the proposed Beta."""
        return float(np.mean(self.weighted(z)))

    def estimate_jac(self, z: np.ndarray) -> np.ndarray:
        a, b = self.params(z)
        weighted = self.weighted(z)[:, None]
        x = np.clip(self.x, EDGE, 1 - EDGE)
        both = digamma(a + b)
        da = np.mean(weighted * (np.log(x) - digamma(a) + both), axis=0)
        db = np.mean(weighted * (np.log1p(-x) - digamma(b) + both), axis=0)
        return self.chain(z, (da, db))

    def trust_region(self, bound: float) -> NonlinearConstraint:
        return NonlinearConstraint(
            self.kl, -np.inf, bound, jac=self.kl_jac, keep_feasible=True
        )

    def success_bound(self) -> NonlinearConstraint:
        return NonlinearConstraint(
            self.estimate,
            self.teacher.success - SUCCESS_SLACK,
            np.inf,
            jac=self.estimate_jac,
            keep_feasible=True,
        )

    def backup(self, z0: np.ndarray) -> np.ndarray | None:
        """The most successful distribution in the trust region
        (`get_feasible_starting_distr`), None when its solver fails."""

        def objective(z: np.ndarray) -> tuple[float, np.ndarray]:
            return -self.estimate(z), -self.estimate_jac(z)

        bound = self.teacher.kl_bound - BACKUP_SLACK
        result = solve(objective, z0, [self.trust_region(bound)])
        return result.x if result.success else None

    def entropy_step(self, z0: np.ndarray) -> np.ndarray:
        """The most entropic distribution in the trust region whose
        estimated success stays >= `success`, from `z0`; `z0` again when
        the solver ends unsuccessful and its point is infeasible or no
        better."""
        constraints = [
            self.trust_region(self.teacher.kl_bound),
            self.success_bound(),
        ]
        result = solve(self.negative_entropy, z0, constraints)
        if result.success:
            return result.x
        feasible = all(c.lb <= c.fun(result.x) <= c.ub for c in constraints)
        if feasible and result.fun < self.negative_entropy(z0)[0]:
            return result.x
        return z0


def solve(
    objective: Callable[[np.ndarray], tuple[float, np.ndarray]],
    z0: np.ndarray,
    constraints: list[NonlinearConstraint],
) -> Any:
    return minimize(
        objective,
        z0,
        method="trust-constr",
        jac=True,
        constraints=constraints,
        options=OPTIONS,
    )


class Doraemon:
    """The training distribution over the `param` genome (the noise seed
    stays uniform) and its update after every iteration."""

    def __init__(self, init: float, kl_bound: float, success: float) -> None:
        flat = np.array([p.flat for p in PARAMS])
        self.a, self.b = start(flat, init)
        self.low, self.high = shape_bounds(self.a, self.b, init)
        self.kl_bound, self.success = kl_bound, success
        # the authors' `train_until_lb`: no update before the first time
        # the success rate reaches `success`
        self.reached = False

    def state(self) -> tuple[np.ndarray, np.ndarray, bool]:
        return self.a.copy(), self.b.copy(), self.reached

    def restore(self, state: tuple[np.ndarray, np.ndarray, bool]) -> None:
        self.a, self.b, self.reached = state

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        return rng.beta(self.a, self.b, (n, len(self.a)))

    def update(self, x: np.ndarray, success: np.ndarray) -> dict[str, float]:
        """One step on the iteration's levels `x` (n, dims), drawn from
        the current Beta, and their success rates; the logged stats."""
        rate = float(np.mean(success))
        if not self.reached and rate < self.success:
            return self.stats(Update.SKIPPED, 0.0, rate, rate)
        self.reached = True
        problem = Problem(self, x, success)
        z0 = problem.z(self.a, self.b)
        status = Update.STEP
        if rate < self.success:
            backup = problem.backup(z0)
            if backup is None:
                return self.stats(Update.FAILED, 0.0, rate, rate)
            if problem.estimate(backup) < self.success:
                return self.move(problem, backup, Update.BACKUP, rate)
            z0, status = backup, Update.RECOVERED
        return self.move(problem, problem.entropy_step(z0), status, rate)

    def move(
        self, problem: Problem, z: np.ndarray, status: Update, rate: float
    ) -> dict[str, float]:
        step, estimate = problem.kl(z), problem.estimate(z)
        self.a, self.b = problem.params(z)
        return self.stats(status, step, rate, estimate)

    def stats(
        self, status: Update, step: float, rate: float, estimate: float
    ) -> dict[str, float]:
        mean = self.a / (self.a + self.b)
        var = self.a * self.b / ((self.a + self.b) ** 2 * (self.a + self.b + 1))
        names = [p.name for p in PARAMS]
        return {
            "doraemon/update": int(status),
            "doraemon/kl_step": step,
            "doraemon/train_success": rate,
            "doraemon/est_success": estimate,
            "doraemon/entropy": beta_entropy(self.a, self.b),
            **{
                f"doraemon/mean/{n}": float(m)
                for n, m in zip(names, mean, strict=True)
            },
            **{
                f"doraemon/std/{n}": float(s)
                for n, s in zip(names, np.sqrt(var), strict=True)
            },
        }
