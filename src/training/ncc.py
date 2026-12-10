"""NCC's teacher (Monette et al. 2025, "An Optimisation Framework for
Unsupervised Environment Design", arXiv 2505.20659): a distribution y over
the level buffer, moved by projected gradient ascent on
`y^T s + alpha H(y)` (Eq. 6, 8) onto the simplex truncated at a floor."""

from dataclasses import dataclass

import numpy as np

# TiAda-Adam on y, as the authors' XLand-MiniGrid code (`scale_y_by_ti_ada`):
# moment decays, the second moment's exponent, epsilon
B1, B2, POWER, EPS = 0.9, 0.999, 0.4, 1e-5


def project_simplex(x: np.ndarray, floor: float) -> np.ndarray:
    """Euclidean projection of x onto {y : sum(y) = 1, every y_i >= floor}
    (Duchi et al. 2008's sort, shifted by the floor); needs
    `len(x) * floor < 1`."""
    radius = 1.0 - len(x) * floor
    v = x - floor
    u = np.sort(v)[::-1]
    excess = np.cumsum(u) - radius
    rho = np.nonzero(u - excess / np.arange(1, len(x) + 1) > 0)[0][-1]
    return np.maximum(v - excess[rho] / (rho + 1), 0.0) + floor


def entropy(y: np.ndarray) -> float:
    return float(-(y * np.log(y)).sum())


@dataclass
class Ascent:
    """NCC's step on y: `lr` = eta_y, `entropy_coef` = alpha, `floor` = the
    truncated simplex's xi."""

    lr: float
    entropy_coef: float
    floor: float

    def step(
        self,
        y: np.ndarray,
        m: np.ndarray,
        v: np.ndarray,
        powers: tuple[float, float],
        scores: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float]]:
        """One projected TiAda-Adam ascent step. `m`, `v`: each level's
        first and second gradient moments; `powers`: the decays' running
        powers (bias correction). Return y, m, v and the powers after it."""
        # gradient of y^T s - alpha y^T log y
        grad = scores - self.entropy_coef * (np.log(y) + 1.0)
        m = B1 * m + (1 - B1) * grad
        v = B2 * v + (1 - B2) * grad**2
        b1, b2 = powers[0] * B1, powers[1] * B2
        scale = self.lr / (v**POWER / np.sqrt(1 - b2) + EPS)
        y = project_simplex(y + m / (1 - b1) * scale, self.floor)
        return y, m, v, (b1, b2)
