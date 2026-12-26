"""Mean-variance benchmarks."""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import nnls

from hrp.covariance import Array


def _scaled(cov: Array) -> Array:
    """Weights do not depend on the scale of ``cov``, but numerical accuracy does."""
    return cov / np.diag(cov).mean()


def minimum_variance(cov: Array) -> Array:
    """Markowitz's minimum-variance portfolio in closed form, with short positions allowed."""
    raw = cho_solve(cho_factor(_scaled(cov)), np.ones(len(cov)))
    return raw / raw.sum()


def long_only(cov: Array, expected: Array) -> Array:
    """The maximum-Sharpe portfolio without short positions, for given expected excess returns.

    Maximizing Sharpe is the same as minimizing ``y'Cy / 2 - m'y`` over ``y >= 0`` and rescaling.
    With ``C = LL'`` that is the non-negative least squares problem ``|L'y - inv(L)m|``, which has
    an exact solver. Equal expected returns give the minimum-variance portfolio.
    """
    if not (expected > 0).any():
        raise ValueError("at least one expected return must be positive")
    lower = np.linalg.cholesky(_scaled(cov))
    target = solve_triangular(lower, expected / np.abs(expected).max(), lower=True)
    raw, _ = nnls(lower.T, target)
    return raw / raw.sum()


def minimum_variance_long_only(cov: Array) -> Array:
    """Minimum variance without short positions."""
    return long_only(cov, np.ones(len(cov)))


def maximum_sharpe(cov: Array, expected: Array) -> Array:
    """Markowitz with return forecasts. Falls back to minimum variance if none is positive."""
    return long_only(cov, expected) if (expected > 0).any() else minimum_variance_long_only(cov)
