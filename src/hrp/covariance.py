"""Covariance estimates. Every function takes a ``days x assets`` array of returns."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def sample_covariance(returns: Array) -> Array:
    """The textbook estimate. With few days per asset, its smallest eigenvalues are mostly noise."""
    return np.atleast_2d(np.cov(returns, rowvar=False))


def correlation(cov: Array) -> Array:
    """Correlation matrix implied by a covariance matrix."""
    vol = np.sqrt(np.diag(cov))
    if not (vol > 0).all():
        raise ValueError("every asset needs a positive variance")
    corr = np.clip(cov / np.outer(vol, vol), -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return corr


def ledoit_wolf(returns: Array) -> tuple[Array, float]:
    """Shrink the sample covariance towards one common correlation (Ledoit and Wolf, 2004).

    Returns the estimate and the weight, between 0 and 1, placed on the common-correlation target.
    """
    days, assets = returns.shape
    if assets < 2:
        raise ValueError("shrinkage needs at least two assets")
    x = returns - returns.mean(axis=0)
    sample = x.T @ x / days
    variance = np.diag(sample)
    vol = np.sqrt(variance)
    mean_corr = (correlation(sample).sum() - assets) / (assets * (assets - 1))
    target = mean_corr * np.outer(vol, vol)
    np.fill_diagonal(target, variance)

    # pi: sampling noise in the sample matrix. rho: its covariance with the noise in the target.
    pi = (x**2).T @ (x**2) / days - sample**2
    theta = (x**3).T @ x / days - variance[:, None] * sample
    np.fill_diagonal(theta, 0.0)
    rho = np.trace(pi) + mean_corr * (np.outer(1 / vol, vol) * theta).sum()
    gamma = ((sample - target) ** 2).sum()
    if gamma == 0:
        return sample, 1.0
    shrinkage = float(np.clip((pi.sum() - rho) / gamma / days, 0.0, 1.0))
    return shrinkage * target + (1 - shrinkage) * sample, shrinkage
