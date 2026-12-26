"""How far do the weights move when the estimates change but the world does not?"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hrp.backtest import signal_days, windows
from hrp.covariance import Array
from hrp.data import Market
from hrp.strategies import Strategy


def moved(before: Array, after: Array) -> float:
    """Share of the portfolio that has to be traded to get from one set of weights to another."""
    return float(np.abs(after - before).sum() / 2)


def bump_one_vol(window: Array, strategy: Strategy, *, size: float = 0.10) -> float:
    """Average move when a single asset's volatility estimate rises by ``size``.

    Correlations and average returns stay exactly as they were.
    """
    base = strategy(window)
    mean = window.mean(axis=0)
    moves = []
    for asset in range(window.shape[1]):
        bumped = window.copy()
        bumped[:, asset] = mean[asset] + (1 + size) * (window[:, asset] - mean[asset])
        moves.append(moved(base, strategy(bumped)))
    return float(np.mean(moves))


def redraw_days(
    window: Array, strategy: Strategy, rng: np.random.Generator, *, draws: int = 20
) -> float:
    """Average move when the window is redrawn from its own days, with replacement.

    This is pure estimation noise. Unlike the volatility bump it also disturbs the correlations,
    so it can change the shape of the cluster tree.
    """
    base = strategy(window)
    days = len(window)
    return float(
        np.mean([moved(base, strategy(window[rng.integers(0, days, days)])) for _ in range(draws)])
    )


def stability(
    market: Market, strategy: Strategy, *, lookback: int, every: int = 6, seed: int = 0
) -> dict[str, float]:
    """Both tests, averaged over every ``every``-th rebalance day of the backtest."""
    rng = np.random.default_rng(seed)  # the same redrawn days for every strategy
    days = signal_days(pd.DatetimeIndex(market.returns.index), lookback)[::every]
    samples = [windows(market, lookback, day) for day in days]
    return {
        "one_vol": float(np.mean([bump_one_vol(w, strategy) for w in samples])),
        "redraw": float(np.mean([redraw_days(w, strategy, rng) for w in samples])),
    }
