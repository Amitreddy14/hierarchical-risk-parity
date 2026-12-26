"""Performance measures, and a test of whether a difference is more than luck."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from hrp.backtest import Backtest
from hrp.covariance import Array
from hrp.data import TRADING_DAYS


def annual_vol(returns: pd.Series) -> float:
    """Annualized standard deviation of daily returns."""
    return float(returns.std() * np.sqrt(TRADING_DAYS))


def sharpe(returns: pd.Series, risk_free: pd.Series) -> float:
    """Annualized Sharpe ratio of daily returns over the Treasury bill."""
    excess = returns - risk_free.loc[returns.index]
    return float(excess.mean() / excess.std() * np.sqrt(TRADING_DAYS))


def max_drawdown(returns: pd.Series) -> float:
    """Largest fall from a previous peak, as a negative number."""
    value = np.concatenate([[1.0], (1 + returns).cumprod()])
    return float((value / np.maximum.accumulate(value) - 1).min())


@dataclass(frozen=True)
class Score:
    """Returns, volatility and Sharpe are annualized and after costs unless named otherwise."""

    annual_return: float
    vol: float
    sharpe: float
    sharpe_gross: float
    max_drawdown: float
    predicted_vol: float
    annual_turnover: float
    monthly_weight_change: float
    leverage: float
    effective_assets: float


def score(result: Backtest, risk_free: pd.Series) -> Score:
    """Summarize one backtest."""
    net, weights = result.net, result.weights
    # Root mean square, because realized volatility over the full sample averages variances.
    predicted = float(np.sqrt((result.predicted_vol**2).mean()))
    return Score(
        annual_return=float(np.expm1(np.log1p(net).mean() * TRADING_DAYS)),
        vol=annual_vol(net),
        sharpe=sharpe(net, risk_free),
        sharpe_gross=sharpe(result.gross, risk_free),
        max_drawdown=max_drawdown(net),
        predicted_vol=predicted,
        annual_turnover=float(result.turnover.iloc[1:].mean() * 12),
        monthly_weight_change=float(weights.diff().iloc[1:].abs().sum(axis=1).mean() / 2),
        leverage=float(weights.abs().sum(axis=1).mean()),
        effective_assets=float((1 / (weights**2).sum(axis=1)).mean()),
    )


@dataclass(frozen=True)
class Difference:
    """First strategy minus second, with a 95% interval and a two-sided p-value."""

    estimate: float
    low: float
    high: float
    p_value: float


def _difference(estimate: float, draws: Array) -> Difference:
    low, high = np.quantile(draws, [0.025, 0.975])
    extreme = int((np.abs(draws - estimate) >= abs(estimate)).sum())
    return Difference(estimate, float(low), float(high), (extreme + 1) / (len(draws) + 1))


def compare(
    first: pd.Series,
    second: pd.Series,
    risk_free: pd.Series,
    *,
    block: int = 21,
    draws: int = 2000,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Test the gaps in volatility and Sharpe ratio with a paired circular block bootstrap.

    Whole blocks of days are drawn, the same ones for both strategies, so volatility clustering
    and the correlation between the strategies survive the resampling.
    """
    rng = np.random.default_rng(seed)
    pair = np.column_stack([first, second])
    excess = pair - risk_free.loc[first.index].to_numpy()[:, None]
    n = len(pair)
    blocks = -(-n // block)
    vol, ratio = np.empty(draws), np.empty(draws)

    def gaps(rows: Array) -> tuple[float, float]:
        deviation = rows.std(axis=0, ddof=1)
        ratios = rows.mean(axis=0) / deviation
        year = np.sqrt(TRADING_DAYS)
        return float((deviation[0] - deviation[1]) * year), float((ratios[0] - ratios[1]) * year)

    for i in range(draws):
        starts = rng.integers(0, n, blocks)
        days = ((starts[:, None] + np.arange(block)) % n).ravel()[:n]
        vol[i], ratio[i] = gaps(excess[days])
    vol_gap, ratio_gap = gaps(excess)
    return {
        "vol": asdict(_difference(vol_gap, vol)),
        "sharpe": asdict(_difference(ratio_gap, ratio)),
    }
