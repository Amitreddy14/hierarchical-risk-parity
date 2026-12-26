"""Walk-forward backtest: weights are always estimated on days before the ones they are judged on.

Weights use returns up to the last close of a month, are traded at the *next* close, and earn
returns from the day after that. Between rebalances the holdings drift with prices.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from hrp.data import TRADING_DAYS, Market
from hrp.strategies import Strategy


@dataclass(frozen=True)
class Backtest:
    """Out-of-sample record of one strategy. ``net`` is after trading costs."""

    gross: pd.Series
    net: pd.Series
    weights: pd.DataFrame  # target weights, indexed by the day they were estimated
    turnover: pd.Series  # sum of absolute trades at each rebalance, as a share of the portfolio
    predicted_vol: pd.Series  # annualized volatility the estimation window promised


def signal_days(index: pd.DatetimeIndex, lookback: int) -> list[int]:
    """Positions of each completed month's last day that have a full window and a day to earn on."""
    month = index.year * 12 + index.month
    ends = np.flatnonzero(np.diff(month) != 0)
    return [int(i) for i in ends if i >= lookback - 1 and i + 2 < len(index)]


def windows(market: Market, lookback: int, day: int) -> np.ndarray:
    """Excess returns over the ``lookback`` days ending on position ``day``."""
    rows = slice(day - lookback + 1, day + 1)
    excess = market.returns.iloc[rows].sub(market.risk_free.iloc[rows], axis=0)
    return excess.to_numpy()


def walk_forward(
    market: Market,
    strategy: Strategy,
    *,
    lookback: int = TRADING_DAYS,
    cost_bps: float = 5.0,
    first_signal: pd.Timestamp | None = None,
) -> Backtest:
    """Run one strategy through the sample, rebalancing monthly."""
    index = pd.DatetimeIndex(market.returns.index)
    if lookback <= market.returns.shape[1]:
        raise ValueError("the window needs more days than there are assets")
    signals = signal_days(index, lookback)
    if first_signal is not None:
        signals = [i for i in signals if index[i] >= first_signal]
    if not signals:
        raise ValueError(f"no month has {lookback} days of history before it")

    returns = market.returns.to_numpy()
    held: np.ndarray | None = None
    gross, net, weights, turnover, predicted = [], [], [], [], []
    for k, day in enumerate(signals):
        window = windows(market, lookback, day)
        target = strategy(window)
        weights.append(target)
        predicted.append((window @ target).std(ddof=1) * np.sqrt(TRADING_DAYS))
        # Every strategy starts already invested, so the first purchase is not charged.
        traded = 0.0 if held is None else float(np.abs(target - held).sum())
        turnover.append(traded)

        start = day + 2
        stop = signals[k + 1] + 2 if k + 1 < len(signals) else len(index)
        growth = np.cumprod(1 + returns[start:stop], axis=0)
        value = growth @ target
        held = growth[-1] * target / value[-1]
        daily = value / np.concatenate([[1.0], value[:-1]]) - 1
        gross.append(daily)
        after = daily.copy()
        after[0] = (1 + daily[0]) * (1 - traded * cost_bps / 1e4) - 1
        net.append(after)

    days = index[signals[0] + 2 :]
    dates = index[signals]
    return Backtest(
        gross=pd.Series(np.concatenate(gross), days),
        net=pd.Series(np.concatenate(net), days),
        weights=pd.DataFrame(weights, dates, market.returns.columns),
        turnover=pd.Series(turnover, dates),
        predicted_vol=pd.Series(predicted, dates),
    )
