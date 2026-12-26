import numpy as np
import pandas as pd
import pytest

from hrp.backtest import signal_days, walk_forward
from hrp.data import Market
from hrp.strategies import STRATEGIES


@pytest.mark.parametrize("name", STRATEGIES)
def test_no_look_ahead(market, name):
    """Rewriting the future must not change any weight chosen before it."""
    cut = 300
    returns = market.returns.copy()
    returns.iloc[cut:] = returns.iloc[cut:].to_numpy()[::-1] * -3
    changed = Market(returns, market.risk_free)
    before = walk_forward(market, STRATEGIES[name], lookback=60)
    after = walk_forward(changed, STRATEGIES[name], lookback=60)
    known = before.weights.index < market.returns.index[cut]
    assert 0 < known.sum() < len(known)
    pd.testing.assert_frame_equal(before.weights[known], after.weights[known])
    past = before.net.index < market.returns.index[cut]
    pd.testing.assert_series_equal(before.net[past], after.net[past])


def test_weights_earn_only_from_the_second_day_after_the_signal(market):
    index = market.returns.index
    result = walk_forward(market, STRATEGIES["equal"], lookback=60)
    first = index.get_loc(result.weights.index[0])
    assert index[first].month != index[first + 1].month
    assert result.net.index[0] == index[first + 2]
    assert result.net.index[-1] == index[-1]
    assert result.net.index.equals(index[first + 2 :])


def test_holdings_drift_between_rebalances():
    index = pd.bdate_range("2024-01-01", periods=70)
    returns = pd.DataFrame(0.0, index, ["A", "B"])
    returns["A"] = 0.01
    market = Market(returns, pd.Series(0.0, index))
    result = walk_forward(market, lambda w: np.array([0.5, 0.5]), lookback=5, cost_bps=100)
    days = len(result.net[: result.weights.index[1]]) + 1  # held until the day after the signal
    a = 0.5 * 1.01**days
    drifted = a / (a + 0.5)
    assert result.turnover.iloc[0] == 0
    assert result.turnover.iloc[1] == pytest.approx(2 * (drifted - 0.5))
    assert (1 + result.gross[:days]).prod() == pytest.approx(a + 0.5)
    cost = (1 + result.net.iloc[days]) / (1 + result.gross.iloc[days])
    assert cost == pytest.approx(1 - 0.01 * result.turnover.iloc[1])


def test_signals_need_history_and_a_completed_month():
    index = pd.bdate_range("2024-01-01", "2024-03-29")
    days = [f"{index[i]:%m-%d}" for i in signal_days(index, 5)]
    assert days == ["01-31", "02-29"]
    assert [f"{index[i]:%m-%d}" for i in signal_days(index, 30)] == ["02-29"]


def test_impossible_settings_are_rejected(market):
    with pytest.raises(ValueError, match="more days than"):
        walk_forward(market, STRATEGIES["equal"], lookback=6)
    with pytest.raises(ValueError, match="history"):
        walk_forward(market, STRATEGIES["equal"], lookback=5000)


def test_first_signal_delays_the_start(market):
    late = market.returns.index[200]
    result = walk_forward(market, STRATEGIES["equal"], lookback=60, first_signal=late)
    assert result.weights.index[0] >= late
