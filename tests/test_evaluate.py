import numpy as np
import pandas as pd
import pytest

from hrp.backtest import walk_forward
from hrp.evaluate import compare, max_drawdown, score, sharpe
from hrp.strategies import STRATEGIES


def test_max_drawdown_counts_a_fall_from_the_start():
    assert max_drawdown(pd.Series([-0.1, 0.05])) == pytest.approx(-0.1)
    assert max_drawdown(pd.Series([0.5, -0.5, 1.0])) == pytest.approx(-0.5)


def test_sharpe_is_measured_over_cash():
    index = pd.RangeIndex(4)
    returns = pd.Series([0.01, 0.03, 0.01, 0.03], index)
    cash = pd.Series(0.01, index)
    expected = 0.01 / returns.std() * np.sqrt(252)
    assert sharpe(returns, cash) == pytest.approx(expected)


def test_score_of_equal_weight(market):
    result = score(walk_forward(market, STRATEGIES["equal"], lookback=60), market.risk_free)
    assert result.effective_assets == pytest.approx(6)
    assert result.leverage == pytest.approx(1)
    assert result.monthly_weight_change == pytest.approx(0)
    assert result.annual_turnover > 0
    assert result.sharpe < result.sharpe_gross


def test_bootstrap_detects_a_real_gap_and_not_a_fake_one():
    rng = np.random.default_rng(5)
    x = pd.Series(rng.normal(0.0003, 0.01, 1500))
    cash = pd.Series(0.0, x.index)
    calm = compare(0.5 * x, x, cash, draws=300)
    assert calm["vol"]["high"] < 0
    assert calm["vol"]["p_value"] < 0.01
    assert calm["sharpe"]["estimate"] == pytest.approx(0)  # leverage does not change Sharpe
    twin = pd.Series(rng.normal(0.0003, 0.01, 1500))
    assert compare(x, twin, cash, draws=300)["sharpe"]["p_value"] > 0.05
