import numpy as np
import pytest

from hrp.stability import bump_one_vol, moved, redraw_days, stability
from hrp.strategies import STRATEGIES


def test_moved_is_the_share_traded():
    assert moved(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(1)


def test_equal_weight_never_moves(market):
    assert stability(market, STRATEGIES["equal"], lookback=60) == {"one_vol": 0, "redraw": 0}


def test_bump_changes_only_one_volatility():
    seen = []

    def spy(window):
        seen.append(window)
        return np.array([0.5, 0.5])

    window = np.random.default_rng(0).normal(0.1, 1, (30, 2))
    bump_one_vol(window, spy)
    np.testing.assert_allclose(seen[1].std(axis=0), window.std(axis=0) * [1.1, 1])
    np.testing.assert_allclose(seen[1].mean(axis=0), window.mean(axis=0))
    np.testing.assert_allclose(np.corrcoef(seen[1].T), np.corrcoef(window.T))


def test_shorting_markowitz_overreacts_more_than_hrp(market):
    window = market.returns.to_numpy()[:60]
    rng = np.random.default_rng
    hrp, markowitz = STRATEGIES["hrp_single"], STRATEGIES["min_variance"]
    assert bump_one_vol(window, hrp) < bump_one_vol(window, markowitz)
    assert redraw_days(window, hrp, rng(0)) < redraw_days(window, markowitz, rng(0))
