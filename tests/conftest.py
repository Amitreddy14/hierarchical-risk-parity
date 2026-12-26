import numpy as np
import pandas as pd
import pytest

from hrp.data import Market


@pytest.fixture
def market() -> Market:
    """Six assets in two correlated groups with very different volatilities."""
    rng = np.random.default_rng(3)
    days = 420
    groups = rng.standard_normal((days, 2))
    own = rng.standard_normal((days, 6))
    vol = np.array([0.01, 0.012, 0.011, 0.003, 0.004, 0.0035])
    returns = (0.9 * groups[:, [0, 0, 0, 1, 1, 1]] + 0.45 * own) * vol + 0.0002
    index = pd.bdate_range("2020-01-01", periods=days, name="date")
    return Market(
        pd.DataFrame(returns, index, ["XLK", "XLF", "IWM", "TLT", "IEF", "LQD"]),
        pd.Series(0.00005, index),
    )
