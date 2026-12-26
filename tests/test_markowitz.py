import numpy as np
import pytest
from scipy.optimize import minimize

from hrp.covariance import sample_covariance
from hrp.markowitz import (
    long_only,
    maximum_sharpe,
    minimum_variance,
    minimum_variance_long_only,
)


@pytest.fixture
def cov(market):
    return sample_covariance(market.returns.to_numpy())


def test_minimum_variance_equalizes_marginal_risk(cov):
    weights = minimum_variance(cov)
    marginal = cov @ weights
    assert weights.sum() == pytest.approx(1)
    np.testing.assert_allclose(marginal, marginal[0])


def test_long_only_matches_a_general_optimizer(cov):
    scale = np.diag(cov).mean()
    found = minimize(
        lambda w: w @ cov @ w / scale,
        np.full(6, 1 / 6),
        jac=lambda w: 2 * cov @ w / scale,
        bounds=[(0, 1)] * 6,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(6)},
        method="SLSQP",
        options={"ftol": 1e-14, "maxiter": 500},
    )
    np.testing.assert_allclose(minimum_variance_long_only(cov), found.x, atol=1e-5)


def test_maximum_sharpe_beats_random_portfolios(cov):
    expected = np.array([5, 3, -1, 1, 2, 1]) * 1e-4
    best = maximum_sharpe(cov, expected)
    others = np.random.default_rng(0).dirichlet(np.ones(6), 5000)
    ratio = others @ expected / np.sqrt(np.einsum("ij,jk,ik->i", others, cov, others))
    assert (best >= 0).all()
    assert best @ expected / np.sqrt(best @ cov @ best) >= ratio.max()


def test_no_positive_forecast_falls_back_to_minimum_variance(cov):
    np.testing.assert_allclose(maximum_sharpe(cov, -np.ones(6)), minimum_variance_long_only(cov))
    with pytest.raises(ValueError, match="positive"):
        long_only(cov, -np.ones(6))
