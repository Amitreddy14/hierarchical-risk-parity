import numpy as np
import pytest

from hrp.covariance import correlation, ledoit_wolf, sample_covariance


def test_correlation_has_unit_diagonal():
    cov = np.array([[4.0, 1.0], [1.0, 1.0]])
    np.testing.assert_allclose(correlation(cov), [[1, 0.5], [0.5, 1]])


def test_constant_asset_is_rejected():
    with pytest.raises(ValueError, match="positive variance"):
        correlation(np.diag([1.0, 0.0]))


def test_shrinkage_is_closer_to_the_truth_and_fades_with_data():
    rng = np.random.default_rng(0)
    truth = 0.4 * np.ones((15, 15)) + 0.6 * np.eye(15)
    truth[:5, :5] += 0.3 * (1 - np.eye(5))
    errors, weights = [], []
    for days in (40, 4000):
        x = rng.multivariate_normal(np.zeros(15), truth, days)
        shrunk, weight = ledoit_wolf(x)
        errors.append(
            (np.linalg.norm(shrunk - truth), np.linalg.norm(sample_covariance(x) - truth))
        )
        weights.append(weight)
    assert errors[0][0] < errors[0][1]
    assert 0 < weights[1] < weights[0] <= 1


def test_shrinkage_keeps_the_variances():
    x = np.random.default_rng(1).normal(size=(50, 4)) * [1, 2, 3, 4]
    np.testing.assert_allclose(np.diag(ledoit_wolf(x)[0]), x.var(axis=0))


def test_shrinkage_edge_cases():
    x = np.random.default_rng(1).normal(size=(50, 2))
    assert ledoit_wolf(x)[1] == 1.0  # with two assets the target is the sample matrix itself
    with pytest.raises(ValueError, match="two assets"):
        ledoit_wolf(x[:, :1])
