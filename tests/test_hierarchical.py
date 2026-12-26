import numpy as np
import pytest
from scipy.cluster.hierarchy import leaves_list

from hrp.covariance import correlation, sample_covariance
from hrp.hierarchical import LINKAGES, cluster_tree, cluster_variance, hrp_weights


@pytest.fixture
def cov(market):
    return sample_covariance(market.returns.to_numpy())


def reference_hrp(cov):
    """The algorithm as printed in Lopez de Prado (2016), written independently."""
    distance = np.sqrt((1 - correlation(cov)) / 2)
    n = len(cov)
    clusters = {i: [i] for i in range(n)}
    between = {
        (i, j): np.linalg.norm(distance[i] - distance[j]) for i in range(n) for j in range(i)
    }
    for merged in range(n, 2 * n - 1):
        pairs = [(a, b) for a in clusters for b in clusters if a < b]
        nearest = {
            (a, b): min(between[max(i, j), min(i, j)] for i in clusters[a] for j in clusters[b])
            for a, b in pairs
        }
        a, b = min(nearest, key=nearest.get)
        clusters[merged] = clusters.pop(a) + clusters.pop(b)
    order = next(iter(clusters.values()))
    weights = np.ones(n)

    def split(items):
        if len(items) < 2:
            return
        left, right = items[: len(items) // 2], items[len(items) // 2 :]
        v = [cluster_variance(cov, side) for side in (left, right)]
        weights[left] *= 1 - v[0] / sum(v)
        weights[right] *= v[0] / sum(v)
        split(left)
        split(right)

    split(order)
    return weights


def test_matches_an_independent_implementation(cov):
    np.testing.assert_allclose(hrp_weights(cov), reference_hrp(cov))


def test_two_assets_get_inverse_variance_weights():
    cov = np.array([[0.04, 0.01], [0.01, 0.01]])
    np.testing.assert_allclose(hrp_weights(cov), [0.2, 0.8])


def test_single_asset():
    assert hrp_weights(np.array([[0.04]])).tolist() == [1.0]


@pytest.mark.parametrize("split", ["halves", "tree"])
@pytest.mark.parametrize("method", LINKAGES)
def test_weights_are_a_long_only_portfolio(cov, method, split):
    weights = hrp_weights(cov, method, split)
    assert weights.sum() == pytest.approx(1)
    assert (weights > 0).all()


@pytest.mark.parametrize("split", ["halves", "tree"])
def test_uncorrelated_assets_get_inverse_variance_weights(split):
    variance = np.array([1.0, 2.0, 4.0, 8.0])
    expected = (1 / variance) / (1 / variance).sum()
    np.testing.assert_allclose(hrp_weights(np.diag(variance), "average", split), expected)


@pytest.mark.parametrize("method", LINKAGES)
def test_similar_assets_sit_together(cov, method):
    order = leaves_list(cluster_tree(cov, method))
    assert {frozenset(order[:3]), frozenset(order[3:])} == {
        frozenset({0, 1, 2}),
        frozenset({3, 4, 5}),
    }


def test_tree_split_respects_uneven_clusters():
    # One loner and three near-copies: halves cuts the copies apart, the tree does not.
    corr = np.full((4, 4), 0.95)
    corr[0, :] = corr[:, 0] = 0.0
    np.fill_diagonal(corr, 1.0)
    assert hrp_weights(corr, split="tree")[0] == pytest.approx(0.9667 / 1.9667, abs=1e-3)
    assert hrp_weights(corr, split="halves")[0] < 0.4


def test_works_where_the_covariance_cannot_be_inverted():
    x = np.random.default_rng(0).normal(size=(5, 12))
    cov = sample_covariance(x)
    assert np.linalg.matrix_rank(cov) < 12
    assert hrp_weights(cov).sum() == pytest.approx(1)
