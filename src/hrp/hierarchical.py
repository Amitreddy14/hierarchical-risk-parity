"""Hierarchical risk parity (Lopez de Prado, 2016).

1. Cluster the assets by how similarly they correlate with everything else.
2. Reorder them so that similar assets sit next to each other.
3. Split capital top-down, giving each side a share inversely proportional to its variance.

The covariance matrix is never inverted, so small, badly estimated eigenvalues cannot blow up.
"""

from __future__ import annotations

from typing import Literal, get_args

import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import pdist

from hrp.covariance import Array, correlation

Linkage = Literal["single", "average", "complete", "ward"]
Split = Literal["halves", "tree"]
LINKAGES: tuple[Linkage, ...] = get_args(Linkage)


def cluster_tree(cov: Array, method: Linkage = "single") -> Array:
    """Scipy linkage matrix of the assets.

    Correlation becomes the distance ``sqrt((1 - rho) / 2)``. Assets are then compared by the
    Euclidean distance between their whole columns of distances, as in the original paper, so two
    assets are close when they relate to *all* the others in the same way.
    """
    distance = np.sqrt((1 - correlation(cov)) / 2)
    return linkage(pdist(distance), method=method)


def cluster_variance(cov: Array, members: list[int]) -> float:
    """Variance of a cluster held at inverse-variance weights."""
    block = cov[np.ix_(members, members)]
    weights = 1 / np.diag(block)
    weights /= weights.sum()
    return float(weights @ block @ weights)


def _tree_children(tree: Array, n: int) -> dict[tuple[int, ...], tuple[list[int], list[int]]]:
    """Map each cluster of the tree to the two clusters it was merged from."""
    members: dict[int, list[int]] = {i: [i] for i in range(n)}
    children = {}
    for step, (a, b) in enumerate(tree[:, :2].astype(int)):
        left, right = members[a], members[b]
        members[n + step] = left + right
        children[tuple(left + right)] = (left, right)
    return children


def hrp_weights(cov: Array, method: Linkage = "single", split: Split = "halves") -> Array:
    """Long-only weights that sum to one.

    ``split="halves"`` is the published algorithm: the tree only decides the order, and the ordered
    list is cut in the middle each time. ``split="tree"`` cuts where the tree itself branches.
    """
    n = len(cov)
    if n == 1:
        return np.ones(1)
    tree = cluster_tree(cov, method)
    children = _tree_children(tree, n) if split == "tree" else {}
    weights = np.ones(n)
    pending: list[list[int]] = [leaves_list(tree).tolist()]
    while pending:
        cluster = pending.pop()
        if len(cluster) == 1:
            continue
        if split == "tree":
            left, right = children[tuple(cluster)]
        else:
            middle = len(cluster) // 2
            left, right = cluster[:middle], cluster[middle:]
        var_left, var_right = cluster_variance(cov, left), cluster_variance(cov, right)
        share = var_right / (var_left + var_right)
        weights[left] *= share
        weights[right] *= 1 - share
        pending += [left, right]
    return weights / weights.sum()
