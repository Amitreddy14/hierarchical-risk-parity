"""Every competing portfolio, as a function from a window of excess returns to weights."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import numpy as np

from hrp.covariance import Array, ledoit_wolf, sample_covariance
from hrp.hierarchical import LINKAGES, Linkage, Split, hrp_weights
from hrp.markowitz import maximum_sharpe, minimum_variance, minimum_variance_long_only

Strategy = Callable[[Array], Array]

HEADLINE = "hrp_single"  # the published algorithm, chosen before seeing any result


def _equal(window: Array) -> Array:
    return np.full(window.shape[1], 1 / window.shape[1])


def _inverse_variance(window: Array) -> Array:
    raw = 1 / window.var(axis=0)
    return raw / raw.sum()


def _hrp(window: Array, *, method: Linkage, split: Split) -> Array:
    return hrp_weights(sample_covariance(window), method, split)


STRATEGIES: dict[str, Strategy] = {
    **{f"hrp_{m}": partial(_hrp, method=m, split="halves") for m in LINKAGES},
    **{f"hrp_tree_{m}": partial(_hrp, method=m, split="tree") for m in LINKAGES},
    "min_variance": lambda w: minimum_variance(sample_covariance(w)),
    "min_variance_long": lambda w: minimum_variance_long_only(sample_covariance(w)),
    "min_variance_shrunk": lambda w: minimum_variance_long_only(ledoit_wolf(w)[0]),
    "max_sharpe": lambda w: maximum_sharpe(sample_covariance(w), w.mean(axis=0)),
    "inverse_variance": _inverse_variance,
    "equal": _equal,
}
