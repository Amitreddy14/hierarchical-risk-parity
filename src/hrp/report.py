"""Turn backtests into the numbers and the static page that get published."""

from __future__ import annotations

import json
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram

from hrp.backtest import Backtest, signal_days, walk_forward, windows
from hrp.covariance import correlation, sample_covariance
from hrp.data import UNIVERSE, Market
from hrp.evaluate import compare, score
from hrp.hierarchical import LINKAGES, cluster_tree, hrp_weights
from hrp.stability import stability
from hrp.strategies import HEADLINE, STRATEGIES

ROBUSTNESS_LOOKBACKS = (63, 126, 252, 504)
ROBUSTNESS_STRATEGIES = (
    HEADLINE,
    "min_variance",
    "min_variance_long",
    "min_variance_shrunk",
    "inverse_variance",
    "equal",
)


def _evaluate(name: str, *, market: Market, lookback: int, cost_bps: float) -> Backtest:
    return walk_forward(market, STRATEGIES[name], lookback=lookback, cost_bps=cost_bps)


def _stability(name: str, *, market: Market, lookback: int) -> dict[str, float]:
    return stability(market, STRATEGIES[name], lookback=lookback)


def evaluate_all(
    market: Market, *, lookback: int, cost_bps: float, names: Iterable[str] = STRATEGIES
) -> tuple[dict[str, Backtest], dict[str, dict[str, float]]]:
    """Backtest and stress every strategy, in parallel."""
    names = list(names)
    with ProcessPoolExecutor() as pool:
        backtests = pool.map(
            partial(_evaluate, market=market, lookback=lookback, cost_bps=cost_bps), names
        )
        moves = pool.map(partial(_stability, market=market, lookback=lookback), names)
        return dict(zip(names, backtests, strict=True)), dict(zip(names, moves, strict=True))


def _scenario(
    job: tuple[str, int, list[str]], *, market: Market, cost_bps: float, first: pd.Timestamp
) -> dict[str, Any]:
    label, lookback, symbols = job
    part = Market(market.returns[symbols], market.risk_free)
    scores = {
        name: asdict(
            score(
                walk_forward(
                    part,
                    STRATEGIES[name],
                    lookback=lookback,
                    cost_bps=cost_bps,
                    first_signal=first,
                ),
                market.risk_free,
            )
        )
        for name in ROBUSTNESS_STRATEGIES
    }
    return {"label": label, "lookback": lookback, "assets": len(symbols), "scores": scores}


def robustness(market: Market, *, lookback: int, cost_bps: float) -> list[dict[str, Any]]:
    """Does the ranking survive other window lengths, and a universe without bonds?

    Every scenario is judged on the same days: those the longest window can also reach.
    """
    everything = list(market.returns.columns)
    index = pd.DatetimeIndex(market.returns.index)
    jobs = [
        (f"{days} days", days, everything)
        for days in ROBUSTNESS_LOOKBACKS
        if days > len(everything) and signal_days(index, days)
    ]
    risky = [s for s in everything if UNIVERSE.get(s, ("", ""))[1] not in ("Bonds", "Commodities")]
    if 2 < len(risky) < len(everything):
        jobs.append((f"{lookback} days, stocks and property only", lookback, risky))
    longest = max([lookback, *(days for _, days, _ in jobs)])
    first = index[signal_days(index, longest)[0]]
    with ProcessPoolExecutor() as pool:
        return list(
            pool.map(partial(_scenario, market=market, cost_bps=cost_bps, first=first), jobs)
        )


def today(market: Market, lookback: int) -> dict[str, Any]:
    """Clusters and weights estimated on the most recent window."""
    window = windows(market, lookback, len(market.returns) - 1)
    cov = sample_covariance(window)
    trees = {}
    for method in LINKAGES:
        drawing = dendrogram(cluster_tree(cov, method), no_plot=True)
        trees[method] = {
            "order": drawing["leaves"],
            # Scipy places leaf k at 10k + 5. Rescale so that leaf k sits at k.
            "x": ((np.array(drawing["icoord"]) - 5) / 10).round(3).tolist(),
            "height": np.round(drawing["dcoord"], 4).tolist(),
            "halves": hrp_weights(cov, method).round(4).tolist(),
            "tree": hrp_weights(cov, method, "tree").round(4).tolist(),
        }
    return {
        "correlation": correlation(cov).round(3).tolist(),
        "vol": np.sqrt(np.diag(cov) * 252).round(4).tolist(),
        "trees": trees,
        "weights": {name: fn(window).round(4).tolist() for name, fn in STRATEGIES.items()},
    }


def summarize(market: Market, *, lookback: int, cost_bps: float) -> dict[str, Any]:
    """Everything the dashboard shows."""
    backtests, moves = evaluate_all(market, lookback=lookback, cost_bps=cost_bps)
    headline = backtests[HEADLINE]
    strategies = {}
    for name, result in backtests.items():
        weekly = (1 + result.net).cumprod().resample("W-FRI").last()
        strategies[name] = {
            "score": asdict(score(result, market.risk_free)),
            "stability": moves[name],
            "headline_minus_this": None
            if name == HEADLINE
            else compare(headline.net, result.net, market.risk_free),
            "growth": weekly.round(4).tolist(),
            "weights": result.weights.round(3).to_numpy().tolist(),
        }
    weeks = (1 + headline.net).cumprod().resample("W-FRI").last().index
    return {
        "settings": {"lookback": lookback, "cost_bps": cost_bps, "headline": HEADLINE},
        "as_of": f"{market.returns.index[-1]:%Y-%m-%d}",
        "test_start": f"{headline.net.index[0]:%Y-%m-%d}",
        "test_days": len(headline.net),
        "assets": [
            {"symbol": s, "name": UNIVERSE.get(s, (s, ""))[0], "group": UNIVERSE.get(s, (s, ""))[1]}
            for s in market.returns.columns
        ],
        "strategies": strategies,
        "rebalances": [f"{d:%Y-%m-%d}" for d in headline.weights.index],
        "weeks": [f"{min(d, headline.net.index[-1]):%Y-%m-%d}" for d in weeks],
        "robustness": robustness(market, lookback=lookback, cost_bps=cost_bps),
        "today": today(market, lookback),
    }


def write_site(summary: dict[str, Any], out: Path) -> None:
    """Write ``results.json`` and a self-contained ``index.html``."""
    text = json.dumps(summary, allow_nan=False, separators=(",", ":"))
    template = files("hrp").joinpath("dashboard.html").read_text(encoding="utf-8")
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(text, encoding="utf-8")
    # "<" is escaped so that no string in the data can close the script element.
    page = template.replace("__DATA__", text.replace("<", "\\u003c"))
    (out / "index.html").write_text(page, encoding="utf-8")
