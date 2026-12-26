"""Total-return prices from Yahoo Finance, with validation and an on-disk cache.

Yahoo's chart API is free and needs no key, but it is unofficial: it can rate-limit or change
shape. Downloads are therefore retried, validated before use, and cached.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

HOSTS = ("query1.finance.yahoo.com", "query2.finance.yahoo.com")
BILL = "^IRX"  # 13-week US Treasury bill yield, in percent a year
TRADING_DAYS = 252
MAX_DAILY_MOVE = 0.6  # a larger one-day return in a broad ETF is a bad price, not a market move

#: Fixed before any backtest was run: broad, liquid, and listed before the 2008 crisis.
UNIVERSE = {
    "XLK": ("Technology", "US stocks"),
    "XLF": ("Financials", "US stocks"),
    "XLE": ("Energy", "US stocks"),
    "XLV": ("Health care", "US stocks"),
    "XLI": ("Industrials", "US stocks"),
    "XLP": ("Consumer staples", "US stocks"),
    "XLY": ("Consumer discretionary", "US stocks"),
    "XLU": ("Utilities", "US stocks"),
    "XLB": ("Materials", "US stocks"),
    "IWM": ("US small caps", "US stocks"),
    "EFA": ("Developed markets", "Foreign stocks"),
    "EEM": ("Emerging markets", "Foreign stocks"),
    "EWJ": ("Japan", "Foreign stocks"),
    "VNQ": ("US property", "Property"),
    "TLT": ("20+ year Treasuries", "Bonds"),
    "IEF": ("7-10 year Treasuries", "Bonds"),
    "LQD": ("Corporate bonds", "Bonds"),
    "TIP": ("Inflation-linked bonds", "Bonds"),
    "HYG": ("High-yield bonds", "Bonds"),
    "GLD": ("Gold", "Commodities"),
    "SLV": ("Silver", "Commodities"),
    "DBC": ("Commodity basket", "Commodities"),
}


class DataError(RuntimeError):
    """The data source failed or returned something unusable."""


@dataclass(frozen=True)
class Market:
    """Daily simple returns per asset, and the daily risk-free return on the same dates."""

    returns: pd.DataFrame
    risk_free: pd.Series


def _get_json(path: str, *, attempts: int = 4, backoff: float = 2.0) -> dict[str, Any]:
    error: Exception | None = None
    for attempt in range(attempts):
        host = HOSTS[attempt % len(HOSTS)]
        request = urllib.request.Request(
            f"https://{host}{path}", headers={"User-Agent": "Mozilla/5.0"}
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                payload: dict[str, Any] = json.load(response)
                return payload
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise DataError(f"Yahoo has no data at {path}") from exc
            error = exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            error = exc
        if attempt < attempts - 1:
            time.sleep(backoff * 2**attempt)
    raise DataError(f"download failed after {attempts} attempts: {error}") from error


def parse_chart(payload: dict[str, Any], *, now: float) -> pd.Series:
    """Closing prices adjusted for dividends and splits, without any session still in progress."""
    try:
        result = payload["chart"]["result"][0]
        meta = result["meta"]
        stamps = pd.to_datetime(result["timestamp"], unit="s", utc=True)
        index = stamps.tz_convert(meta["exchangeTimezoneName"])
        prices = pd.Series(result["indicators"]["adjclose"][0]["adjclose"], index, dtype=float)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise DataError("unexpected Yahoo response shape") from exc
    session = meta.get("currentTradingPeriod", {}).get("regular")
    if session and len(prices) and now < session["end"]:
        prices = prices[prices.index < pd.Timestamp(session["start"], unit="s", tz="UTC")]
    prices.index = pd.DatetimeIndex(pd.DatetimeIndex(prices.index).date, name="date").as_unit("s")
    prices = prices.dropna()
    return prices[~prices.index.duplicated(keep="last")].sort_index()


def fetch_prices(symbol: str, start: str = "2000-01-01", *, now: float | None = None) -> pd.Series:
    """Download adjusted daily closes for one symbol."""
    now = time.time() if now is None else now
    query = urllib.parse.urlencode(
        {
            "period1": int(pd.Timestamp(start, tz="UTC").timestamp()),
            "period2": int(now),
            "interval": "1d",
        }
    )
    payload = _get_json(f"/v8/finance/chart/{urllib.parse.quote(symbol)}?{query}")
    prices = parse_chart(payload, now=now)
    if prices.empty:
        raise DataError(f"no prices for {symbol}")
    return prices


def load_prices(symbol: str, cache_dir: Path, *, refresh: bool = False) -> pd.Series:
    """Read prices from the cache, downloading them when absent or when ``refresh`` is set."""
    path = cache_dir / f"{urllib.parse.quote(symbol, safe='')}.csv"
    if path.exists() and not refresh:
        prices = pd.read_csv(path, index_col="date", parse_dates=["date"])["price"]
        prices.index = pd.DatetimeIndex(prices.index).as_unit("s")
        return prices
    prices = fetch_prices(symbol)
    cache_dir.mkdir(parents=True, exist_ok=True)
    prices.rename("price").to_csv(path)
    return prices


def build_market(prices: dict[str, pd.Series], bill_yield: pd.Series) -> Market:
    """Align every asset on the dates they all traded, and check the returns are believable."""
    table = pd.DataFrame(prices).dropna()
    if len(table) < 2:
        raise DataError("the assets share no price history")
    if (table <= 0).any(axis=None):
        raise DataError("prices must be positive")
    last = {symbol: series.index[-1] for symbol, series in prices.items()}
    if (stale := min(last.values())) < max(last.values()) - pd.Timedelta(days=7):
        names = ", ".join(s for s, day in last.items() if day == stale)
        raise DataError(f"prices for {names} stop on {stale:%Y-%m-%d}")
    returns = table.pct_change().iloc[1:]
    jumps = returns.abs().max()
    if suspect := [symbol for symbol, jump in jumps.items() if jump > MAX_DAILY_MOVE]:
        raise DataError(f"implausible daily move in {', '.join(map(str, suspect))}")
    # The yield known at the previous close is what cash earns today.
    daily = (bill_yield / 100 / TRADING_DAYS).reindex(table.index, method="ffill").shift(1)
    return Market(returns, daily.iloc[1:].fillna(0.0).rename("risk_free"))


def load_market(symbols: Sequence[str], cache_dir: Path, *, refresh: bool = False) -> Market:
    """Load every symbol, plus the Treasury bill yield."""
    prices = {s: load_prices(s, cache_dir, refresh=refresh) for s in symbols}
    return build_market(prices, load_prices(BILL, cache_dir, refresh=refresh))
