import io
import json
import urllib.error

import pandas as pd
import pytest

from hrp import data
from hrp.data import DataError, build_market, load_market, load_prices, parse_chart


def payload(closes, *, start="2024-01-02 14:30", session=None):
    stamps = pd.date_range(start, periods=len(closes), freq="D", tz="UTC")
    meta = {"exchangeTimezoneName": "America/New_York"}
    if session:
        meta["currentTradingPeriod"] = {"regular": session}
    seconds = [int(s.timestamp()) for s in stamps]
    result = {
        "meta": meta,
        "timestamp": seconds,
        "indicators": {"adjclose": [{"adjclose": closes}]},
    }
    return {"chart": {"result": [result]}}


def series(values, start="2024-01-01"):
    return pd.Series(values, pd.bdate_range(start, periods=len(values)), dtype=float)


def test_parse_uses_exchange_dates_and_drops_gaps():
    prices = parse_chart(payload([10.0, None, 12.0]), now=0)
    assert prices.tolist() == [10.0, 12.0]
    assert prices.index[0] == pd.Timestamp("2024-01-02")


def test_session_in_progress_is_dropped():
    opened = pd.Timestamp("2024-01-04 14:30", tz="UTC").timestamp()
    chart = payload([10.0, 11.0, 12.0], session={"start": opened, "end": opened + 23400})
    assert len(parse_chart(chart, now=opened + 60)) == 2
    assert len(parse_chart(chart, now=opened + 23400)) == 3


def test_unexpected_shape_is_reported():
    with pytest.raises(DataError, match="shape"):
        parse_chart({"chart": {"result": None}}, now=0)


def test_download_retries_then_caches(monkeypatch, tmp_path):
    calls = []

    def flaky(request, timeout):
        calls.append(request.full_url)
        if len(calls) == 1:
            raise urllib.error.URLError("busy")
        return io.BytesIO(json.dumps(payload([10.0, 11.0])).encode())

    monkeypatch.setattr(data.urllib.request, "urlopen", flaky)
    monkeypatch.setattr(data.time, "sleep", lambda _: None)
    first = load_prices("^IRX", tmp_path)
    second = load_prices("^IRX", tmp_path)
    assert len(calls) == 2
    assert "query2" in calls[1]
    pd.testing.assert_series_equal(first, second, check_names=False, check_freq=False)


def test_download_gives_up(monkeypatch):
    def down(request, timeout):
        raise urllib.error.URLError("down")

    monkeypatch.setattr(data.urllib.request, "urlopen", down)
    monkeypatch.setattr(data.time, "sleep", lambda _: None)
    with pytest.raises(DataError, match="4 attempts"):
        data.fetch_prices("SPY")


def test_unknown_symbol_is_not_retried(monkeypatch):
    def missing(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 404, "no", {}, None)

    monkeypatch.setattr(data.urllib.request, "urlopen", missing)
    with pytest.raises(DataError, match="no data"):
        data.fetch_prices("NOPE")


def test_market_aligns_dates_and_lags_the_bill_yield():
    a, b = series([100, 110, 121]), series([50, 50, 51, 52], start="2023-12-29")
    bill = series([2.52, 5.04, 7.56])
    market = build_market({"A": a, "B": b}, bill)
    assert market.returns["A"].tolist() == pytest.approx([0.1, 0.1])
    # Cash earns the yield known the evening before.
    assert market.risk_free.tolist() == pytest.approx([0.0001, 0.0002])


@pytest.mark.parametrize(
    ("other", "message"),
    [
        (series([1, 5, 1]), "implausible"),
        (series([1, 0, 1]), "positive"),
        (series([1, 1, 1], start="2020-01-01"), "share no"),
        (series([1] * 30), "stop on"),
    ],
)
def test_bad_prices_are_rejected(other, message):
    with pytest.raises(DataError, match=message):
        build_market({"A": series([1, 1, 1]), "B": other}, series([5, 5, 5]))


def test_load_market_reads_the_cache(tmp_path):
    for name in ("A", "B", "%5EIRX"):
        series([1, 1.1, 1.2]).rename_axis("date").rename("price").to_csv(tmp_path / f"{name}.csv")
    assert load_market(["A", "B"], tmp_path).returns.shape == (2, 2)
