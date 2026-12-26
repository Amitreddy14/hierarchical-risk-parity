import json

import pandas as pd
import pytest

from hrp import cli
from hrp.data import DataError
from hrp.report import write_site
from hrp.strategies import STRATEGIES


@pytest.fixture
def offline(monkeypatch, market):
    monkeypatch.setattr(cli, "load_market", lambda symbols, data, refresh: market)
    return market


def test_weights(offline, capsys):
    assert cli.main(["weights", "--strategy", "min_variance_long"]) == 0
    out = capsys.readouterr().out
    assert "min_variance_long on the 252 days" in out
    assert "7-10 year Treasuries" in out


def test_backtest(offline, capsys):
    assert cli.main(["backtest", "--lookback", "100"]) == 0
    out = capsys.readouterr().out
    assert all(name in out for name in STRATEGIES)


def test_build(offline, tmp_path):
    assert cli.main(["build", "--lookback", "100", "--out", str(tmp_path)]) == 0
    page = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "__DATA__" not in page
    results = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert set(results["strategies"]) == set(STRATEGIES)
    assert results["strategies"]["hrp_single"]["headline_minus_this"] is None
    assert len(results["weeks"]) == len(results["strategies"]["equal"]["growth"])
    assert len(results["rebalances"]) == len(results["strategies"]["equal"]["weights"])
    assert pd.Timestamp(results["weeks"][-1]) == offline.returns.index[-1]
    labels = [row["label"] for row in results["robustness"]]
    assert labels == ["63 days", "126 days", "252 days", "100 days, stocks and property only"]
    assert sorted(results["today"]["trees"]["ward"]["order"]) == list(range(6))


def test_data_cannot_close_the_script_element(tmp_path):
    write_site({"name": "</script>"}, tmp_path)
    page = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "\\u003c/script>" in page


def test_errors_are_short(monkeypatch, capsys, market):
    def fail(symbols, data, refresh):
        raise DataError("no network")

    monkeypatch.setattr(cli, "load_market", fail)
    assert cli.main(["weights"]) == 1
    assert capsys.readouterr().err == "error: no network\n"
    monkeypatch.setattr(cli, "load_market", lambda symbols, data, refresh: market)
    assert cli.main(["weights", "--lookback", "9999"]) == 1
