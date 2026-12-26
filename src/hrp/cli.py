"""Command line: ``hrp weights``, ``hrp backtest`` and ``hrp build``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from hrp.backtest import windows
from hrp.data import TRADING_DAYS, UNIVERSE, DataError, Market, load_market
from hrp.evaluate import score
from hrp.report import evaluate_all, summarize, write_site
from hrp.strategies import HEADLINE, STRATEGIES


def _market(args: argparse.Namespace) -> Market:
    market = load_market(args.symbols, args.data, refresh=args.refresh)
    if len(market.returns) < args.lookback:
        raise ValueError(f"only {len(market.returns)} shared days of prices")
    return market


def _weights(args: argparse.Namespace) -> None:
    market = _market(args)
    window = windows(market, args.lookback, len(market.returns) - 1)
    weights = STRATEGIES[args.strategy](window)
    print(f"{args.strategy} on the {args.lookback} days to {market.returns.index[-1]:%Y-%m-%d}")
    for symbol, weight in sorted(
        zip(market.returns.columns, weights, strict=True), key=lambda pair: -pair[1]
    ):
        print(f"  {symbol:<6}{weight:>8.1%}  {UNIVERSE.get(symbol, ('', ''))[0]}")


def _backtest(args: argparse.Namespace) -> None:
    market = _market(args)
    results, moves = evaluate_all(market, lookback=args.lookback, cost_bps=args.cost)
    days = results[HEADLINE].net.index
    print(f"out of sample {days[0]:%Y-%m-%d} to {days[-1]:%Y-%m-%d}, after {args.cost:g} bp costs")
    print(
        f"{'strategy':<20}{'return':>8}{'vol':>8}{'promised':>10}{'Sharpe':>8}"
        f"{'worst fall':>12}{'turnover':>10}{'noise move':>12}"
    )
    for name, result in results.items():
        s = score(result, market.risk_free)
        print(
            f"{name:<20}{s.annual_return:>8.1%}{s.vol:>8.1%}{s.predicted_vol:>10.1%}"
            f"{s.sharpe:>8.2f}{s.max_drawdown:>12.1%}{s.annual_turnover:>10.0%}"
            f"{moves[name]['redraw']:>12.1%}"
        )


def _build(args: argparse.Namespace) -> None:
    write_site(summarize(_market(args), lookback=args.lookback, cost_bps=args.cost), args.out)
    print(f"wrote {args.out / 'index.html'}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hrp", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, run, text in (
        ("weights", _weights, "print today's portfolio"),
        ("backtest", _backtest, "score every strategy out of sample"),
        ("build", _build, "write the dashboard and results.json"),
    ):
        command = commands.add_parser(name, help=text)
        command.set_defaults(run=run)
        command.add_argument("symbols", nargs="*", default=list(UNIVERSE), metavar="SYMBOL")
        command.add_argument("--data", type=Path, default=Path("data"), help="price cache folder")
        command.add_argument("--refresh", action="store_true", help="download prices again")
        command.add_argument("--lookback", type=int, default=TRADING_DAYS, help="estimation days")
        if name == "weights":
            command.add_argument("--strategy", choices=STRATEGIES, default=HEADLINE)
        else:
            command.add_argument("--cost", type=float, default=5.0, help="basis points per trade")
        if name == "build":
            command.add_argument("--out", type=Path, default=Path("site"))
    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (DataError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
