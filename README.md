# hierarchical-risk-parity

[![CI](https://github.com/Amitreddy14/hierarchical-risk-parity/actions/workflows/ci.yml/badge.svg)](https://github.com/Amitreddy14/hierarchical-risk-parity/actions/workflows/ci.yml)
[**Live dashboard**](https://amitreddy14.github.io/hierarchical-risk-parity/)

Builds a portfolio by grouping similar assets instead of inverting a noisy covariance matrix. This is
López de Prado's (2016) hierarchical risk parity (HRP), tested out of sample against Markowitz and equal
weight on 22 ETFs from May 2008 to December 2026.

## Result

**HRP is far steadier than textbook Markowitz, but it did not have lower risk, and a simple no-shorting
rule steadies Markowitz just as well.**

| Strategy | Volatility | Promised | Sharpe | Worst fall | Turnover a year | Move from noise |
|---|---:|---:|---:|---:|---:|---:|
| **HRP, single linkage** | 6.2% | 5.8% | 0.47 | −17.4% | 222% | 13.0% |
| Markowitz, shorting allowed | 4.0% | 3.2% | 0.23 | −14.1% | 387% | 30.2% |
| Markowitz, long only | 5.1% | 4.6% | 0.23 | −17.3% | 177% | 12.3% |
| Markowitz, long only, shrunk covariance | 5.2% | 4.6% | 0.21 | −17.1% | 164% | 11.6% |
| Markowitz, maximum Sharpe, long only | 11.6% | 10.9% | 0.51 | −22.2% | 652% | 50.2% |
| Inverse variance, no clusters | 6.9% | 6.4% | 0.50 | −20.5% | 66% | 3.7% |
| Equal weight | 13.6% | 13.9% | 0.50 | −40.9% | 37% | 0.0% |

*Promised* is the volatility implied by the estimation window. *Move from noise* is the share of the
portfolio that changes when the same window of days is redrawn at random. Results are after costs of 5
basis points per trade, to 24 Dec 2026. The first three Markowitz rows minimize variance.

- **Markowitz overpromises.** With shorting, realized volatility was 24% above what its window implied.
  HRP's was 6% above. With a 63-day window, that portfolio trades 1,591% a year against HRP's 421%.
- **One wrong estimate.** Raise a single volatility estimate by 10% and HRP moves 0.7% of the portfolio,
  against 4.8% for Markowitz with shorting and 1.9% for long only.
- **Minimum variance still had the lowest volatility**, at every window length tested and without bonds.
- **Sharpe ratios.** HRP's lead is significant against long-only minimum variance (p = 0.002), but not
  against minimum variance with shorting (p = 0.25), maximum Sharpe or equal weight.
- **The clusters earned little.** Inverse variance ignores correlation, yet its Sharpe ratio is
  statistically level with HRP's and it trades far less. HRP had slightly lower volatility.

### Linkage methods

The linkage rule changes the weights more than the results. Average, complete and Ward linkage each differ
from the original's weights by 13% to 15% of the portfolio on average, yet volatility stays between 6.2%
and 6.4%. Single linkage scored the best Sharpe ratio (0.47 against 0.38 to 0.39). It was fixed as the
headline before any result was seen, because it is the published version.

The published algorithm uses the tree only to order the assets, then cuts that list in half. Cutting where
the tree branches lowers turnover to between 151% and 176%, with Sharpe ratios of 0.31 to 0.34.

## How it works

1. **Cluster.** Turn correlation into a distance, `sqrt((1 − ρ) / 2)`, and join the assets whose distances
   to all the others are most alike.
2. **Reorder.** Read the assets off the tree so that similar ones sit together.
3. **Split.** Cut the list in half again and again. Each side gets capital in inverse proportion to its
   variance.

Nothing is inverted, so HRP works even with more assets than days, where Markowitz has no solution.

## How the test stays fair

- **No look-ahead.** Weights use the 252 days up to a month's last close, trade at the next close, and
  earn from the day after. A test rewrites all later prices and checks that no earlier weight moves.
- **Strong opponents.** Markowitz also appears without shorting and with a Ledoit-Wolf covariance.
- **Fixed choices.** Assets, window, costs and headline linkage were set before the first run. Other
  windows and a universe without bonds are reported next to the main result.
- **Significance.** p-values come from a paired block bootstrap, which keeps volatility clustering. They
  are not corrected for testing several rivals.

## Run it

Needs [uv](https://docs.astral.sh/uv/getting-started/installation/).

```
uv sync
uv run hrp weights                                # today's HRP portfolio
uv run hrp weights --strategy min_variance_long   # any other strategy
uv run hrp backtest                               # out-of-sample scores
uv run hrp build --out site                       # dashboard and results.json
uv run pytest
```

List symbols after the command to use your own assets, for example `uv run hrp weights SPY TLT GLD`.
Prices are cached in `data/`; add `--refresh` to download them again.

| Module | Job |
|---|---|
| `data.py` | Download, validate and cache total-return prices |
| `covariance.py` | Sample and Ledoit-Wolf covariance |
| `hierarchical.py` | HRP with four linkage methods and two ways to split |
| `markowitz.py`, `strategies.py` | Benchmarks, and the list of competitors |
| `backtest.py` | Walk-forward backtest with drift and costs |
| `evaluate.py`, `stability.py` | Scores, significance tests, weight stability |
| `report.py`, `dashboard.html`, `cli.py` | Published results and commands |

## Deployment

GitHub Actions runs linting, type checks and tests on every push. After each US trading day a second
workflow downloads prices, reruns the backtest and publishes the dashboard to GitHub Pages. If a download
fails, the previous page stays online. GitHub pauses scheduled workflows in a public repo after 60 days
without activity; re-enable it from the Actions tab.

## Limits

- The ETFs were chosen today, so funds that closed along the way are missing. Every strategy shares this.
- Low-risk portfolios hold mostly bonds, so their returns depend on how bonds did in this period.
- Shorting is charged trading costs but no borrowing fee, which flatters Markowitz with shorting.
- Yahoo Finance is free but unofficial, and can change or rate-limit without notice.

Educational project, not investment advice.

## References

- López de Prado (2016), *Building Diversified Portfolios that Outperform Out of Sample*
- Markowitz (1952), *Portfolio Selection*
- Ledoit and Wolf (2004), *Honey, I Shrunk the Sample Covariance Matrix*
