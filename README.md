# kalshi-trader

Research system for trading prediction markets on [Kalshi](https://kalshi.com):
data ingestion, fair-value models, signals, and backtests with realistic fees
and fills. Execution is manual or paper-only until a logged track record shows
an edge.

## Milestone 1: does market making in weather markets pay?

Before building any weather model, check whether the edge the strategy relies
on existed at all: passive (maker) liquidity in Kalshi's daily
high-temperature markets, especially selling cheap "longshot" brackets.

**Method.** Every trade on the public tape has a taker and a maker. After
settlement we score each trade from the maker's side (maker P&L is minus the
taker's gross P&L, less maker fees, which are zero on these series), then cut
the result by price, time to close, time of day, city, and month. Mark-outs
(price move against the maker 5 and 60 minutes after the fill) measure adverse
selection. Uncertainty comes from a bootstrap clustered by city-day, because
all brackets of one day settle on the same temperature. Full write-up in the
docstring of [`maker_edge.py`](src/kalshi_trader/analysis/maker_edge.py).

**Results:** [`reports/weather_maker_edge.md`](reports/weather_maker_edge.md).

**Next:** design for a quote kill switch and hedging in
[`docs/kill_switch_and_hedging.md`](docs/kill_switch_and_hedging.md).

## Reproduce

```bash
pip install -e ".[dev]"
pytest
python scripts/fetch_weather_history.py --days 365   # ~45 min, cached + resumable
python scripts/run_maker_edge.py                     # writes reports/weather_maker_edge.md
```

Only public, unauthenticated Kalshi endpoints are used. The client
([`kalshi_client.py`](src/kalshi_trader/data/kalshi_client.py)) handles
Kalshi's split between live endpoints and the historical archive.

## Layout

```
src/kalshi_trader/data/       API client
src/kalshi_trader/analysis/   research analyses (pure functions, tested)
scripts/                      CLI entry points
reports/                      generated results
docs/                         design notes
tests/                        pytest suite
```
