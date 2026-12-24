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

**Results** (15.1M trades, 7 cities, Dec 2025 to Dec 2026; full tables in
[`reports/weather_maker_edge.md`](reports/weather_maker_edge.md)):

* The maker edge is real but thin: **+0.61c per contract** after fees
  (95% CI +0.47c to +0.72c), about 0.9% of capital per fill. It is positive in
  every quarter, drifting down from ~0.9c to ~0.5c.
* It comes entirely from **takers buying cheap contracts**. Makers earned
  +0.9c to +1.9c per contract when the taker paid under 50c, and *lost*
  0.3c to 0.9c when the taker bought favorites (50c to 95c). That is the
  favorite-longshot bias: cheap brackets settle YES less often than priced
  (e.g. 5c to 10c contracts won 6.2% of the time vs 7.9% implied).
* Two thirds of maker dollars are in contracts priced 5c or less, mostly
  near-decided brackets late in the day, where queues are deep and the return
  on capital is under 1%. Excluding prices below 3c or above 97c leaves
  +0.48c (CI +0.22c to +0.70c).
* Adverse selection is small on average (5-minute mark-out +0.06c) but shows
  up where you'd expect: local 3 to 4 PM and 11 PM (observations of the
  daily high), day-ahead trading (edge +0.04c), and in Denver and
  Philadelphia (edge not distinguishable from zero).

**Caveats.** This is the average *filled* resting order. A newcomer sits
behind existing queue and is more likely to be filled exactly when price
moves through them, so expect less. Liquidity-incentive rebates (which end
Jan 1, 2027) are not counted.

The design that follows from this, a quote kill switch and inventory skew, is in
[`docs/kill_switch_and_hedging.md`](docs/kill_switch_and_hedging.md).

## Milestone 2: would *our* quotes get filled?

A recorder saves live order books and trades, and a simulator replays them with
pretend orders that wait at the back of the queue. It runs strategy variants side
by side (with and without the kill switch and the skew) and compares each with
the average maker over the same minutes. No real orders, no account needed.
Method and limits: [`docs/paper_simulator.md`](docs/paper_simulator.md).

**Status:** built and tested. It needs several weeks of recording before the P&L
means anything.

## Reproduce

```bash
pip install -e ".[dev]"
pytest
python scripts/fetch_weather_history.py --days 365   # ~45 min, cached + resumable
python scripts/run_maker_edge.py                     # writes reports/weather_maker_edge.md
```

Paper simulator:

```bash
python scripts/record_weather.py             # leave running; saves to data/live/
python scripts/run_paper.py                  # writes reports/weather_paper.md
```

Only public, unauthenticated Kalshi endpoints are used. The client
([`kalshi_client.py`](src/kalshi_trader/data/kalshi_client.py)) handles
Kalshi's split between live endpoints and the historical archive.

## Layout

```
src/kalshi_trader/data/       API client
src/kalshi_trader/analysis/   research analyses (pure functions, tested)
src/kalshi_trader/paper/      live recorder, simulated exchange, strategy, kill switch
scripts/                      CLI entry points
reports/                      generated results
deploy/                       setup scripts for the recorder (macOS, Ubuntu)
docs/                         design notes
tests/                        pytest suite
```
