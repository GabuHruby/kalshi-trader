# Paper simulator for weather market making

The [historical check](../reports/weather_maker_edge.md) found that the average
maker earned about 0.6c per contract. It could not say whether *we* would be
filled from the back of the queue, or whether the fills we get would be the bad
ones. This simulator answers that with pretend orders against live markets. It
has no code that can place a real order and needs no Kalshi account.

## How it works

```
record_weather.py  ->  data/live/*.jsonl.gz  ->  run_paper.py  ->  report + logs
(always on)            (books and trades)        (any time)
```

Recording and simulating are separate. The recorder only saves facts, and the
simulator replays them without looking ahead. One recording can therefore test
every strategy variant on the same minutes, including ones thought of later.

**Data.** Kalshi's WebSocket needs an API key, but the public REST API is
enough: one call returns all the order books, so they are saved once a second,
and the trade tape has exact timestamps, so trades that arrive late are still
placed correctly.

**Fills** ([`exchange.py`](../src/kalshi_trader/paper/exchange.py)). An order
joins behind everything shown at its price. It fills when the queue ahead has
traded, when a trade prints at a worse price than ours, or when someone posts an
order that would have matched ours. The last two are the adverse fills.

**The unknown.** When a level shrinks without a trade, someone cancelled, and the
public book does not say whether they were ahead of us. Every variant runs under
both assumptions: `back` (they were behind us, so we wait longest) and `prorata`
(cancels are spread evenly along the queue).

**Quotes** ([`strategy.py`](../src/kalshi_trader/paper/strategy.py)). Join the
best bid, 10 contracts at a time. The main variant bids only at 50c or more,
which means it only sells longshots, because that is where makers earned money.
Quotes are skewed by the covariance between the new contract and the position
already held on that city-day, so each fill makes the next one more likely to
offset it.

**Kill switch** ([`kill_switch.py`](../src/kalshi_trader/paper/kill_switch.py)):

| Rule | Pulls quotes when | Scope |
|---|---|---|
| `observation` | minutes :50 to :58, noon to 6 PM and 11 PM local, on the settling day | city-day |
| `model_run` | configured minutes of the hour (none set until we learn them) | city-day |
| `burst` | a minute of heavy volume, 5x normal or 80% one-sided | market |
| `book_move` | implied temperature moves more than 1F in 2 minutes | city-day |
| `toxic` | 3 orders hit in 30 s, or recent mark-outs average below -3c | city-day |
| `daily_loss` | down $200 on the day, marked to market | everything |
| `blind` | no order book for 5 s | everything |

There is also a limit on the worst bracket outcome of $100 per city-day, which
assumes that every resting quote fills. Thresholds are starting points, not fits.

## Reading the report

* **share of tape**: our fills over everything that traded in our price range.
* **moved through us**: contracts filled because the price passed our level.
  When this is high, we are mostly being picked off.
* **mark-out**: how far the mid moved in our favor 1 or 5 minutes after a fill.
  It is available the same day; settled P&L comes a day later.
* **all makers**: the same score for every maker on the tape. Compare this with
  our number, because it removes the effect of a good or bad day.
* The 95% interval resamples whole city-days and is hidden below 20 of them.

## Known limits

* Nobody reacts to our orders. That is reasonable for 10 contracts and wrong for
  1,000.
* Books are one second apart, so moves that reverse within a second are missed.
* Orders and cancels take a fixed 0.25 s to land.
* The simulator learns of its own fills when the tape is fetched, usually within
  seconds. A real account is told at once, so the live skew would react faster.
* The `observation` rule uses the clock. It does not yet read station
  temperatures, so it pulls every bracket and not only the ones in play.
* The bid on a longshot's other side uses the market's own mid as fair value.
  There is no weather model yet.

## Running it

```bash
python scripts/record_weather.py            # leave running
python scripts/run_paper.py                 # writes reports/weather_paper.md
```

The recorder should run on a machine that is always on, because order books missed
while it is down cannot be fetched later. The report counts the gaps, and the
simulator pulls its quotes during them.

**On a Mac** (no admin password needed):

```bash
curl -fsSL https://raw.githubusercontent.com/GabuHruby/kalshi-trader/main/deploy/setup_recorder_mac.sh | bash
```

This installs to `~/kalshi-recorder`, keeps the Mac awake while recording, and
restarts the recorder if it stops. After a reboot it starts again once you log
in. For power cuts, turn on "Start up automatically after a power failure" in
System Settings > Energy.

**On an Ubuntu server**, run
[`deploy/setup_recorder.sh`](../deploy/setup_recorder.sh). The smallest size is
enough.
