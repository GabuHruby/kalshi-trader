# Design sketch: quote kill switch and hedging for weather market making

Status: **design only, nothing built.** Read `reports/weather_maker_edge.md`
first; the numbers referenced here come from it.

## 0. The constraint that shapes everything

Market making means resting limit orders that someone else chooses when to
hit. The historical check says the average resting order made money (+0.61c per
contract over 15.1M trades), but the losing fills cluster in specific
windows: local 4 PM and 11 PM, day-ahead trading (24 to 48 h before close,
where the edge is roughly zero), and two cities (Denver, Philadelphia). Pulling quotes in
those windows takes seconds, not minutes, so **a kill switch only works if
order placement and cancellation are automated.** That conflicts with the
project rule "execution is manual until there is a track record."

Proposed resolution, which keeps the rule intact:

1. Build the quoting logic and the kill switch against Kalshi's live
   WebSocket feed, but route orders to a **paper simulator** that fills our
   virtual quotes from the real trade tape, with a conservative queue model
   (we only fill after all size that was resting ahead of us at our price has
   traded).
2. Run it for several weeks. If paper P&L, fill rate, and mark-outs match the
   historical maker numbers, that *is* the track record.
3. Only then go live, small, with automated cancels. A human still sets the
   limits and can flip a global off switch.

Manual quoting without an automated cancel is the one version of this
strategy I'd advise against: it is exactly the stale order the bots feed on.

## 1. Kill switch (cancel-all / widen triggers)

Shape: a pure function `assess(state) -> list[Trigger]` run on every feed
event and on a 1 s timer. Each trigger has a scope (one market, one event =
city-day, or everything) and an action (widen, cancel, cancel + cool-down).
Pure function in, decisions out, so every trigger is unit-testable on
recorded data and every firing is logged with its reason.

| # | Trigger | Scope | Why it matters for weather | Initial rule (to tune on paper) |
|---|---------|-------|----------------------------|---------------------------------|
| 1 | **Observation releases** | event | The daily high is *observed* during the afternoon; ASOS hourly reports land around :51 to :56 past each hour, with 5-minute data in between. When the running max crosses a bracket edge, that bracket is decided and anyone still quoting it gets picked off. In the data, 5-minute mark-outs turn negative from local 3 to 4 PM (-0.10c, -0.20c) and maker P&L at 4 PM drops to a third of the morning level. Local 11 PM is the worst hour of the day (maker -0.16c, mark-out -0.45c), plausibly the final hourly observations before close. | Cancel quotes on brackets within 2°F of the running observed max from :50 to :58, and permanently on brackets the max has passed. |
| 2 | **Forecast model runs** | event | NBM and HRRR update hourly, GFS 4x daily, ECMWF 2x daily. Bots re-price within seconds of new guidance. Day-ahead trading (24 to 48 h to close), when price is driven by forecasts not observations, shows a maker edge of only +0.04c: the forecast-driven window is where quotes earn nothing. | Cancel in a window around each expected release; *learn* the windows from mark-outs by minute-of-hour rather than hard-coding them. |
| 3 | **Trade burst** | market / event | A burst of one-sided taker volume is the footprint of someone with news. | Volume in last 60 s > 5x the rolling 1 h median, or > 80% one-sided: cancel that market, 2 min cool-down. |
| 4 | **Book move** | event | If neighbors' mids move, ours is stale even if nobody traded our market yet. Brackets of one city-day share one temperature. | Event-level implied mean temperature (from bracket mids) moves > 1°F in 2 min: cancel the event. |
| 5 | **Toxic fills** | event | Getting filled on several brackets in the same direction within seconds means our fair value is wrong. | 3+ fills in 30 s, or 5-minute mark-out of our own fills worse than -3c on a rolling basis: cancel event, cool-down 10 min. |
| 6 | **Inventory / loss limits** | event / global | Caps the damage if every trigger above misses. | Worst-case bracket loss per event > $X, daily realized loss > $Y: cancel and stop for the day. |
| 7 | **Blindness** | global | If our feed is stale, all our quotes are stale. | No WebSocket heartbeat for 5 s, or sequence gap in the order book: cancel everything until resynced. |

Kalshi pieces this would use: WebSocket channels for order book deltas,
public trades, and our fills; batch cancel for one-call cancel-all. Exact
names, rate limits, and whether a server-side "cancel on disconnect" exists
must be checked against current docs before building.

What the historical data can and cannot tune: the trade tape lets us test
triggers 2, 3, and (partly) 4 offline by measuring mark-outs of trades that
happened right after a trigger would have fired. Trigger 1 needs observation
data joined in (next milestone). Triggers 5 to 7 can only be tuned on paper.

## 2. Hedging

### 2a. Within one city-day (feasible, and the main tool)

The brackets of one event are mutually exclusive and exhaustive: exactly one
settles YES. So our whole position in an event is just a P&L number for each
possible bracket outcome. Two consequences:

* **The box.** Selling YES on *every* bracket at prices that sum to more than
  $1 locks in the excess if all of them fill, whatever the temperature. That
  is the market maker's natural hedge.
* **The real risk is partial fills.** You typically get filled on the bracket
  the news is moving *toward*. Risk measure = worst-case outcome P&L across
  brackets, and the limit in trigger 6 is on that number.

Hedging then means **inventory skew**, not extra trades: after a fill on
bracket k, lower our ask (or raise our bid) on the brackets that would offset
it, so the next fills flatten the outcome P&L vector. This costs no fees,
because we stay the maker.

### 2b. Active hedging by taking (mostly not feasible)

Crossing the spread to hedge pays the taker fee, up to 1.75c per contract at
50c, plus half the spread. The historical maker edge is +0.61c per
contract on average, so routine taker hedging would erase it. Keep it for
emergencies only (e.g. a large position when trigger 1 fires).

### 2c. Across venues (not feasible now)

Polymarket lists daily temperature markets, but a hedge only works if both
contracts settle on the same number. Kalshi settles on The Weather Company's
reading for a specific station (e.g. CLINYC, Central Park), and other venues
may use a different station, source, or bracket grid. Any mismatch is basis
risk on exactly the days that matter (a high right at a bracket edge). On
top of that, Polymarket access for US persons is restricted and fees and
withdrawal costs differ. Verdict: useful later as a **price signal**
(a second opinion on fair value feeding trigger 4), not as a hedge.

## 3. Suggested next milestones

1. Join hourly/5-minute station observations to the trade tape and measure
   mark-outs relative to observation times (tests trigger 1 offline).
2. Mark-outs by minute-of-hour to locate model-run windows (trigger 2).
3. Queue-aware paper simulator fed by the live WebSocket (section 0).
