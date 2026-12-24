# Weather fair-value model

**Question.** Given the official forecasts, what is each "daily high" bracket
worth, and does that number know anything Kalshi's price does not?

**Answer.** It does not. The model improves on NOAA's own forecast, but Kalshi's
prices beat it in every city, in every month and at all four times of day tested.
Full tables: [`reports/weather_fair_value.md`](../reports/weather_fair_value.md).

## Data, and how look-ahead is kept out

| Input | Source | "Known at" |
|:--|:--|:--|
| Forecasts | NOAA National Blend of Models text bulletins (NBP and NBS), public S3 archive | S3 upload time of the file, typically 1 to 1.5 h after the run |
| Observed highs (training) | NOAA GHCN-Daily, same stations Kalshi settles on | training stops on the Saturday before each scored week |
| Market prices | Kalshi hourly candles, closing bid and ask | end of the hour, no later than the snapshot |

Checks made: the archived station high equals Kalshi's settlement value on 99.83%
of days that have both; for three spot-checked markets, candle volume equals the
raw trade tape in every hour compared.

## Model

`high ~ Student-t(location, scale)`, then bracket probabilities by summing whole
degrees. In words:

* **Location**: NBM's percentile-bulletin center, pulled towards the short-range
  bulletin's high and its hottest 3-hourly temperature, plus a bias per station
  and a seasonal wave (NBM ran cold in winter, warm in spring).
* **Scale**: a power of NBM's stated spread, wider when the two bulletins disagree.
* **Fit**: maximum likelihood on whole-degree outcomes, older days down-weighted
  (one-year half-life), station terms shrunk towards zero, refitted weekly.

Average miss in 2025, forecasts from the evening before the market day:
2.07F with the percentile bulletin alone, 1.76F with both.

## How it was tested

Inputs and settings were chosen on 2025 data, before the scored period
(Dec 2025 to Dec 2026), which was then scored walk-forward. One disclosure: a dry
run on 318 of the 2,589 city-days showed a large gap to the market, which is what
prompted the search for better inputs. The choice of the second bulletin was still
made on 2025 data only.

The market is scored as bid/ask midpoints rescaled to sum to 1. Because Kalshi's
cheap brackets are overpriced, any blend with the market improves a little just
by sharpening its prices. The report therefore includes a **sharpened market**
control with no model in it. The model gets credit only for beating that, and it
does not.

## Limits

* The model uses one forecast family. In a 2025 sample of 87 days, adding NOAA's
  high-resolution HRRR cut the average miss by another 3%. The market's miss is
  about 18 to 26% smaller than the model's, so that alone would not close the gap.
* It is overconfident when most confident: brackets it put above 80% happened 67%
  of the time.
* The gap widened from October 2026. Cause unknown.
* No live station readings. The model only speaks up to 09 UTC on the market day.
* Taker results assume the quoted size was available; historical depth is not.
* The four snapshots per day overlap, so trade counts are not independent bets.
  The confidence intervals account for this, the counts do not.
