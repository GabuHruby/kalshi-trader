"""Score the weather fair-value model against Kalshi's own prices.

The question is not "is the model good?" but "does it know anything the market
does not?". Both sides are judged at the same instant, walk-forward:

* **Snapshots.** Four fixed times per market day, each about an hour after an
  NBM run is normally published. The model sees the newest forecast already
  *uploaded* by then; the market is the closing bid/ask of that hour.
* **Walk-forward.** Each week (Monday on) uses a model fitted on days up to the
  Saturday before, whose highs were known by the week's first snapshot. Settings (half-life, shrinkage,
  season) were picked on 2025 data, before the scored period.
* **Market probability.** Bid/ask midpoints of a day's brackets, rescaled to
  sum to 1 (raw mids sum to slightly more).
* **Blend.** log p = a log(market) + b log(model) + const, with a and b fitted
  on past days only. If ``b`` is about 0 the model adds nothing to the price.
* **Sharpened market.** The same with ``b = 0``. Kalshi's cheap brackets are
  overpriced, so ``a > 1`` alone improves on the raw price. The model's own
  contribution is the blend against *this*, not against the raw market.
* **Uncertainty.** Bootstrap over calendar *dates*: brackets of one day are
  mutually exclusive, the four snapshots overlap, and cities share weather.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from kalshi_trader.models.daily_high import HighModel, Hyper, raw_nbm_probs

EPS = 1e-4  # probabilities are clipped here before taking logs; the tick is 1c


@dataclass(frozen=True)
class Snapshot:
    name: str
    day_offset: int  # relative to the market day
    hour_utc: int

    def at(self, day: pd.Series | pd.Timestamp):
        return pd.to_datetime(day).dt.tz_localize("UTC") + pd.Timedelta(
            days=self.day_offset, hours=self.hour_utc
        )


SNAPSHOTS = (
    Snapshot("1 day before, 16 UTC", -1, 16),
    Snapshot("1 day before, 21 UTC", -1, 21),
    Snapshot("same day, 03 UTC", 0, 3),
    Snapshot("same day, 09 UTC", 0, 9),
)
NS_UTC = "datetime64[ns, UTC]"
FCST = ["mean", "sd", "p10", "p25", "p50", "p75", "p90", "txn", "t3h_max"]


# ------------------------------------------------------------ point in time
def latest_forecasts(forecasts: pd.DataFrame, days: pd.DataFrame, snap: Snapshot) -> pd.DataFrame:
    """Newest forecast of each (station, target_date) readable at the snapshot."""
    df = days.merge(forecasts, on=["station", "target_date"])
    df = df[df["available_at"] <= snap.at(df["target_date"])]
    return df.sort_values("run").groupby(["station", "target_date"], as_index=False).last()


def quotes_at(quotes: pd.DataFrame, brackets: pd.DataFrame, snap: Snapshot) -> pd.DataFrame:
    """Last hourly bid/ask at or before the snapshot. ``quotes``: ticker, ts, bid, ask."""
    want = brackets.assign(ts=snap.at(brackets["target_date"]).astype(NS_UTC))
    quotes = quotes.assign(ts=quotes["ts"].astype(NS_UTC))  # merge_asof needs equal units
    return pd.merge_asof(
        want.sort_values("ts"), quotes.sort_values("ts"), on="ts", by="ticker",
        direction="backward", tolerance=pd.Timedelta(hours=6),
    )


# ------------------------------------------------------------- walk-forward
def walk_forward(
    forecasts: pd.DataFrame, obs: pd.DataFrame, brackets: pd.DataFrame, quotes: pd.DataFrame,
    snap: Snapshot, hyper: Hyper = Hyper(), max_spread: float = 0.20,
) -> pd.DataFrame:
    """One row per bracket with market, raw NBM and model probabilities.

    ``brackets``: event_ticker, ticker, station, target_date, lo, hi, won.
    Days with a missing or very wide quote (no real market yet) are dropped
    whole, since a partial set of brackets cannot be normalised.
    """
    history = latest_forecasts(forecasts, obs[["station", "target_date"]], snap)
    history = history.merge(obs, on=["station", "target_date"])
    days = brackets[["station", "target_date"]].drop_duplicates()
    current = latest_forecasts(forecasts, days, snap)
    rows = quotes_at(quotes, brackets, snap).merge(
        current[["station", "target_date", "run", "available_at", *FCST]],
        on=["station", "target_date"],
    )
    ok = (rows["ask"] - rows["bid"]) <= max_spread
    good = ok.groupby(rows["event_ticker"]).transform("all")
    complete = rows.groupby("event_ticker")["ticker"].transform("size") == rows[
        "event_ticker"
    ].map(brackets.groupby("event_ticker").size())
    rows = rows[good & complete].sort_values("target_date").reset_index(drop=True)

    parts = []
    for week, g in rows.groupby(rows["target_date"].dt.to_period("W").dt.start_time):
        # The earliest snapshot of the week is on the day before its first
        # market day, when that day's own high is not yet known.
        train = history[history["target_date"] <= week - pd.Timedelta(days=2)]
        model = HighModel.fit(train, hyper)
        parts.append(g.assign(
            p_model=model.bracket_probs(g, g["lo"], g["hi"]),
            model_mean=model.params(g)[0],
            p_nbm=raw_nbm_probs(g, g["lo"], g["hi"]),
        ))
    out = pd.concat(parts, ignore_index=True)
    mid = ((out["bid"] + out["ask"]) / 2).clip(lower=0.005)
    out["p_market"] = mid / mid.groupby(out["event_ticker"]).transform("sum")
    out["snapshot"] = snap.name
    return out.merge(obs[["station", "target_date", "high_f"]], on=["station", "target_date"], how="left")


# -------------------------------------------------------------------- blend
def _log(p) -> np.ndarray:
    return np.log(np.clip(np.asarray(p, float), EPS, 1))


def pool(p_market, p_model, event: pd.Series, a: float, b: float) -> np.ndarray:
    raw = pd.Series(np.exp(a * _log(p_market) + b * _log(p_model)), index=event.index)
    return (raw / raw.groupby(event).transform("sum")).to_numpy()


def fit_pool(df: pd.DataFrame, use_model: bool = True) -> tuple[float, float]:
    """Weights (a, b) that maximise the likelihood of the winning brackets."""
    code = pd.factorize(df["event_ticker"])[0]
    x = np.column_stack([_log(df["p_market"]), _log(df["p_model"]) * use_model])
    won, n = df["won"].to_numpy(bool), code.max() + 1

    def loss(w: np.ndarray) -> tuple[float, np.ndarray]:
        s = x @ w
        top = np.full(n, -np.inf)
        np.maximum.at(top, code, s)
        e = np.exp(s - top[code])
        z = np.bincount(code, e, n)
        p = e / z[code]
        grad = -(x[won].sum(0) - (x * p[:, None]).sum(0)) / n
        return -np.log(p[won]).sum() / n, grad

    res = minimize(loss, np.array([1.0, 0.0]), jac=True, method="BFGS")
    return float(res.x[0]), float(res.x[1])


def add_blend(df: pd.DataFrame, min_days: int = 60) -> pd.DataFrame:
    """Walk-forward ``p_blend`` and ``p_sharp`` (market only), refitted monthly.

    NaN until ``min_days`` have passed.
    """
    df = df.sort_values("target_date").reset_index(drop=True)
    df["p_blend"] = df["p_sharp"] = np.nan
    first = df["target_date"].min() + pd.Timedelta(days=min_days)
    for month, idx in df.groupby(df["target_date"].dt.to_period("M")).groups.items():
        start = month.start_time
        past = df[df["target_date"] <= start - pd.Timedelta(days=2)]
        if start < first or past.empty:
            continue
        g = df.loc[idx]
        for col, use_model in (("p_blend", True), ("p_sharp", False)):
            a, b = fit_pool(past, use_model)
            df.loc[idx, col] = pool(g["p_market"], g["p_model"], g["event_ticker"], a, b)
    return df


# ------------------------------------------------------------------ scoring
def event_scores(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Per event: Brier score (summed over its brackets) and log loss."""
    p, y = df[column].to_numpy(float), df["won"].to_numpy(float)
    t = pd.DataFrame({
        "event_ticker": df["event_ticker"], "snapshot": df["snapshot"],
        "target_date": df["target_date"], "brier": (p - y) ** 2,
        "logloss": np.where(y == 1, -_log(p), 0.0),
    })
    return t.groupby(["snapshot", "event_ticker", "target_date"], as_index=False)[["brier", "logloss"]].sum()


@dataclass(frozen=True)
class Diff:
    estimate: float
    lo: float
    hi: float

    def __str__(self) -> str:
        return f"{self.estimate:+.4f} ({self.lo:+.4f} to {self.hi:+.4f})"


def date_bootstrap(values: np.ndarray, weights: np.ndarray, dates: pd.Series,
                   n_boot: int = 4000, seed: int = 0) -> Diff:
    """Weighted mean of ``values`` with a 95% interval from resampling dates."""
    code = pd.factorize(dates)[0]
    num, den = np.bincount(code, values * weights), np.bincount(code, weights)
    idx = np.random.default_rng(seed).integers(0, len(num), (n_boot, len(num)))
    draws = num[idx].sum(1) / den[idx].sum(1)
    return Diff(num.sum() / den.sum(), *np.quantile(draws, [0.025, 0.975]))


def compare(df: pd.DataFrame, column: str, benchmark: str = "p_market", metric: str = "brier") -> Diff:
    """Mean score difference; negative means ``column`` beats ``benchmark``."""
    a, b = event_scores(df, column), event_scores(df, benchmark)
    return date_bootstrap((a[metric] - b[metric]).to_numpy(), np.ones(len(a)), a["target_date"])


def average_miss(df: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute error in degrees F: market-implied mean, raw NBM, model.

    The market's mean treats an open-ended bracket as one degree past its edge,
    which flatters neither side much because those rarely hold much weight.
    """
    mid = np.where(np.isinf(df["lo"]), df["hi"] - 0.5,
                   np.where(np.isinf(df["hi"]), df["lo"] + 0.5, (df["lo"] + df["hi"]) / 2))
    g = df.assign(w=df["p_market"] * mid).groupby(["snapshot", "event_ticker"], sort=False)
    e = g.agg(market=("w", "sum"), nbm=("mean", "first"), model=("model_mean", "first"),
              high=("high_f", "first")).dropna()
    miss = e[["market", "nbm", "model"]].sub(e["high"], axis=0).abs()
    return miss.groupby("snapshot", sort=False).mean().assign(city_days=e.groupby("snapshot").size())


def calibration(df: pd.DataFrame, column: str) -> pd.DataFrame:
    edges = [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1]
    g = df.groupby(pd.cut(df[column], edges, include_lowest=True), observed=True)
    return pd.DataFrame({"brackets": g.size(), "forecast": g[column].mean(), "happened": g["won"].mean()})


# ------------------------------------------------------------------ trading
def taker_trades(df: pd.DataFrame, column: str, min_edge: float) -> pd.DataFrame:
    """Buy at the quote whenever ``column`` beats it by ``min_edge`` after fees.

    One contract per signal, YES at the ask or NO at one minus the bid. Fee is
    0.07 P(1-P), before rounding, as on an order of ~100. Assumes the quoted
    size was there; we do not have historical depth.
    """
    p, won = df[column].to_numpy(float), df["won"].to_numpy(float)
    parts = []
    for side, price, prob, win in (
        ("yes", df["ask"].to_numpy(float), p, won),
        ("no", 1 - df["bid"].to_numpy(float), 1 - p, 1 - won),
    ):
        fee = 0.07 * price * (1 - price)
        take = (prob - price - fee > min_edge) & (price > 0) & (price < 1)
        t = df.loc[take, ["event_ticker", "ticker", "snapshot", "target_date", "station"]].copy()
        t["side"], t["price"], t["edge"] = side, price[take], (prob - price - fee)[take]
        t["pnl"] = (win - price - fee)[take]
        parts.append(t)
    return pd.concat(parts, ignore_index=True)
