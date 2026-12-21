"""Did passive (maker) liquidity make money in Kalshi markets, historically?

Method
------
Every Kalshi trade has a *taker* (the order that crossed the spread) and a
*maker* (the resting limit order it hit). The public trade tape records the
price, size, and which outcome the taker bought. Once the market settles we
know who won, so we can score every trade from both sides:

    taker gross P&L per contract = 1[taker side won] - taker price
    maker gross P&L per contract = -(taker gross P&L)          (zero-sum)

Fees are then subtracted: takers pay ``ceil(0.07 * C * P * (1 - P))`` dollars
per order, and makers pay nothing on most non-sports series (a 0.0175
coefficient where maker fees apply; configurable).

Because only *filled* maker orders appear on the tape, the maker P&L already
includes adverse selection: if bots pick off stale quotes after a forecast
update, those fills show up here as losing maker trades. What it does **not**
tell us is whether *our* quotes would have been filled (queue position), so
treat the result as "the average resting order that got hit", an upper-ish
bound for a newcomer at the back of the queue.

Three cuts answer the specific questions behind the strategy:

* by the price the taker paid -> does selling cheap longshots pay (the
  favorite-longshot bias)?
* by hours to close and UTC hour -> is there a time window, e.g. right after
  NBM/HRRR runs or late in the day when observations arrive, where makers get
  picked off?
* by month -> is the edge decaying as bots crowd in?

Uncertainty is estimated with a bootstrap clustered by *event* (one city-day):
brackets of the same day settle on one temperature, so their trades are not
independent and a naive per-trade standard error would be far too small.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

TAKER_FEE_RATE = 0.07
DEFAULT_MAKER_FEE_RATE = 0.0  # weather series carry no maker fee (verify per series)

PRICE_BUCKETS = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 1.0]
HOURS_TO_CLOSE_BUCKETS = [0, 1, 3, 6, 12, 24, 48, 24 * 7, float("inf")]

# Local time zone of each city's settlement station, so time-of-day effects
# (afternoon observations of the daily high) line up across cities.
SERIES_TZ = {
    "KXHIGHNY": "America/New_York", "KXHIGHPHIL": "America/New_York",
    "KXHIGHMIA": "America/New_York", "KXHIGHCHI": "America/Chicago",
    "KXHIGHAUS": "America/Chicago", "KXHIGHDEN": "America/Denver",
    "KXHIGHLAX": "America/Los_Angeles",
}


# --------------------------------------------------------------------- fees
def kalshi_fee(rate: float, price: np.ndarray | float, count: np.ndarray | float):
    """Kalshi's quadratic fee, rounded *up* to the next cent.

    Kalshi rounds per order; the tape gives us trades, and one order can fill
    across several trades, so per-trade rounding slightly overstates fees.
    That bias is conservative for the maker (it only matters when the maker
    fee rate is non-zero) and conservative against the taker.
    """
    raw = rate * np.asarray(count) * np.asarray(price) * (1 - np.asarray(price))
    # subtract a tiny epsilon so exact cents (e.g. 0.07 * 1 * 0.5 * 0.5 * 100
    # computed as 1.7500000000000002) do not round up a whole extra cent
    return np.ceil(np.round(raw * 100, 9) - 1e-9) / 100


# ------------------------------------------------------------ normalisation
def _num(df: pd.DataFrame, new: str, old: str, scale: float = 1.0) -> pd.Series:
    """Read a fixed-point ``*_dollars``/``*_fp`` string column, falling back to
    the legacy integer column (cents or contracts) used by older API versions."""
    if new in df.columns and df[new].notna().any():
        return pd.to_numeric(df[new], errors="coerce")
    if old in df.columns:
        return pd.to_numeric(df[old], errors="coerce") / scale
    raise KeyError(f"neither {new!r} nor {old!r} present")


def normalize_trades(raw: Iterable[dict] | pd.DataFrame) -> pd.DataFrame:
    """Raw API trade dicts -> tidy frame with numeric dollars and UTC times."""
    df = raw.copy() if isinstance(raw, pd.DataFrame) else pd.DataFrame(list(raw))
    out = pd.DataFrame(
        {
            "trade_id": df["trade_id"],
            "ticker": df["ticker"],
            "created_time": pd.to_datetime(df["created_time"], utc=True, format="ISO8601"),
            "yes_price": _num(df, "yes_price_dollars", "yes_price", 100.0),
            "count": _num(df, "count_fp", "count"),
        }
    )
    side_col = "taker_outcome_side" if "taker_outcome_side" in df.columns else "taker_side"
    out["taker_side"] = df[side_col].str.lower()
    if "is_block_trade" in df.columns:
        out = out[~df["is_block_trade"].fillna(False).astype(bool)]
    bad = ~out["taker_side"].isin(["yes", "no"]) | out["yes_price"].isna()
    return out[~bad].reset_index(drop=True)


def normalize_markets(raw: Iterable[dict] | pd.DataFrame) -> pd.DataFrame:
    df = raw.copy() if isinstance(raw, pd.DataFrame) else pd.DataFrame(list(raw))
    out = pd.DataFrame(
        {
            "ticker": df["ticker"],
            "event_ticker": df["event_ticker"],
            "result": df["result"].str.lower(),
            "close_time": pd.to_datetime(df["close_time"], utc=True, format="ISO8601"),
        }
    )
    out["series"] = df["series"] if "series" in df.columns else df["event_ticker"].str.split("-").str[0]
    return out[out["result"].isin(["yes", "no"])].reset_index(drop=True)


# ------------------------------------------------------------------ scoring
def score_trades(
    trades: pd.DataFrame,
    markets: pd.DataFrame,
    maker_fee_rate: float = DEFAULT_MAKER_FEE_RATE,
    taker_fee_rate: float = TAKER_FEE_RATE,
) -> pd.DataFrame:
    """Attach settlement and compute per-trade maker/taker P&L in dollars."""
    df = trades.merge(markets, on="ticker", how="inner", validate="many_to_one")
    taker_yes = df["taker_side"].eq("yes")
    df["taker_price"] = np.where(taker_yes, df["yes_price"], 1 - df["yes_price"])
    df["maker_price"] = 1 - df["taker_price"]
    df["taker_won"] = df["result"].eq(df["taker_side"])

    df["taker_gross"] = (df["taker_won"].astype(float) - df["taker_price"]) * df["count"]
    df["maker_gross"] = -df["taker_gross"]
    df["taker_fee"] = kalshi_fee(taker_fee_rate, df["taker_price"], df["count"])
    df["maker_fee"] = kalshi_fee(maker_fee_rate, df["maker_price"], df["count"])
    df["taker_net"] = df["taker_gross"] - df["taker_fee"]
    df["maker_net"] = df["maker_gross"] - df["maker_fee"]
    df["maker_capital"] = df["maker_price"] * df["count"]  # cash the maker put at risk

    df["hours_to_close"] = (df["close_time"] - df["created_time"]).dt.total_seconds() / 3600
    df["utc_hour"] = df["created_time"].dt.hour
    df["local_hour"] = df["utc_hour"]  # fallback for unknown series
    for series, tz in SERIES_TZ.items():
        m = df["series"].eq(series)
        if m.any():
            df.loc[m, "local_hour"] = df.loc[m, "created_time"].dt.tz_convert(tz).dt.hour
    df["month"] = df["created_time"].dt.strftime("%Y-%m")
    df["taker_price_bucket"] = pd.cut(df["taker_price"], PRICE_BUCKETS, include_lowest=True)
    df["hours_to_close_bucket"] = pd.cut(df["hours_to_close"], HOURS_TO_CLOSE_BUCKETS, right=False)
    return df


def add_markouts(scored: pd.DataFrame, horizons_min: Sequence[int] = (5, 60)) -> pd.DataFrame:
    """Maker mark-out: how far price moved against the maker after the fill.

    The YES price at ``t + h`` is proxied by the last trade at or before then
    in the same market (or the settlement value if the market closed first).
    Mark-out per contract, signed from the maker's side:

        maker long YES (taker bought NO):  p(t+h) - p(t)
        maker short YES (taker bought YES): p(t) - p(t+h)

    Persistently negative short-horizon mark-outs mean informed takers (bots
    reacting to new forecasts) are picking off resting quotes.
    """
    df = scored.sort_values("created_time").copy()
    maker_dir = np.where(df["taker_side"].eq("yes"), -1.0, 1.0)
    settle = df["result"].eq("yes").astype(float)
    tape = df[["ticker", "created_time", "yes_price"]].rename(
        columns={"created_time": "t", "yes_price": "p_future"}
    )
    for h in horizons_min:
        probe = df[["ticker", "created_time", "close_time"]].copy()
        probe["t"] = probe["created_time"] + pd.Timedelta(minutes=h)
        probe["_row"] = np.arange(len(probe))
        probe = probe.sort_values("t")
        merged = pd.merge_asof(probe, tape.sort_values("t"), on="t", by="ticker", direction="backward")
        merged = merged.sort_values("_row")
        future = merged["p_future"].to_numpy()
        closed = (merged["t"] >= merged["close_time"]).to_numpy()
        future = np.where(closed, settle.to_numpy(), future)
        df[f"markout_{h}m"] = maker_dir * (future - df["yes_price"].to_numpy())
    df["markout_settle"] = maker_dir * (settle.to_numpy() - df["yes_price"].to_numpy())
    return df


# --------------------------------------------------------------- summaries
def summarize(scored: pd.DataFrame, by: str | list[str] | None = None) -> pd.DataFrame:
    """Contract-weighted maker results, optionally grouped."""

    def agg(g: pd.DataFrame) -> pd.Series:
        contracts = g["count"].sum()
        row = {
            "trades": len(g),
            "contracts": contracts,
            "events": g["event_ticker"].nunique(),
            "avg_taker_price": np.average(g["taker_price"], weights=g["count"]),
            "taker_win_rate": np.average(g["taker_won"], weights=g["count"]),
            "maker_net_$": g["maker_net"].sum(),
            "maker_net_per_contract_c": 100 * g["maker_net"].sum() / contracts,
            "maker_return_on_capital": g["maker_net"].sum() / g["maker_capital"].sum(),
            "taker_net_per_contract_c": 100 * g["taker_net"].sum() / contracts,
        }
        for col in g.columns:
            if col.startswith("markout_"):
                row[f"{col}_c"] = 100 * np.average(g[col], weights=g["count"])
        return pd.Series(row)

    if by is None:
        return agg(scored).to_frame("all").T
    return scored.groupby(by, observed=True).apply(agg, include_groups=False)


@dataclass(frozen=True)
class BootstrapCI:
    estimate: float
    lo: float
    hi: float
    p_le_zero: float  # share of bootstrap draws with estimate <= 0


def bootstrap_maker_edge(
    scored: pd.DataFrame,
    n_boot: int = 2000,
    seed: int = 0,
    level: float = 0.95,
    metric: str = "per_contract",
) -> BootstrapCI:
    """Event-clustered bootstrap of maker net P&L (cents per contract, or
    return on capital with ``metric="return_on_capital"``)."""
    denom_col = "count" if metric == "per_contract" else "maker_capital"
    scale = 100.0 if metric == "per_contract" else 1.0
    by_event = scored.groupby("event_ticker")[["maker_net", denom_col]].sum()
    num, den = by_event["maker_net"].to_numpy(), by_event[denom_col].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(by_event), size=(n_boot, len(by_event)))
    draws = scale * num[idx].sum(axis=1) / den[idx].sum(axis=1)
    alpha = (1 - level) / 2
    return BootstrapCI(
        estimate=scale * num.sum() / den.sum(),
        lo=float(np.quantile(draws, alpha)),
        hi=float(np.quantile(draws, 1 - alpha)),
        p_le_zero=float((draws <= 0).mean()),
    )


def calibration_table(scored: pd.DataFrame) -> pd.DataFrame:
    """Contract-weighted realized YES frequency vs. traded YES price.

    If cheap contracts settle YES less often than their price implies, the
    favorite-longshot bias is present and selling longshots is +EV before
    adverse selection.
    """
    df = scored.assign(
        yes_won=scored["result"].eq("yes").astype(float),
        bucket=pd.cut(scored["yes_price"], PRICE_BUCKETS, include_lowest=True),
    )

    def agg(g: pd.DataFrame) -> pd.Series:
        w = g["count"]
        p = np.average(g["yes_price"], weights=w)
        y = np.average(g["yes_won"], weights=w)
        return pd.Series(
            {"contracts": w.sum(), "events": g["event_ticker"].nunique(),
             "avg_yes_price": p, "yes_rate": y, "yes_rate_minus_price": y - p}
        )

    return df.groupby("bucket", observed=True).apply(agg, include_groups=False)


def fmt_ci(ci: BootstrapCI, unit: str = "c") -> str:
    def f(x: float) -> str:
        return f"{x:+.2f}{unit}" if unit == "c" else f"{100 * x:+.2f}%"
    if math.isnan(ci.estimate):
        return "n/a"
    return f"{f(ci.estimate)} (95% CI {f(ci.lo)} to {f(ci.hi)}, P(<=0) = {ci.p_le_zero:.3f})"
