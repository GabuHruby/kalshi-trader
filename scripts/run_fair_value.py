"""Score the weather fair-value model against Kalshi prices and write a report.

    python scripts/run_fair_value.py     # needs scripts/fetch_fair_value_data.py first
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from kalshi_trader.analysis import fair_value as fv
from kalshi_trader.data.stations import BY_SERIES
from kalshi_trader.models.daily_high import bracket_bounds


def load(cache: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    forecasts = pd.concat(map(pd.read_parquet, sorted((cache / "nbm").glob("*.parquet"))))
    forecasts["target_date"] = pd.to_datetime(forecasts["target_date"])
    obs = pd.read_parquet(cache / "observations.parquet").rename(columns={"date": "target_date"})
    obs["target_date"] = pd.to_datetime(obs["target_date"])

    rows = []
    for m in json.loads((cache / "markets.json").read_text()):
        if m["result"] not in ("yes", "no"):
            continue
        lo, hi = bracket_bounds(m)
        rows.append({
            "event_ticker": m["event_ticker"], "ticker": m["ticker"],
            "station": BY_SERIES[m["series"]].nbm,
            "target_date": pd.to_datetime(m["event_ticker"].split("-")[1], format="%y%b%d"),
            "lo": lo, "hi": hi, "won": m["result"] == "yes",
            "settled_f": pd.to_numeric(m.get("expiration_value"), errors="coerce"),
        })
    brackets = pd.DataFrame(rows)
    one_winner = brackets.groupby("event_ticker")["won"].transform("sum") == 1
    brackets = brackets[one_winner]

    parts = []
    for path in (cache / "quotes").glob("*.json"):
        for ticker, candles in json.loads(path.read_text()).items():
            parts += [(ticker, ts, bid, ask) for ts, bid, ask, _ in candles]
    quotes = pd.DataFrame(parts, columns=["ticker", "ts", "bid", "ask"])
    quotes["ts"] = pd.to_datetime(quotes["ts"], unit="s", utc=True)
    return forecasts, obs, brackets, quotes


def score_table(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = {}
    for col in columns:
        s = fv.event_scores(df, col)
        row = {"Brier": s["brier"].mean(), "log loss": s["logloss"].mean()}
        if col != "p_market":
            row["Brier vs market (95% CI)"] = str(fv.compare(df, col))
            row["log loss vs market (95% CI)"] = str(fv.compare(df, col, metric="logloss"))
        rows[col.removeprefix("p_")] = row
    return pd.DataFrame(rows).T.fillna("")


def trade_table(df: pd.DataFrame, column: str) -> pd.DataFrame:
    rows = {}
    for edge in (0.0, 0.02, 0.05, 0.10):
        t = fv.taker_trades(df, column, edge)
        if t.empty:
            continue
        d = fv.date_bootstrap(t["pnl"].to_numpy(), pd.Series(1.0, t.index).to_numpy(), t["target_date"])
        rows[f">{100 * edge:.0f}c"] = {
            "trades": len(t), "expected (c)": round(100 * t["edge"].mean(), 2),
            "realised (c)": round(100 * d.estimate, 2),
            "95% CI (c)": f"{100 * d.lo:+.2f} to {100 * d.hi:+.2f}",
        }
    return pd.DataFrame(rows).T


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--cache", type=Path, default=Path("data/cache/fair_value"))
    ap.add_argument("--out", type=Path, default=Path("reports/weather_fair_value.md"))
    args = ap.parse_args()
    forecasts, obs, brackets, quotes = load(args.cache)

    with ProcessPoolExecutor(4) as pool:
        jobs = [pool.submit(fv.walk_forward, forecasts, obs, brackets, quotes, s) for s in fv.SNAPSHOTS]
        df = pd.concat([fv.add_blend(j.result()) for j in jobs], ignore_index=True)
    df.to_parquet(args.cache / "scored.parquet", index=False)

    settled = brackets.drop_duplicates("event_ticker").merge(obs, on=["station", "target_date"])
    settled = settled.dropna(subset=["settled_f"])  # Kalshi left it blank before mid-Jan 2026
    agree = (settled["settled_f"].round() == settled["high_f"]).mean()
    late = df.dropna(subset=["p_blend"])
    base, all_cols = ["p_market", "p_nbm", "p_model"], ["p_market", "p_nbm", "p_model", "p_sharp", "p_blend"]

    out = ["# Weather fair-value model: scored against Kalshi", ""]
    out += [f"{df['event_ticker'].nunique():,} city-days, {df['target_date'].min():%Y-%m-%d} to "
            f"{df['target_date'].max():%Y-%m-%d}, {len(fv.SNAPSHOTS)} snapshots per day. Lower scores are better; "
            "a negative difference means better than the market. Brier is summed over a day's brackets. "
            "Intervals come from resampling calendar dates.",
            f"The archived station high equals Kalshi's settlement value on {agree:.2%} of the {len(settled):,} days that have both.", ""]
    out += ["## All snapshots pooled", "", score_table(df, base).to_markdown(floatfmt=".4f"), "",
            f"With the walk-forward blend (from {late['target_date'].min():%Y-%m-%d}, once it had history to fit on):",
            "", score_table(late, all_cols).to_markdown(floatfmt=".4f"), ""]
    out += ["`sharp` is the market price corrected for its own bias, with no model in it. So the model's "
            f"contribution is blend minus sharp: Brier {fv.compare(late, 'p_blend', 'p_sharp')}, "
            f"log loss {fv.compare(late, 'p_blend', 'p_sharp', 'logloss')}.", "",
            "## Average miss in degrees F", "", fv.average_miss(df).to_markdown(floatfmt=".2f"), ""]
    out += ["## By snapshot (blend period)", ""]
    for name, g in late.groupby("snapshot", sort=False):
        a, b = fv.fit_pool(g)
        out += [f"### {name}", "", score_table(g, all_cols).to_markdown(floatfmt=".4f"), "",
                f"Blend weights over the whole period: market {a:.2f}, model {b:.2f}.", ""]
    out += ["## By city, model minus market Brier (all snapshots)", ""]
    city = {s: {"market": fv.event_scores(g, "p_market")["brier"].mean(),
                "model": fv.event_scores(g, "p_model")["brier"].mean(),
                "difference (95% CI)": str(fv.compare(g, "p_model"))} for s, g in df.groupby("station")}
    out += [pd.DataFrame(city).T.to_markdown(floatfmt=".4f"), "", "## By month", ""]
    month = {str(m): {"model - market": str(fv.compare(g, "p_model"))}
             for m, g in df.groupby(df["target_date"].dt.to_period("M"))}
    out += [pd.DataFrame(month).T.to_markdown(), "", "## Calibration", ""]
    for col in base:
        out += [f"### {col.removeprefix('p_')}", "", fv.calibration(df, col).to_markdown(floatfmt=".3f"), ""]
    out += ["## Hypothetical taker trades", "",
            "One contract at the quoted bid/ask whenever fair value beats it by the threshold after fees.", ""]
    for col, g in (("p_model", df), ("p_sharp", late), ("p_blend", late)):
        out += [f"### Using {col.removeprefix('p_')}", "", trade_table(g, col).to_markdown(), ""]
    args.out.write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
