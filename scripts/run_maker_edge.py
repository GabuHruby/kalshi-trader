"""Score cached weather trades from the maker's side and write a report.

    python scripts/run_maker_edge.py                       # default: no maker fee
    python scripts/run_maker_edge.py --maker-fee-rate 0.0175  # stress test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from kalshi_trader.analysis import maker_edge as me


def load(cache: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load the cache one market file at a time into compact dtypes.

    A year of seven cities is ~5 GB of JSON; building one giant list of dicts
    runs out of memory, so each file is normalised on its own and only the
    columns the analysis needs are kept.
    """
    markets, frames, fees = [], [], {}
    for sdir in sorted(p for p in cache.iterdir() if (p / "markets.json").exists()):
        meta = json.loads((sdir / "series.json").read_text())
        fees[sdir.name] = (meta.get("fee_type"), meta.get("fee_multiplier"))
        markets += json.loads((sdir / "markets.json").read_text())
        for f in sorted((sdir / "trades").glob("*.json")):
            raw = json.loads(f.read_text())
            if raw:
                t = me.normalize_trades(raw).drop(columns="trade_id")
                t["taker_side"] = t["taker_side"].astype("category")
                frames.append(t)
    trades = pd.concat(frames, ignore_index=True)
    trades["ticker"] = trades["ticker"].astype("category")
    trades["taker_side"] = trades["taker_side"].astype(str)
    return trades, me.normalize_markets(markets), fees


def table(df: pd.DataFrame, cols: list[str]) -> str:
    cols = [c for c in cols if c in df.columns]
    return df[cols].round(4).to_markdown()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    ap.add_argument("--maker-fee-rate", type=float, default=me.DEFAULT_MAKER_FEE_RATE)
    ap.add_argument("--out", type=Path, default=Path("reports/weather_maker_edge.md"))
    ap.add_argument("--save-scored", action="store_true", help="pickle the per-trade frame")
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    trades, markets, fees = load(args.cache)
    s = me.add_markouts(me.score_trades(trades, markets, maker_fee_rate=args.maker_fee_rate))
    if args.save_scored:
        s.to_pickle(args.cache / "scored_trades.pkl")  # gitignored

    cols = ["trades", "contracts", "events", "avg_taker_price", "taker_win_rate",
            "maker_net_$", "maker_net_per_contract_c", "maker_return_on_capital",
            "taker_net_per_contract_c", "markout_5m_c", "markout_60m_c", "markout_settle_c"]
    ci_c = me.bootstrap_maker_edge(s)
    ci_r = me.bootstrap_maker_edge(s, metric="return_on_capital")
    longshot = s[s["taker_price"] <= 0.10]
    out = [
        "# Weather maker edge: historical check",
        "",
        f"Trades: {len(s):,} | contracts: {s['count'].sum():,.0f} | events (city-days): "
        f"{s['event_ticker'].nunique():,} | {s['created_time'].min():%Y-%m-%d} to "
        f"{s['created_time'].max():%Y-%m-%d}",
        f"Maker fee rate assumed: {args.maker_fee_rate}. Series fee types from the API: {fees}",
        "",
        "## Headline (event-clustered bootstrap)",
        f"- Maker net per contract: {me.fmt_ci(ci_c)}",
        f"- Maker return on capital: {me.fmt_ci(ci_r, unit='%')}",
    ]
    if len(longshot):
        ci_l = me.bootstrap_maker_edge(longshot)
        out.append(f"- Selling longshots (taker paid <= 10c): {me.fmt_ci(ci_l)}")
    # 1c/99c trades are mostly "already decided" contracts late in the day,
    # where a newcomer would sit at the back of a huge queue. Check the edge
    # survives without them.
    mid = s[s["taker_price"].between(0.03, 0.97)]
    out.append(f"- Excluding prices below 3c or above 97c: {me.fmt_ci(me.bootstrap_maker_edge(mid))}")
    out += ["", "## Per city (event-clustered bootstrap, cents per contract)"]
    for series, g in s.groupby("series"):
        out.append(f"- {series}: {me.fmt_ci(me.bootstrap_maker_edge(g))}")
    out += ["", "## Per calendar quarter"]
    for q, g in s.groupby(s["created_time"].dt.tz_localize(None).dt.to_period("Q")):
        out.append(f"- {q}: {me.fmt_ci(me.bootstrap_maker_edge(g))}")
    sections = [
        ("Overall", me.summarize(s)),
        ("By city (series)", me.summarize(s, "series")),
        ("By price the taker paid (longshot test)", me.summarize(s, "taker_price_bucket")),
        ("By hours to close", me.summarize(s, "hours_to_close_bucket")),
        ("By local hour of trade (observation timing)", me.summarize(s, "local_hour")),
        ("By UTC hour of trade (forecast-run timing)", me.summarize(s, "utc_hour")),
        ("By month (is the edge decaying?)", me.summarize(s, "month")),
    ]
    for title, df in sections:
        out += ["", f"## {title}", "", table(df, cols)]
    out += ["", "## Calibration (YES price vs realized YES rate)", "",
            me.calibration_table(s).round(4).to_markdown()]
    args.out.write_text("\n".join(out) + "\n")
    print("\n".join(out[:40]))


if __name__ == "__main__":
    main()
