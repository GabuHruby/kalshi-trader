"""Score a paper run and write it up as Markdown."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from kalshi_trader.paper.simulator import Simulator

MIN_EVENTS_FOR_CI = 20  # city-days; fewer give a meaningless interval


def per_contract(df: pd.DataFrame, col: str) -> float:
    """Size-weighted mean, skipping rows without a value."""
    ok = df[df[col].notna()] if len(df) else df
    return float(np.average(ok[col].astype(float), weights=ok["size"])) if len(ok) else np.nan


def add_settlement(rows: list[dict], results: dict[str, str]) -> pd.DataFrame:
    """Attach settled P&L in cents per contract (maker fee is zero on this series)."""
    cols = ["ticker", "event", "side", "price", "size", "ts", "how", "markout_60s", "markout_300s"]
    df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols)
    result = df["ticker"].map(results)
    won = (result == df["side"]).astype(float) * 100
    df["settle_pnl"] = (won - df["price"].astype(float)).where(result.notna())
    return df


def clustered_ci(df: pd.DataFrame, col: str, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap interval that resamples whole city-days."""
    ok = df[df[col].notna()]
    value = (ok[col].astype(float) * ok["size"]).groupby(ok["event"]).sum().to_numpy()
    size = ok["size"].groupby(ok["event"]).sum().to_numpy()
    if len(size) < MIN_EVENTS_FOR_CI:
        return np.nan, np.nan
    draws = np.random.default_rng(seed).integers(0, len(size), (n_boot, len(size)))
    means = value[draws].sum(axis=1) / size[draws].sum(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def eligible(tape: pd.DataFrame, sim: Simulator) -> pd.DataFrame:
    """Tape fills that our strategy would have been willing to make."""
    return tape[tape["price"].between(sim.strategy.min_bid, sim.strategy.max_bid)]


def summarize(sim: Simulator, tape: pd.DataFrame, results: dict[str, str]) -> dict[str, Any]:
    fills = add_settlement(sim.fill_rows, results)
    orders = pd.DataFrame(sim.order_rows())
    pool = eligible(tape, sim)
    contracts = fills["size"].sum()
    live = orders[orders["ahead_at_entry"].notna()] if len(orders) else orders
    how = fills.groupby("how")["size"].sum() / contracts if contracts else {}
    lo, hi = clustered_ci(fills, "settle_pnl")
    return {
        "strategy": sim.strategy.name,
        "queue": sim.queue_model,
        "orders": len(orders),
        "orders hit": f"{(live['filled'] > 0).mean():.1%}" if len(live) else "n/a",
        "median ahead": live["ahead_at_entry"].median() if len(live) else np.nan,
        "contracts": contracts,
        "share of tape": f"{contracts / pool['size'].sum():.2%}" if len(pool) else "n/a",
        "moved through us": f"{how.get('through', 0) + how.get('crossed', 0):.0%}" if contracts else "n/a",
        "mark-out 1m (c)": per_contract(fills, "markout_60s"),
        "mark-out 5m (c)": per_contract(fills, "markout_300s"),
        "all makers 5m (c)": per_contract(pool, "markout_300s"),
        "P&L at mid ($)": sim.equity(),
        "settled (c)": per_contract(fills, "settle_pnl"),
        "95% CI": f"{lo:+.2f} to {hi:+.2f}" if np.isfinite(lo) else "too few days",
        "all makers settled (c)": per_contract(pool, "settle_pnl"),
    }


def detail_view(sims: list[Simulator]) -> list[Simulator]:
    """The pessimistic queue model only; the summary already compares the two."""
    return [s for s in sims if s.queue_model == "back"] or sims


def by_fill_type(sims: list[Simulator], results: dict[str, str]) -> pd.DataFrame:
    rows = []
    for sim in sims:
        for how, g in add_settlement(sim.fill_rows, results).groupby("how"):
            rows.append(
                {
                    "strategy": sim.strategy.name, "queue": sim.queue_model, "fill type": how,
                    "contracts": g["size"].sum(), "mark-out 1m (c)": per_contract(g, "markout_60s"),
                    "mark-out 5m (c)": per_contract(g, "markout_300s"),
                    "settled (c)": per_contract(g, "settle_pnl"),
                }
            )
    return pd.DataFrame(rows)


def by_city(sims: list[Simulator], results: dict[str, str]) -> pd.DataFrame:
    rows = []
    for sim in sims:
        fills = add_settlement(sim.fill_rows, results)
        for city, g in fills.groupby(fills["ticker"].str.split("-").str[0]):
            rows.append(
                {
                    "strategy": sim.strategy.name, "queue": sim.queue_model, "city": city,
                    "contracts": g["size"].sum(), "mark-out 5m (c)": per_contract(g, "markout_300s"),
                    "settled (c)": per_contract(g, "settle_pnl"),
                }
            )
    return pd.DataFrame(rows)


def kill_counts(sims: list[Simulator]) -> pd.DataFrame:
    rows = [
        {"strategy": s.strategy.name, "queue": s.queue_model, "rule": k["rule"]}
        for s in sims
        for k in s.kill_rows
    ]
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).value_counts().rename("firings").reset_index().sort_values(
        ["strategy", "queue", "rule"]
    )


def render(
    sims: list[Simulator], tape_rows: list[dict], results: dict[str, str], coverage: dict[str, Any]
) -> str:
    tape = add_settlement(tape_rows, results)
    settled = tape.loc[tape["settle_pnl"].notna(), "event"].nunique()

    detail = detail_view(sims)

    def table(df: pd.DataFrame) -> str:
        return df.to_markdown(index=False, floatfmt=".2f") if len(df) else "_none_"

    return "\n".join(
        [
            "# Weather paper-trading report",
            "",
            f"Recorded {coverage['start']} to {coverage['end']} UTC: {coverage['hours']:.1f} h of data, "
            f"{coverage['gaps']} gaps over 5 s, trades seen a median {coverage['lag']:.1f} s late, {len(tape):,} trades, {tape['size'].sum():,.0f} contracts, "
            f"{tape['event'].nunique()} city-days traded, {settled} settled.",
            "",
            "Pretend orders only. `queue` is the assumption about who cancels: `back` (behind us, the "
            "pessimistic case) or `prorata`. \"Moved through us\" is the share of contracts filled because "
            "the price passed our level rather than because our turn came. \"All makers\" scores every "
            "maker on the tape in the same price range over the same period.",
            "",
            "## Summary",
            "",
            table(pd.DataFrame([summarize(s, tape, results) for s in sims])),
            "",
            "The tables below use the `back` queue model.",
            "",
            "## By fill type",
            "",
            table(by_fill_type(detail, results)),
            "",
            "## By city",
            "",
            table(by_city(detail, results)),
            "",
            "## Kill switch firings",
            "",
            table(kill_counts(detail)),
            "",
        ]
    )
