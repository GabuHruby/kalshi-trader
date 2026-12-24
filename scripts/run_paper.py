"""Replay recordings through the paper strategies, then write a report and logs.

Every variant sees the same data, so differences between rows come from the
strategy (or the queue assumption) and not from the day.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from kalshi_trader.data.kalshi_client import KalshiClient
from kalshi_trader.paper.recorder import read_records
from kalshi_trader.paper.report import render
from kalshi_trader.paper.simulator import Simulator, TapeBenchmark
from kalshi_trader.paper.strategy import StrategyConfig

STRATEGIES = [
    StrategyConfig("longshot"),
    StrategyConfig("longshot, no kill switch", kill_switch=False),
    StrategyConfig("longshot, no skew", gamma=0.0),
    StrategyConfig("both sides", min_bid=2),
]
QUEUE_MODELS = ["back", "prorata"]


def recordings(folder: Path) -> list[Path]:
    paths = sorted(folder.glob("weather-*.jsonl.gz"))
    if not paths:
        raise SystemExit(f"no recordings in {folder}; run scripts/record_weather.py first")
    return paths


def simulate(folder: Path, strategy: StrategyConfig, queue_model: str) -> Simulator:
    sim = Simulator(strategy, queue_model)
    for rec in read_records(recordings(folder)):
        sim.handle(rec)
    return sim


def benchmark(folder: Path) -> tuple[list[dict], dict[str, Any]]:
    tape = TapeBenchmark()
    first = last = None
    gaps, seconds = 0, 0.0
    lags: list[float] = []  # how late the recorder learned of each trade
    for rec in read_records(recordings(folder)):
        tape.handle(rec)
        if rec["k"] == "tape":
            lags += [rec["t"] - t["ts"] for t in rec["trades"]]
        if rec["k"] == "book":
            if last is None:
                first = rec["t"]
            elif rec["t"] - last > 5:
                gaps += 1
            else:
                seconds += rec["t"] - last
            last = rec["t"]
    if last is None:
        raise SystemExit("the recordings hold no order books")

    def stamp(ts: float) -> str:
        return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d %H:%M")

    return tape.rows, {
        "start": stamp(first), "end": stamp(last), "hours": seconds / 3600, "gaps": gaps,
        "lag": float(np.median(lags)) if lags else 0.0,
    }


def fetch_results(tickers: list[str], cache: Path) -> dict[str, str]:
    """Settlement results, cached because they never change."""
    known = json.loads(cache.read_text()) if cache.exists() else {}
    missing = [t for t in tickers if t not in known]
    client = KalshiClient(min_interval_s=0.7)
    for i in range(0, len(missing), 50):
        page = client._get("/markets", {"tickers": ",".join(missing[i : i + 50]), "limit": 200})
        for m in page["markets"]:
            if m.get("result") in ("yes", "no"):
                known[m["ticker"]] = m["result"]
    cache.write_text(json.dumps(known, indent=0, sort_keys=True))
    return known


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/live"))
    ap.add_argument("--report", type=Path, default=Path("reports/weather_paper.md"))
    ap.add_argument("--logs", type=Path, default=Path("data/paper_logs"))
    args = ap.parse_args()

    with ProcessPoolExecutor() as pool:
        tape_job = pool.submit(benchmark, args.data)
        jobs = [pool.submit(simulate, args.data, s, q) for s in STRATEGIES for q in QUEUE_MODELS]
        tape_rows, coverage = tape_job.result()
        sims = [j.result() for j in jobs]

    tickers = sorted({r["ticker"] for r in tape_rows})
    results = fetch_results(tickers, args.data / "results.json")

    args.logs.mkdir(parents=True, exist_ok=True)
    for kind, rows_of in (
        ("orders", Simulator.order_rows),
        ("fills", lambda s: s.fill_rows),
        ("kills", lambda s: s.kill_rows),
    ):
        frames = [
            pd.DataFrame(rows_of(s)).assign(strategy=s.strategy.name, queue=s.queue_model) for s in sims
        ]
        pd.concat(frames).to_csv(args.logs / f"{kind}.csv", index=False)

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render(sims, tape_rows, results, coverage))
    print(f"wrote {args.report} and logs in {args.logs}")


if __name__ == "__main__":
    main()
