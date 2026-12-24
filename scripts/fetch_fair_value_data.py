"""Download everything the weather fair-value model needs. Resumable.

    python scripts/fetch_fair_value_data.py forecasts      # NBM bulletins, ~10 min
    python scripts/fetch_fair_value_data.py observations   # GHCN-Daily highs, seconds
    python scripts/fetch_fair_value_data.py markets        # Kalshi hourly bid/ask, ~1-2 h

The three parts are independent and can run at the same time. Output goes to
data/cache/fair_value/ (gitignored). No API keys needed.
"""

from __future__ import annotations

import argparse
import io
import itertools
import json
import logging
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

from kalshi_trader.data.kalshi_client import KalshiClient, _to_unix, candle_quotes
from kalshi_trader.data.nbm import CYCLES, NbmArchive, parse_block, to_record
from kalshi_trader.data.stations import STATIONS

log = logging.getLogger("fetch")
GHCN = "https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/{}.csv"


def fetch_forecasts(out: Path, start: date, end: date, workers: int) -> None:
    """One parquet per month; finished months are skipped on re-run."""
    archive = NbmArchive()
    days = pd.date_range(start, end, freq="D")
    (out / "nbm").mkdir(parents=True, exist_ok=True)
    for month, group in days.groupby(days.strftime("%Y-%m")).items():
        path = out / "nbm" / f"{month}.parquet"
        if path.exists():
            continue

        def one_run(job: tuple[date, int]) -> tuple[list[dict], int]:
            day, cycle = job
            rows, missing = [], 0
            for s in STATIONS:
                got = archive.block(s.nbm, day, cycle)
                if got is None:
                    missing += 1
                    continue
                try:
                    rows += [to_record(f) for f in parse_block(*got)]
                except ValueError as exc:
                    log.warning("unparseable block: %s", exc)
                    missing += 1
            return rows, missing

        jobs = [(d.date(), c) for d in group for c in CYCLES]
        with ThreadPoolExecutor(workers) as pool:
            results = list(pool.map(one_run, jobs))
        rows = [r for chunk, _ in results for r in chunk]
        log.info("%s: %d forecasts, %d station-runs missing", month, len(rows),
                 sum(m for _, m in results))
        # The current month is incomplete, so leave it uncached.
        name = path if group[-1].date() < end else path.with_suffix(".partial.parquet")
        pd.DataFrame(rows).to_parquet(name, index=False)


def fetch_observations(out: Path, start: date) -> None:
    frames = []
    for s in STATIONS:
        text = requests.get(GHCN.format(s.ghcn), timeout=120).text
        df = pd.read_csv(io.StringIO(text), usecols=["DATE", "ELEMENT", "DATA_VALUE", "Q_FLAG"],
                         dtype={"DATE": str, "Q_FLAG": str})
        df = df[df["ELEMENT"].eq("TMAX") & df["Q_FLAG"].isna()]
        df = df[df["DATE"] >= f"{start:%Y%m%d}"]
        frames.append(pd.DataFrame({
            "station": s.nbm,
            "date": pd.to_datetime(df["DATE"]).dt.date,
            # GHCN stores tenths of a degree C converted from whole degrees F;
            # rounding recovers the original integer.
            "high_f": (df["DATA_VALUE"] * 0.18 + 32).round().astype(int),
        }))
    obs = pd.concat(frames, ignore_index=True)
    obs.to_parquet(out / "observations.parquet", index=False)
    log.info("%d observed highs through %s", len(obs), obs["date"].max())


def fetch_markets(out: Path, start: date, workers: int, min_interval: float) -> None:
    """Hourly closing bid/ask of every settled bracket. One JSON per event.

    Events are fetched in a fixed random order, so an interrupted run leaves an
    unbiased sample of days and cities rather than only the first ones.
    """
    qdir = out / "quotes"
    qdir.mkdir(parents=True, exist_ok=True)
    since = datetime.combine(start, datetime.min.time(), timezone.utc)
    cutoffs = KalshiClient(max_retries=200).cutoffs()
    local, done = threading.local(), itertools.count(1)

    def client() -> KalshiClient:  # one per thread; the client is not thread safe
        if not hasattr(local, "client"):
            local.client = KalshiClient(min_interval_s=min_interval, max_retries=200)
            local.client._cutoffs = cutoffs
        return local.client

    def list_series(series: str) -> list[dict]:
        rows = [m for m in client().settled_markets(series)
                if datetime.fromisoformat(m["close_time"].replace("Z", "+00:00")) >= since]
        log.info("%s: %d settled brackets", series, len(rows))
        return [{**m, "series": series} for m in rows]

    def one_event(brackets: list[dict]) -> None:
        event, series = brackets[0]["event_ticker"], brackets[0]["series"]
        o = min(_to_unix(m["open_time"]) for m in brackets)
        c = max(_to_unix(m["close_time"]) for m in brackets)
        candles = {}
        if c >= cutoffs.market_settled_ts:
            candles = client().event_candles(series, event, o, c)
        for m in brackets:
            if m["ticker"] not in candles:
                candles[m["ticker"]] = client().candles(series, m["ticker"], o, c, c)
        quotes = {t: [candle_quotes(x) for x in rows] for t, rows in candles.items()}
        (qdir / f"{event}.json").write_text(json.dumps(quotes))
        if (n := next(done)) % 100 == 0:
            log.info("quotes: %d events fetched", n)

    with ThreadPoolExecutor(workers) as pool:
        listing = out / "markets.json"
        if not listing.exists():
            rows = [m for ms in pool.map(list_series, [s.series for s in STATIONS]) for m in ms]
            listing.write_text(json.dumps(rows))
        events: dict[str, list[dict]] = {}
        for m in json.loads(listing.read_text()):
            events.setdefault(m["event_ticker"], []).append(m)
        todo = sorted(e for e in events if not (qdir / f"{e}.json").exists())
        random.Random(0).shuffle(todo)
        log.info("%d of %d events to fetch", len(todo), len(events))
        list(pool.map(one_event, [events[e] for e in todo]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("what", choices=["forecasts", "observations", "markets"])
    ap.add_argument("--out", type=Path, default=Path("data/cache/fair_value"))
    ap.add_argument("--train-start", type=date.fromisoformat, default=date(2024, 1, 1))
    ap.add_argument("--market-start", type=date.fromisoformat, default=date(2025, 12, 20))
    ap.add_argument("--workers", type=int)
    ap.add_argument("--min-interval", type=float, default=0.5,
                    help="Kalshi: seconds between requests, per worker")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("kalshi_trader.data.kalshi_client").setLevel(logging.ERROR)
    args.out.mkdir(parents=True, exist_ok=True)
    today = datetime.now(tz=timezone.utc).date()
    if args.what == "forecasts":
        fetch_forecasts(args.out, args.train_start, today - timedelta(days=1), args.workers or 24)
    elif args.what == "observations":
        fetch_observations(args.out, args.train_start)
    else:
        fetch_markets(args.out, args.market_start, args.workers or 8, args.min_interval)


if __name__ == "__main__":
    main()
