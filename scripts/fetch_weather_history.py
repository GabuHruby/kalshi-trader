"""Download settled Kalshi daily-high-temperature markets and their trades.

Resumable: each market's trades are cached as one JSON file, so re-running
only fetches what is missing.

    python scripts/fetch_weather_history.py --days 365
    python scripts/fetch_weather_history.py --series KXHIGHNY KXHIGHCHI --days 90
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

from kalshi_trader.data.kalshi_client import KalshiClient, _to_unix

# Daily high-temperature series. Kalshi renamed series with a KX prefix in
# 2025; the legacy names are kept so older history is picked up if served.
DEFAULT_SERIES = [
    "KXHIGHNY", "KXHIGHCHI", "KXHIGHMIA", "KXHIGHAUS", "KXHIGHLAX", "KXHIGHDEN",
    "KXHIGHPHIL", "HIGHNY", "HIGHCHI", "HIGHMIA", "HIGHAUS",
]

log = logging.getLogger("fetch")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--series", nargs="+", default=DEFAULT_SERIES)
    ap.add_argument("--days", type=int, default=365, help="look-back window by close time")
    ap.add_argument("--out", type=Path, default=Path("data/cache"))
    ap.add_argument("--min-interval", type=float, default=0.1,
                    help="seconds between requests (keep total under Kalshi's read limit)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    client = KalshiClient(min_interval_s=args.min_interval)
    since = datetime.now(tz=timezone.utc) - timedelta(days=args.days)
    for series in args.series:
        sdir = args.out / series
        (sdir / "trades").mkdir(parents=True, exist_ok=True)
        try:
            meta = client.series(series)
        except Exception as exc:  # unknown legacy series -> skip
            log.info("%s: no series metadata (%s), skipping", series, exc)
            continue
        (sdir / "series.json").write_text(json.dumps(meta, indent=1))

        markets = [
            m for m in client.settled_markets(series)
            if datetime.fromisoformat(m["close_time"].replace("Z", "+00:00")) >= since
        ]
        for m in markets:
            m["series"] = series
        (sdir / "markets.json").write_text(json.dumps(markets))
        log.info("%s: %d settled markets in window (fee_type=%s, mult=%s)",
                 series, len(markets), meta.get("fee_type"), meta.get("fee_multiplier"))

        for i, m in enumerate(markets, 1):
            path = sdir / "trades" / f"{m['ticker']}.json"
            if path.exists():
                continue
            open_ts = _to_unix(m["open_time"]) if m.get("open_time") else None
            trades = client.trades(m["ticker"], open_ts=open_ts, close_ts=_to_unix(m["close_time"]))
            path.write_text(json.dumps(trades))
            if i % 100 == 0:
                log.info("%s: %d/%d markets fetched", series, i, len(markets))


if __name__ == "__main__":
    main()
