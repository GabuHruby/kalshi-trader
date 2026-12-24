"""Record live order books and the trade tape from Kalshi's public REST API.

Kalshi's WebSocket needs an API key even for public channels, but two public
REST facts make polling good enough for a paper simulator:

* ``/markets/orderbooks`` returns up to 100 full books in one cheap call, so
  every weather market can be snapshotted about once a second.
* ``/markets/trades`` is a complete tape with microsecond timestamps. A trade
  fetched a few seconds late is still placed exactly, so polling loses no fills.

The recorder does no simulation. It appends facts to gzipped JSON lines, and the
simulator replays them, so one recording can test any number of strategies.

Record kinds (``k``), all stamped with local receive time ``t`` (Unix seconds):

``markets``  metadata of the open markets (strikes, open and close times)
``book``     ``m``: {ticker: [yes_levels, no_levels]} for books that changed
             since the last record; an empty ``m`` is a heartbeat
``tape``     ``trades`` of one ``ticker``; the tape is complete up to ``upto``

Settlement results are looked up later by the report script, so a recorder
restart cannot lose them.
"""

from __future__ import annotations

import gzip
import json
import logging
import time
import zlib
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

log = logging.getLogger(__name__)

WEATHER_SERIES = (
    "KXHIGHNY", "KXHIGHCHI", "KXHIGHMIA", "KXHIGHLAX", "KXHIGHAUS", "KXHIGHDEN", "KXHIGHPHIL",
)
BOOK_DEPTH = 10  # price levels kept per side
TAPE_LAG_S = 1.0  # trades younger than this may not be published yet
MARKET_FIELDS = (
    "ticker", "event_ticker", "strike_type", "floor_strike", "cap_strike", "open_time", "close_time",
)


class RateLimited(Exception):
    """The API answered 429."""


def iso_to_ts(value: str) -> float:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def parse_levels(raw: list[list[str]] | None) -> list[list[float]]:
    """``[["0.0100", "5.00"], ...]`` to ``[[cents, size], ...]``, best bid first."""
    levels = [[round(float(p) * 100, 2), float(s)] for p, s in raw or []]
    return sorted(levels, reverse=True)[:BOOK_DEPTH]


def parse_trade(raw: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": raw["trade_id"],
        "ts": iso_to_ts(raw["created_time"]),
        "taker": raw["taker_outcome_side"],
        "yes": round(float(raw["yes_price_dollars"]) * 100, 2),
        "n": float(raw["count_fp"]),
        "block": bool(raw.get("is_block_trade")),  # negotiated off the book
    }


def may_have_traded(old: list | None, new: list) -> bool:
    """Did either best level change price or lose size?

    A trade always shrinks a best level. A better price can mean that someone
    crossed our pretend order, which is settled when the tape is next fetched.
    """
    if old is None:
        return True
    for before, after in zip(old, new):
        if before and (not after or after[0][0] != before[0][0] or after[0][1] < before[0][1]):
            return True
        if after and not before:
            return True
    return False


class PublicApi:
    """Single-attempt GETs. The recorder must never block on a retry loop."""

    def __init__(self, base_url: str = "https://api.elections.kalshi.com/trade-api/v2") -> None:
        self.base_url = base_url
        self.session = requests.Session()

    def get(self, path: str, params: Any = None) -> dict[str, Any]:
        resp = self.session.get(self.base_url + path, params=params, timeout=4)
        if resp.status_code == 429:
            raise RateLimited(path)
        resp.raise_for_status()
        return resp.json()


class RecordWriter:
    """Append records to gzip files, flushed often so a crash loses little.

    Each process start and each UTC day opens a new file. Appending to an old one
    would hide everything after the point where a killed process cut it off.
    """

    def __init__(self, out_dir: Path, flush_s: float = 10.0) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.flush_s = flush_s
        self._day = ""
        self._fh: gzip.GzipFile | None = None
        self._last_flush = 0.0

    def write(self, rec: dict[str, Any]) -> None:
        when = datetime.fromtimestamp(rec["t"], tz=timezone.utc)
        day = when.strftime("%Y-%m-%d")
        if day != self._day:
            self.close()
            self._fh = gzip.open(self.out_dir / f"weather-{when:%Y-%m-%dT%H%M%S}.jsonl.gz", "ab")
            self._day = day
        self._fh.write((json.dumps(rec, separators=(",", ":")) + "\n").encode())
        if rec["t"] - self._last_flush > self.flush_s:
            self._fh.flush()
            self._last_flush = rec["t"]

    def close(self) -> None:
        if self._fh:
            self._fh.close()
            self._fh = None


def read_records(paths: list[Path]) -> Iterator[dict[str, Any]]:
    """Yield records in file order. A tail truncated by a crash is skipped."""
    for path in sorted(paths):
        try:
            with gzip.open(path, "rt") as fh:
                for line in fh:
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        log.warning("bad line in %s skipped", path)
        except (EOFError, zlib.error, gzip.BadGzipFile):
            log.info("%s ends mid-stream; read what was there", path)


class Recorder:
    """Polls Kalshi and hands each record to ``sink``."""

    def __init__(
        self,
        api: PublicApi,
        sink: Callable[[dict[str, Any]], None],
        series: tuple[str, ...] = WEATHER_SERIES,
        poll_s: float = 1.0,
        sweep_s: float = 60.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.api, self.sink, self.series = api, sink, series
        self.poll_s, self.sweep_s, self.clock = poll_s, sweep_s, clock
        self.markets: dict[str, dict] = {}
        self.books: dict[str, list] = {}
        self.tape_upto: dict[str, float] = {}
        self.seen: dict[str, set[str]] = {}
        self.dirty: set[str] = set()
        self.stats = {"polls": 0, "poll_errors": 0, "tape_calls": 0, "rate_limited": 0, "trades": 0}

    # ------------------------------------------------------------- one-shot steps
    def refresh_series(self, series: str) -> None:
        """Update one city's open markets. (All at once would use up the rate limit.)"""
        page = self.api.get("/markets", {"series_ticker": series, "status": "open", "limit": 200})
        found = {m["ticker"]: {f: m.get(f) for f in MARKET_FIELDS} for m in page["markets"]}
        now = self.clock()
        for ticker, m in found.items():
            if ticker not in self.markets:
                self.tape_upto[ticker] = now - TAPE_LAG_S
                self.seen[ticker] = set()
        for ticker in [t for t in self.markets if t.startswith(series + "-") and t not in found]:
            del self.markets[ticker]
            self.books.pop(ticker, None)
            self.dirty.discard(ticker)
        self.markets.update(found)
        self.sink({"k": "markets", "t": now, "markets": list(found.values())})

    def poll_books(self) -> None:
        changed: dict[str, list] = {}
        tickers = list(self.markets)
        for i in range(0, len(tickers), 100):
            page = self.api.get("/markets/orderbooks", [("tickers", t) for t in tickers[i : i + 100]])
            for entry in page["orderbooks"]:
                raw = entry["orderbook_fp"]
                book = [parse_levels(raw.get("yes_dollars")), parse_levels(raw.get("no_dollars"))]
                ticker = entry["ticker"]
                old = self.books.get(ticker)
                if book != old:
                    if may_have_traded(old, book):
                        self.dirty.add(ticker)
                    self.books[ticker] = changed[ticker] = book
        self.sink({"k": "book", "t": self.clock(), "m": changed})

    def fetch_tape(self, ticker: str) -> None:
        """Fetch trades since the last call and mark the tape complete up to now."""
        started = self.clock()
        since = self.tape_upto[ticker]
        params: dict[str, Any] = {"ticker": ticker, "limit": 1000, "min_ts": int(since) - 2}
        fresh: list[dict] = []
        while True:
            page = self.api.get("/markets/trades", params)
            fresh += [parse_trade(t) for t in page["trades"]]
            if not page.get("cursor"):
                break
            params["cursor"] = page["cursor"]
        seen = self.seen[ticker]
        # ``since`` is where recording starts or where the last fetch stopped.
        new = sorted(
            (t for t in fresh if t["id"] not in seen and t["ts"] > since - TAPE_LAG_S),
            key=lambda t: t["ts"],
        )
        seen.update(t["id"] for t in new)
        upto = started - TAPE_LAG_S
        self.tape_upto[ticker] = max(since, upto)
        self.stats["trades"] += len(new)
        self.sink({"k": "tape", "t": self.clock(), "ticker": ticker, "upto": upto, "trades": new})

    # ------------------------------------------------------------------ main loop
    def _try(self, step: Callable, *args: Any) -> bool:
        try:
            step(*args)
            return True
        except RateLimited:
            self.stats["rate_limited"] += 1
        except (requests.RequestException, KeyError, ValueError) as exc:
            log.warning("%s failed: %s", step.__name__, exc)
        return False

    def next_tape_ticker(self) -> str | None:
        """Markets that may have traded come first, then any not checked for a while."""
        now = self.clock()
        ready = [t for t in self.dirty if t in self.tape_upto]
        if ready:
            return min(ready, key=self.tape_upto.__getitem__)
        stale = [t for t in self.markets if now - self.tape_upto[t] > self.sweep_s]
        return min(stale, key=self.tape_upto.__getitem__) if stale else None

    def run(self, duration_s: float = float("inf")) -> None:
        end = self.clock() + duration_s
        refresh_at = dict.fromkeys(self.series, 0.0)
        while self.clock() < end:
            tick = self.clock()
            series = min(refresh_at, key=refresh_at.__getitem__)
            if tick >= refresh_at[series]:
                ok = self._try(self.refresh_series, series)
                refresh_at[series] = tick + (120 if ok else 3)
            if self.markets:
                self.stats["polls"] += 1
                if not self._try(self.poll_books):
                    self.stats["poll_errors"] += 1
            # Spend what is left of the second on the trade tape.
            while self.clock() < tick + self.poll_s - 0.25:
                ticker = self.next_tape_ticker()
                if ticker is None:
                    break
                self.stats["tape_calls"] += 1
                if not self._try(self.fetch_tape, ticker):
                    break
                self.dirty.discard(ticker)
                time.sleep(0.15)
            time.sleep(max(0.0, tick + self.poll_s - self.clock()))
