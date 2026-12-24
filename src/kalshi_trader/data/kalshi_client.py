"""Minimal read-only client for Kalshi's public market-data REST API.

Only unauthenticated endpoints are used (markets, trades, series, historical
archive), so no API key is needed for research.

Kalshi splits data between *live* endpoints and an *historical* archive. Each
data type has its own cutoff timestamp (``GET /historical/cutoff``): markets
that settled before ``market_settled_ts`` live only in ``/historical/markets``,
and trades created before ``trades_created_ts`` live only in
``/historical/trades``. This client hides that split: ask for a series' settled
markets or a market's trades and it queries whichever side(s) can hold them,
then de-duplicates.

Docs: https://docs.kalshi.com/getting_started/historical_data
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import requests

log = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.elections.kalshi.com/trade-api/v2"


@dataclass(frozen=True)
class Cutoffs:
    """Archive cutoffs as Unix seconds."""

    market_settled_ts: int
    trades_created_ts: int


def _to_unix(value: Any) -> int:
    """Accept Unix seconds or an ISO-8601 string and return Unix seconds."""
    if isinstance(value, (int, float)):
        return int(value)
    return int(datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp())


def _retry_delay(headers: Any, attempt: int) -> float:
    """Seconds to wait after a 429 or 5xx: what the server asks, else back off."""
    for name in ("Retry-After", "x-ratelimit-reset"):
        try:
            return min(max(float(headers[name]), 0.0) + 0.1, 60.0)
        except (KeyError, TypeError, ValueError):
            continue
    return min(2**attempt, 30)


class KalshiClient:
    """Read-only, rate-limited, retrying client for public Kalshi endpoints."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        min_interval_s: float = 0.1,
        max_retries: int = 8,
        session: requests.Session | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.min_interval_s = min_interval_s
        self.max_retries = max_retries
        self.session = session or requests.Session()
        self._last_call = 0.0
        self._cutoffs: Cutoffs | None = None

    # ------------------------------------------------------------------ core
    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        for attempt in range(self.max_retries):
            wait = self.min_interval_s - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()
            try:
                resp = self.session.get(url, params=params, timeout=30)
            except requests.RequestException as exc:  # network blip
                log.warning("GET %s failed (%s), retry %d", path, exc, attempt + 1)
                time.sleep(2**attempt)
                continue
            if resp.status_code == 429 or resp.status_code >= 500:
                log.warning("GET %s -> %d, retry %d", path, resp.status_code, attempt + 1)
                time.sleep(_retry_delay(resp.headers, attempt))
                continue
            resp.raise_for_status()
            return resp.json()
        raise RuntimeError(f"GET {path} failed after {self.max_retries} retries")

    def _paginate(self, path: str, key: str, params: dict[str, Any]) -> Iterator[dict]:
        params = {**params, "limit": params.get("limit", 1000)}
        cursor = None
        while True:
            if cursor:
                params["cursor"] = cursor
            page = self._get(path, params)
            yield from page.get(key) or []
            cursor = page.get("cursor")
            if not cursor:
                return

    # ------------------------------------------------------------- endpoints
    def cutoffs(self) -> Cutoffs:
        if self._cutoffs is None:
            raw = self._get("/historical/cutoff")
            self._cutoffs = Cutoffs(
                market_settled_ts=_to_unix(raw["market_settled_ts"]),
                trades_created_ts=_to_unix(raw["trades_created_ts"]),
            )
        return self._cutoffs

    def series(self, series_ticker: str) -> dict[str, Any]:
        """Series metadata, including ``fee_type`` and ``fee_multiplier``."""
        return self._get(f"/series/{series_ticker}").get("series", {})

    def settled_markets(self, series_ticker: str) -> list[dict[str, Any]]:
        """All settled markets of a series, from the live and archive sides."""
        live = self._paginate(
            "/markets", "markets", {"series_ticker": series_ticker, "status": "settled"}
        )
        archived = self._paginate(
            "/historical/markets", "markets", {"series_ticker": series_ticker}
        )
        by_ticker: dict[str, dict] = {}
        for m in [*archived, *live]:
            by_ticker[m["ticker"]] = m
        return list(by_ticker.values())

    def trades(
        self, ticker: str, open_ts: int | None = None, close_ts: int | None = None
    ) -> list[dict[str, Any]]:
        """All trades in one market.

        ``open_ts``/``close_ts`` (Unix seconds) let us skip the side of the
        archive that cannot contain the market's trades, halving requests.
        """
        cut = self.cutoffs().trades_created_ts
        sources = []
        if open_ts is None or open_ts < cut:
            sources.append("/historical/trades")
        if close_ts is None or close_ts >= cut:
            sources.append("/markets/trades")
        by_id: dict[str, dict] = {}
        for path in sources:
            for t in self._paginate(path, "trades", {"ticker": ticker}):
                by_id[t["trade_id"]] = t
        return list(by_id.values())

    def candles(
        self, series_ticker: str, ticker: str, start_ts: int, end_ts: int,
        close_ts: int, period_min: int = 60,
    ) -> list[dict[str, Any]]:
        """Bid/ask/trade candles of one settled market, live or archived.

        Archived candles name their fields ``close`` where live ones say
        ``close_dollars``; :func:`candle_quotes` reads both.
        """
        params = {"start_ts": start_ts, "end_ts": end_ts, "period_interval": period_min}
        archived = f"/historical/markets/{ticker}/candlesticks"
        live = f"/series/{series_ticker}/markets/{ticker}/candlesticks"
        path = archived if close_ts < self.cutoffs().market_settled_ts else live
        return self._get(path, params).get("candlesticks") or []

    def event_candles(
        self, series_ticker: str, event_ticker: str, start_ts: int, end_ts: int,
        period_min: int = 60,
    ) -> dict[str, list[dict[str, Any]]]:
        """Candles of every market of one event in a single request.

        Kalshi serves this only for events not yet archived; archived ones come
        back empty.
        """
        page = self._get(
            f"/series/{series_ticker}/events/{event_ticker}/candlesticks",
            {"start_ts": start_ts, "end_ts": end_ts, "period_interval": period_min},
        )
        return dict(zip(page.get("market_tickers") or [], page.get("market_candlesticks") or []))


def candle_quotes(candle: dict[str, Any]) -> tuple[int, float, float, float]:
    """(end time, closing YES bid, closing YES ask, volume) of one candle."""

    def close(side: str) -> float:
        c = candle[side]
        return float(c["close_dollars"] if "close_dollars" in c else c["close"])

    vol = candle["volume_fp"] if "volume_fp" in candle else candle["volume"]
    return int(candle["end_period_ts"]), close("yes_bid"), close("yes_ask"), float(vol)


def utc_now_ts() -> int:
    return int(datetime.now(tz=timezone.utc).timestamp())
