"""Replay recorded market data through a strategy, its kill switch and the exchange.

``Simulator.handle`` consumes recorder records one at a time and never looks
ahead, so a replay makes the same decisions a live process would have made.
"""

from __future__ import annotations

import heapq
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from kalshi_trader.analysis.maker_edge import SERIES_TZ
from kalshi_trader.paper import kill_switch as ks
from kalshi_trader.paper.exchange import INF, Book, Order, SimExchange
from kalshi_trader.paper.recorder import iso_to_ts
from kalshi_trader.paper.strategy import StrategyConfig, add_fill, desired_quotes, mid

MARKOUT_HORIZONS_S = (60, 300)
MARKOUT_TOLERANCE_S = 30  # a mark taken later than this is dropped
MIN_REST_S = 5  # keep a quote this long before moving it up


def bracket_strike(market: dict[str, Any]) -> float:
    """One representative temperature for a bracket."""
    if market["strike_type"] == "less":
        return market["cap_strike"] - 1
    if market["strike_type"] == "greater":
        return market["floor_strike"] + 1
    return (market["floor_strike"] + market["cap_strike"]) / 2


class Marker:
    """Mark-outs: how far the mid moved in our favor a set time after a fill."""

    def __init__(self) -> None:
        self._due: list[tuple[float, int, int, dict]] = []
        self._n = 0

    def add(self, row: dict[str, Any]) -> None:
        for horizon in MARKOUT_HORIZONS_S:
            row[f"markout_{horizon}s"] = None
            self._n += 1
            heapq.heappush(self._due, (row["ts"] + horizon, self._n, horizon, row))

    def advance(self, now: float, books: dict[str, Book]) -> list[tuple[int, dict]]:
        """Fill in the marks that are due; return them as (horizon, row)."""
        done = []
        while self._due and self._due[0][0] <= now:
            due, _, horizon, row = heapq.heappop(self._due)
            m = mid(books.get(row["ticker"]))
            if m is not None and now - due <= MARKOUT_TOLERANCE_S:
                value = m if row["side"] == "yes" else 100 - m
                row[f"markout_{horizon}s"] = value - row["price"]
                done.append((horizon, row))
        return done


@dataclass
class EventState:
    """One city-day: a set of brackets of which exactly one settles YES."""

    name: str
    tz: ZoneInfo
    close: float
    day: str  # local date that settles
    tickers: list[str]
    strikes: list[float]
    pnl: list[float]  # dollars, per bracket outcome
    temps: deque = field(default_factory=lambda: deque(maxlen=1000))
    fills: list[tuple[float, int]] = field(default_factory=list)
    markouts: list[float] = field(default_factory=list)


class Simulator:
    def __init__(
        self,
        strategy: StrategyConfig,
        queue_model: str = "back",
        kill: ks.KillConfig = ks.KillConfig(),
        latency_s: float = 0.25,
    ) -> None:
        self.strategy, self.queue_model, self.kill = strategy, queue_model, kill
        self.exchange = SimExchange(queue_model, latency_s)
        self.events: dict[str, EventState] = {}
        self.event_of: dict[str, str] = {}
        self.books: dict[str, Book] = {}
        self.quotes: dict[tuple[str, str], Order] = {}
        self.blocks: dict[str, tuple[float, str]] = {}  # market, event or "*" -> (until, rule)
        self.trades: dict[str, deque] = defaultdict(deque)
        self.position: Counter = Counter()  # net YES contracts per market
        self.cash = 0.0
        self.day_start: tuple[int, float] | None = None
        self.last_book_t: float | None = None
        self.marker = Marker()
        self.fill_rows: list[dict] = []
        self.kill_rows: list[dict] = []

    # ---------------------------------------------------------------- dispatch
    def handle(self, rec: dict[str, Any]) -> None:
        if rec["k"] == "book":
            self._on_book(rec["t"], rec["m"])
        elif rec["k"] == "tape":
            self._on_tape(rec)
        elif rec["k"] == "markets":
            self._on_markets(rec["markets"])

    def _on_markets(self, markets: list[dict]) -> None:
        by_event: dict[str, list[dict]] = defaultdict(list)
        for m in markets:
            if m["event_ticker"] not in self.events:
                by_event[m["event_ticker"]].append(m)
        for name, group in by_event.items():
            group.sort(key=bracket_strike)
            tz = ZoneInfo(SERIES_TZ[name.split("-")[0]])
            close = iso_to_ts(group[0]["close_time"])
            # Close is around local midnight, so step back to land on the right day.
            day = datetime.fromtimestamp(close - 7200, tz).strftime("%Y-%m-%d")
            tickers = [m["ticker"] for m in group]
            self.events[name] = EventState(
                name, tz, close, day, tickers, [bracket_strike(m) for m in group], [0.0] * len(group)
            )
            self.event_of.update(dict.fromkeys(tickers, name))

    def _on_tape(self, rec: dict[str, Any]) -> None:
        ticker = rec["ticker"]
        event = self.events.get(self.event_of.get(ticker, ""))
        if event is None:
            return
        history = self.trades[ticker]
        for t in rec["trades"]:
            if not t.get("block"):
                history.append((t["ts"], t["taker"], t["n"] * ks.risk_weight(t["yes"])))
        for fill in self.exchange.on_tape(rec["t"], ticker, rec["upto"], rec["trades"]):
            add_fill(event.pnl, event.tickers.index(ticker), fill.side, fill.price, fill.size)
            self._book_cash(fill.ticker, fill.side, fill.price, fill.size)
            event.fills.append((fill.ts, fill.oid))
            row = {**fill.__dict__, "event": event.name}
            self.fill_rows.append(row)
            self.marker.add(row)

    def _book_cash(self, ticker: str, side: str, price: float, size: float) -> None:
        """Hold NO as short YES: paying p for NO is receiving 100-p for YES, less $1."""
        if side == "yes":
            self.position[ticker] += size
            self.cash -= size * price / 100
        else:
            self.position[ticker] -= size
            self.cash += size * (100 - price) / 100

    def equity(self) -> float:
        """Dollars, with open positions marked at the latest mid."""
        value = self.cash
        for ticker, n in self.position.items():
            m = mid(self.books.get(ticker))
            value += n * (m or 0.0) / 100
        return value

    # --------------------------------------------------------------- decisions
    def _on_book(self, now: float, changed: dict[str, Book]) -> None:
        if self.last_book_t is not None and now - self.last_book_t > self.kill.blind_after_s:
            went_blind = self.last_book_t + self.kill.blind_after_s
            for order in self.quotes.values():
                self.exchange.cancel(went_blind, order, "blind")
            self.quotes.clear()
            self._log_kill(went_blind, "*", ks.Trigger("blind", now, f"{now - self.last_book_t:.0f}s"))
        self.last_book_t = now

        touched = set()
        for ticker, book in changed.items():
            self.books[ticker] = book
            self.exchange.on_book(now, ticker, book)
            touched.add(self.event_of.get(ticker))
        for horizon, row in self.marker.advance(now, self.books):
            if horizon == MARKOUT_HORIZONS_S[-1]:
                self.events[row["event"]].markouts.append(row[f"markout_{horizon}s"])

        self._check_daily_loss(now)
        for event in self.events.values():
            if event.close < now - 60:
                continue
            if event.name in touched:
                mids = [mid(self.books.get(t)) for t in event.tickers]
                if all(m is not None for m in mids) and sum(mids):
                    event.temps.append((now, ks.implied_temperature(mids, event.strikes)))
            if self.strategy.kill_switch:
                self._check_event(now, event)
            self._requote(now, event)

    def _check_daily_loss(self, now: float) -> None:
        day = int(now // 86_400)
        if self.day_start is None or self.day_start[0] != day:
            self.day_start = (day, self.equity())
        if self.strategy.kill_switch and "*" not in self._active_blocks(now, ["*"]):
            trigger = ks.daily_loss(now, self.equity() - self.day_start[1], self.kill)
            self._apply(now, "*", trigger)

    def _check_event(self, now: float, event: EventState) -> None:
        blocked = self._active_blocks(now, [event.name, *event.tickers])
        if event.name not in blocked:
            for trigger in (
                ks.observation_window(now, event.tz, event.day, self.kill),
                ks.model_window(now, self.kill),
                ks.book_move(now, event.temps, self.kill),
                ks.toxic_flow(now, event.fills[-50:], event.markouts, self.kill),
            ):
                if trigger:
                    self._apply(now, event.name, trigger)
                    if trigger.rule == "toxic":
                        event.markouts.clear()  # judge the next stretch afresh
                    break
        for ticker in event.tickers:
            history = self.trades[ticker]
            while history and history[0][0] < now - 3600:
                history.popleft()
            if ticker not in blocked and history and history[-1][0] > now - 60:
                self._apply(now, ticker, ks.trade_burst(now, history, self.kill))

    def _active_blocks(self, now: float, keys: list[str]) -> set[str]:
        return {k for k in keys if self.blocks.get(k, (0.0, ""))[0] > now}

    def _apply(self, now: float, scope: str, trigger: ks.Trigger | None) -> None:
        if trigger:
            self.blocks[scope] = (trigger.until, trigger.rule)
            self._log_kill(now, scope, trigger)

    def _log_kill(self, ts: float, scope: str, trigger: ks.Trigger) -> None:
        self.kill_rows.append(
            {"ts": ts, "scope": scope, "rule": trigger.rule, "until": trigger.until, "detail": trigger.detail}
        )

    def _requote(self, now: float, event: EventState) -> None:
        blocked = self._active_blocks(now, ["*", event.name, *event.tickers])
        wanted: dict[tuple[str, str], float] = {}
        if now < event.close and not blocked & {"*", event.name}:
            for q in desired_quotes(event.tickers, self.books, event.pnl, self.strategy):
                if q.ticker not in blocked:
                    wanted[q.ticker, q.side] = q.price

        for ticker in event.tickers:
            for side in ("yes", "no"):
                key = (ticker, side)
                order, price = self.quotes.get(key), wanted.get(key)
                if order and order.done:
                    del self.quotes[key]
                    order = None
                if order:
                    if order.price == price:
                        continue  # keep our place in the queue
                    if price is not None and price > order.price and now - order.placed_at < MIN_REST_S:
                        continue
                    self.exchange.cancel(now, order, self._why(ticker, event, blocked, price))
                    del self.quotes[key]
                if price is not None:
                    self.quotes[key] = self.exchange.place(now, ticker, side, price, self.strategy.size)

    def _why(self, ticker: str, event: EventState, blocked: set[str], price: float | None) -> str:
        for key in ("*", event.name, ticker):
            if key in blocked:
                return self.blocks[key][1]
        return "reprice" if price is not None else "no_quote"

    # ------------------------------------------------------------------ output
    def order_rows(self) -> list[dict]:
        end = self.last_book_t or 0.0
        filled_at = {r["oid"]: r["ts"] for r in self.fill_rows}
        rows = []
        for o in self.exchange.orders:
            stop = filled_at.get(o.oid, end) if o.done and not o.rejected else min(o.cancel_at, end)
            rows.append(
                {
                    "oid": o.oid, "ticker": o.ticker, "event": self.event_of[o.ticker],
                    "side": o.side, "price": o.price, "size": o.size, "filled": o.size - o.remaining,
                    "placed_at": o.placed_at, "ahead_at_entry": o.ahead_at_entry if o.active else None,
                    "rested_s": max(0.0, stop - o.live_from) if o.active else 0.0,
                    "rejected": o.rejected,
                    "end": "filled" if o.done and not o.rejected
                    else "post_only_reject" if o.rejected
                    else o.cancel_reason if o.cancel_at < INF else "open",
                }
            )
        return rows


class TapeBenchmark:
    """Every maker on the recorded tape, scored like our own fills.

    Comparing with the average maker over the same minutes separates "we are at
    the back of the queue" from "it was a bad day to be a maker".
    """

    def __init__(self) -> None:
        self.books: dict[str, Book] = {}
        self.event_of: dict[str, str] = {}
        self.marker = Marker()
        self.rows: list[dict] = []

    def handle(self, rec: dict[str, Any]) -> None:
        if rec["k"] == "book":
            self.books.update(rec["m"])
            self.marker.advance(rec["t"], self.books)
        elif rec["k"] == "markets":
            self.event_of.update({m["ticker"]: m["event_ticker"] for m in rec["markets"]})
        elif rec["k"] == "tape":
            for t in rec["trades"]:
                if t.get("block"):
                    continue
                side = "no" if t["taker"] == "yes" else "yes"
                row = {
                    "ticker": rec["ticker"], "event": self.event_of.get(rec["ticker"]), "side": side,
                    "price": t["yes"] if side == "yes" else 100 - t["yes"], "size": t["n"], "ts": t["ts"],
                }
                self.rows.append(row)
                self.marker.add(row)
