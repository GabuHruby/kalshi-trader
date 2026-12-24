"""A simulated exchange that fills our pretend orders from the real tape.

The question is what would have happened to a small order at the *back of the
queue*. Kalshi matches by price, then time, so a resting order fills when:

``queue``    trades at our price use up the size that was ahead of us, or
``through``  a trade prints at a price worse than ours. The taker would have
             reached our better price first, or
``crossed``  a new order rests at a price that would have matched ours. The real
             book could show it only because our order was never there.

The last two mean the market moved through us. They are the adverse fills that a
simple "did it trade at my price?" simulator leaves out.

When a level shrinks without a trade, someone cancelled, but the book does not
say whether they were ahead of us. Two queue models bracket the truth:

``back``      cancels come from behind us, unless the level is now smaller than
              our place in line. We fill later than we really would.
``prorata``   cancels are spread evenly along the queue.

Timing: books arrive about once a second, while trades arrive late but with
exact times. Fills are therefore decided only up to the time the tape is known
to be complete, by replaying that market's books and trades in time order. Our
own orders are too small to change what anyone else does; that is assumed.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field

from kalshi_trader.paper.recorder import BOOK_DEPTH

INF = float("inf")
EPS = 1e-9

Level = list[float]  # [price in cents, contracts]
Book = list[list[Level]]  # [yes bids, no bids], best first

SIDES = ("yes", "no")


def best_bid(book: Book, side: str) -> Level | None:
    levels = book[SIDES.index(side)]
    return levels[0] if levels else None


def displayed(book: Book, side: str, price: float) -> float | None:
    """Size resting at a price; None if it is below the recorded depth."""
    levels = book[SIDES.index(side)]
    for p, size in levels:
        if p == price:
            return size
    if len(levels) == BOOK_DEPTH and price < levels[-1][0]:
        return None
    return 0.0


def crossing_size(book: Book, side: str, price: float) -> float:
    """Opposite-side size that would have matched a bid for ``side`` at ``price``."""
    return sum(size for p, size in book[1 - SIDES.index(side)] if p + price >= 100)


def sweep_order(trade: dict) -> float:
    """Sort key for the fills of one taker order: best price for the taker first.

    They share a timestamp and the tape lists them in no useful order, but the
    queue at our price must be used up before anything trades beyond it.
    """
    return trade["yes"] if trade["taker"] == "yes" else -trade["yes"]


@dataclass
class Order:
    oid: int
    ticker: str
    side: str  # which contract we bid for
    price: float  # cents
    size: float
    placed_at: float
    live_from: float
    cancel_at: float = INF
    cancel_reason: str = ""
    remaining: float = field(init=False)
    active: bool = False
    rejected: bool = False
    ahead: float = 0.0  # contracts in front of us
    ahead_at_entry: float = 0.0
    level_size: float = 0.0  # expected displayed size at our price

    def __post_init__(self) -> None:
        self.remaining = self.size

    @property
    def done(self) -> bool:
        return self.rejected or self.remaining < EPS


@dataclass(frozen=True)
class Fill:
    oid: int
    ticker: str
    side: str
    price: float
    size: float
    ts: float  # exchange time
    known_at: float  # when the simulator learned of it
    how: str


class SimExchange:
    def __init__(self, queue_model: str = "back", latency_s: float = 0.25) -> None:
        if queue_model not in ("back", "prorata"):
            raise ValueError(f"unknown queue model {queue_model!r}")
        self.queue_model, self.latency_s = queue_model, latency_s
        self.orders: list[Order] = []
        self._working: dict[str, list[Order]] = defaultdict(list)
        self._events: dict[str, deque] = defaultdict(deque)
        self._book: dict[str, Book] = {}

    # ------------------------------------------------------------- order entry
    def place(self, ts: float, ticker: str, side: str, price: float, size: float) -> Order:
        order = Order(len(self.orders), ticker, side, price, size, ts, ts + self.latency_s)
        self.orders.append(order)
        self._working[ticker].append(order)
        return order

    def cancel(self, ts: float, order: Order, reason: str) -> None:
        """Until the cancel lands, the order can still fill."""
        if order.cancel_at == INF:
            order.cancel_at = max(ts + self.latency_s, order.live_from)
            order.cancel_reason = reason

    # ------------------------------------------------------------- market data
    def on_book(self, ts: float, ticker: str, book: Book) -> None:
        self._events[ticker].append((ts, book))

    def on_tape(self, known_at: float, ticker: str, upto: float, trades: list[dict]) -> list[Fill]:
        """Tape is complete to ``upto``: settle everything that happened before it."""
        events = self._events[ticker]
        books = []
        while events and events[0][0] <= upto:
            books.append(events.popleft())
        timeline = [(ts, 1, 0.0, book) for ts, book in books]
        timeline += [(t["ts"], 0, sweep_order(t), t) for t in trades if not t.get("block")]
        timeline.sort(key=lambda e: e[:3])

        fills: list[Fill] = []
        for ts, is_book, _, item in timeline:
            self._activate(ticker, ts)
            for order in self._working[ticker]:
                if not order.active or order.done or ts >= order.cancel_at:
                    continue
                size, how = self._apply_book(order, item) if is_book else self._apply_trade(order, item)
                if size > EPS:
                    order.remaining -= size
                    fills.append(
                        Fill(order.oid, ticker, order.side, order.price, size, ts, known_at, how)
                    )
            if is_book:
                self._book[ticker] = item
        self._activate(ticker, upto)
        self._working[ticker] = [
            o for o in self._working[ticker] if not o.done and o.cancel_at > upto
        ]
        return fills

    # ---------------------------------------------------------------- matching
    def _activate(self, ticker: str, ts: float) -> None:
        """Queue up orders that have reached the exchange, behind what is shown."""
        book = self._book.get(ticker)
        for o in self._working[ticker]:
            if o.active or o.rejected or o.live_from > ts or book is None:
                continue
            if crossing_size(book, o.side, o.price) > 0:
                o.rejected = True  # orders are post-only: never pay the taker fee
                continue
            o.active = True
            o.level_size = o.ahead = o.ahead_at_entry = displayed(book, o.side, o.price) or 0.0

    def _apply_trade(self, o: Order, trade: dict) -> tuple[float, str]:
        if trade["taker"] == o.side:
            return 0.0, ""  # a taker buying our side trades with the other side's bids
        price = trade["yes"] if o.side == "yes" else 100 - trade["yes"]
        size = trade["n"]
        if price > o.price + EPS:
            return 0.0, ""
        if price < o.price - EPS:
            o.ahead = o.level_size = 0.0
            return min(o.remaining, size), "through"
        reaches_us = max(0.0, size - o.ahead)
        o.ahead = max(0.0, o.ahead - size)
        o.level_size = max(0.0, o.level_size - size)
        return min(o.remaining, reaches_us), "queue"

    def _apply_book(self, o: Order, book: Book) -> tuple[float, str]:
        crossed = crossing_size(book, o.side, o.price)
        if crossed > 0:
            o.ahead = o.level_size = 0.0
            return min(o.remaining, crossed), "crossed"
        now = displayed(book, o.side, o.price)
        if now is None:
            return 0.0, ""
        if self.queue_model == "prorata" and now < o.level_size:
            o.ahead *= now / o.level_size
        o.ahead = min(o.ahead, now)
        o.level_size = now
        return 0.0, ""
