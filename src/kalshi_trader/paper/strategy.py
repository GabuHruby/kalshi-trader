"""Decide which quotes we want: join the best bid, skewed by inventory.

Everything is a *bid*: selling YES at 4c is the same trade as buying NO at 96c.

Skew. The brackets of one city-day are mutually exclusive, so a position is a
vector W with one P&L (in dollars) per possible bracket outcome. Let p_k be the
market's probability of bracket k. Buying YES on k adds a payoff X_k that is 1 if
k happens, and its effect on the risk of the whole position is

    Cov(X_k, W) = p_k * (W_k - E[W])

We bid for YES at ``mid - gamma * Cov`` and for NO at the mirror image. Being
short bracket k lowers W_k, which raises our YES bid on k and lowers it on the
others. Each fill therefore pulls the next fills toward a flat position, and we
stay the maker, so the hedge costs no fees.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from kalshi_trader.paper.exchange import Book, best_bid


@dataclass(frozen=True)
class StrategyConfig:
    name: str
    size: float = 10  # contracts per quote
    min_bid: float = 50  # 50 = only sell longshots; 2 = quote both sides
    max_bid: float = 99
    min_edge: float = 0.25  # cents between our bid and our reservation price
    max_steps_back: float = 3  # do not rest further than this behind the best bid
    max_spread: float = 10  # the mid means little in a wider market
    gamma: float = 0.1  # cents of skew per dollar of covariance
    event_loss_limit: float = 100  # dollars, worst bracket outcome
    kill_switch: bool = True


@dataclass(frozen=True)
class Quote:
    ticker: str
    side: str
    price: float


def mid(book: Book | None) -> float | None:
    """YES mid in cents. An empty side counts as the 0 or 100 boundary."""
    if book is None or not (book[0] or book[1]):
        return None
    bid, no_bid = best_bid(book, "yes"), best_bid(book, "no")
    return ((bid[0] if bid else 0.0) + 100 - (no_bid[0] if no_bid else 0.0)) / 2


def spread(book: Book) -> float:
    bid, no_bid = best_bid(book, "yes"), best_bid(book, "no")
    return 100 - (no_bid[0] if no_bid else 0.0) - (bid[0] if bid else 0.0)


def payoff(side: str, price: float, size: float, wins_yes: bool) -> float:
    """Dollar P&L of a filled bid once the bracket settles."""
    won = wins_yes == (side == "yes")
    return size * ((100 if won else 0) - price) / 100


def add_fill(pnl: list[float], k: int, side: str, price: float, size: float) -> None:
    """Add a fill in bracket ``k`` to an outcome P&L vector, in place."""
    for j in range(len(pnl)):
        pnl[j] += payoff(side, price, size, j == k)


def desired_quotes(
    tickers: list[str], books: dict[str, Book], pnl: list[float], cfg: StrategyConfig
) -> list[Quote]:
    """Quotes for one event. ``pnl[j]`` is our P&L if bracket ``j`` happens."""
    mids = [mid(books.get(t)) for t in tickers]
    if any(m is None for m in mids) or not sum(mids):
        return []  # the skew needs a probability for every bracket
    total = sum(mids)
    probs = [m / total for m in mids]
    mean = sum(p * w for p, w in zip(probs, pnl))

    worst = list(pnl)  # assumes every resting quote fills in the most harmful way
    quotes = []
    for k, ticker in enumerate(tickers):
        book = books[ticker]
        if spread(book) > cfg.max_spread:
            continue
        skew = cfg.gamma * probs[k] * (pnl[k] - mean)
        for side in ("yes", "no"):
            touch = best_bid(book, side)
            if touch is None:
                continue
            value = mids[k] - skew if side == "yes" else 100 - mids[k] + skew
            price = min(touch[0], math.floor(value - cfg.min_edge + 1e-9))
            if not cfg.min_bid <= price <= cfg.max_bid or touch[0] - price > cfg.max_steps_back:
                continue
            after = [
                w + min(0.0, payoff(side, price, cfg.size, j == k)) for j, w in enumerate(worst)
            ]
            if min(after) < -cfg.event_loss_limit and min(after) < min(worst):
                continue
            worst = after
            quotes.append(Quote(ticker, side, price))
    return quotes
