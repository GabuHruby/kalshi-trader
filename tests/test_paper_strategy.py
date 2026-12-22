from zoneinfo import ZoneInfo

import pytest

from kalshi_trader.paper import kill_switch as ks
from kalshi_trader.paper.strategy import StrategyConfig, add_fill, desired_quotes, mid

TICKERS = ["A", "B", "C"]
# mids 10, 50, 40 with 2c spreads
BOOKS = {
    "A": [[[9, 50]], [[89, 50]]],
    "B": [[[49, 50]], [[49, 50]]],
    "C": [[[39, 50]], [[59, 50]]],
}
BOTH = StrategyConfig("t", min_bid=2)


def quotes(pnl=(0, 0, 0), cfg=BOTH):
    return {(q.ticker, q.side): q.price for q in desired_quotes(TICKERS, BOOKS, list(pnl), cfg)}


def test_mid_treats_an_empty_side_as_the_boundary():
    assert mid([[], [[99, 10]]]) == 0.5
    assert mid([[], []]) is None


def test_flat_book_joins_the_touch():
    assert quotes() == {
        ("A", "yes"): 9, ("A", "no"): 89, ("B", "yes"): 49, ("B", "no"): 49,
        ("C", "yes"): 39, ("C", "no"): 59,
    }


def test_longshot_strategy_only_bids_for_favorites():
    assert set(quotes(cfg=StrategyConfig("t"))) == {("A", "no"), ("C", "no")}


def test_exactly_one_bracket_pays():
    pnl = [0.0, 0.0, 0.0]
    add_fill(pnl, 1, "no", 60, 10)
    assert pnl == pytest.approx([4, -6, 4])


def test_skew_backs_off_the_bracket_we_are_short():
    pnl = [0.0, 0.0, 0.0]
    add_fill(pnl, 1, "no", 50, 100)  # short B
    q = quotes(pnl, StrategyConfig("t", min_bid=2, gamma=0.2))
    assert ("B", "no") not in q  # more than 3c from the touch, so it stops selling B
    assert q["B", "yes"] == 49  # still happy to buy it back
    assert q["A", "yes"] < 9  # YES on A adds to the same bet
    assert q["A", "no"] == 89  # selling A offsets it


def test_loss_limit_counts_every_resting_quote():
    cfg = StrategyConfig("t", min_bid=2, event_loss_limit=10)
    pnl = [0.0, 0.0, 0.0]
    for (ticker, side), price in quotes(cfg=cfg).items():
        trial = [0.0, 0.0, 0.0]
        add_fill(trial, TICKERS.index(ticker), side, price, cfg.size)
        pnl = [w + min(0, x) for w, x in zip(pnl, trial)]
    assert min(pnl) >= -10


NY = ZoneInfo("America/New_York")
CFG = ks.KillConfig()
AT_1450 = 1782154200.0  # 2026-06-22 14:50 in New York


def test_observation_window_covers_only_the_settling_day():
    trigger = ks.observation_window(AT_1450, NY, "2026-06-22", CFG)
    assert trigger.until == AT_1450 + 8 * 60
    assert ks.observation_window(AT_1450 - 60, NY, "2026-06-22", CFG) is None
    assert ks.observation_window(AT_1450, NY, "2026-06-23", CFG) is None


def test_burst_needs_real_volume():
    big = [(1000.0, "yes", 200.0)]
    assert ks.trade_burst(1010, big, CFG).rule == "burst"
    assert ks.trade_burst(1100, big, CFG) is None  # a minute later it is old news
    assert ks.trade_burst(1010, [(1000.0, "yes", 100.0)], CFG) is None


def test_busy_two_sided_market_is_not_a_burst():
    steady = [(float(t), "yes" if t % 2 else "no", 4.0) for t in range(3600)]
    assert ks.trade_burst(3600, steady, CFG) is None


def test_book_move_uses_implied_temperature():
    assert ks.implied_temperature([50, 50], [40, 42]) == 41
    assert ks.book_move(200, [(100, 41.0), (190, 42.5)], CFG).rule == "book_move"
    assert ks.book_move(400, [(100, 41.0), (390, 42.5)], CFG) is None


def test_toxic_flow_counts_orders_not_partial_fills():
    assert ks.toxic_flow(100, [(90, 1), (91, 1), (92, 1)], [], CFG) is None
    assert ks.toxic_flow(100, [(90, 1), (91, 2), (92, 3)], [], CFG).rule == "toxic"
    assert ks.toxic_flow(100, [], [-4.0] * 20, CFG).rule == "toxic"
    assert ks.toxic_flow(100, [], [-4.0] * 19, CFG) is None


def test_daily_loss_blocks_until_next_utc_day():
    assert ks.daily_loss(86_400 * 5 + 10, -201, CFG).until == 86_400 * 6
    assert ks.daily_loss(86_400 * 5 + 10, -199, CFG) is None
