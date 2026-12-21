import numpy as np
import pandas as pd
import pytest

from kalshi_trader.analysis import maker_edge as me


def _trade(tid, ticker, t, yes_price, count, taker_side):
    return {
        "trade_id": tid,
        "ticker": ticker,
        "created_time": t,
        "yes_price_dollars": f"{yes_price:.4f}",
        "no_price_dollars": f"{1 - yes_price:.4f}",
        "count_fp": f"{count:.2f}",
        "taker_outcome_side": taker_side,
        "is_block_trade": False,
    }


@pytest.fixture
def markets():
    return me.normalize_markets([
        {"ticker": "KXHIGHNY-26JAN01-B40", "event_ticker": "KXHIGHNY-26JAN01",
         "result": "no", "close_time": "2026-01-02T05:00:00Z"},
        {"ticker": "KXHIGHNY-26JAN01-B42", "event_ticker": "KXHIGHNY-26JAN01",
         "result": "yes", "close_time": "2026-01-02T05:00:00Z"},
        {"ticker": "KXHIGHNY-26JAN01-B44", "event_ticker": "KXHIGHNY-26JAN01",
         "result": "", "close_time": "2026-01-02T05:00:00Z"},  # unsettled: dropped
    ])


def test_fee_matches_kalshi_examples():
    # 1 contract at 50c: 0.07 * 0.25 = 0.0175 -> rounds up to 2 cents
    assert me.kalshi_fee(0.07, 0.5, 1) == pytest.approx(0.02)
    # 100 contracts at 50c: exactly $1.75, must not round up to $1.76
    assert me.kalshi_fee(0.07, 0.5, 100) == pytest.approx(1.75)
    assert me.kalshi_fee(0.0, 0.3, 10) == 0.0


def test_normalize_handles_legacy_cents_fields():
    legacy = me.normalize_trades([{
        "trade_id": "a", "ticker": "X", "created_time": "2024-05-01T12:00:00Z",
        "yes_price": 7, "count": 3, "taker_side": "yes",
    }])
    assert legacy.loc[0, "yes_price"] == pytest.approx(0.07)
    assert legacy.loc[0, "count"] == 3


def test_block_trades_and_unsettled_markets_dropped(markets):
    raw = [
        _trade("1", "KXHIGHNY-26JAN01-B40", "2026-01-01T12:00:00Z", 0.05, 10, "yes"),
        {**_trade("2", "KXHIGHNY-26JAN01-B40", "2026-01-01T12:00:00Z", 0.05, 10, "yes"),
         "is_block_trade": True},
        _trade("3", "KXHIGHNY-26JAN01-B44", "2026-01-01T12:00:00Z", 0.50, 10, "yes"),
    ]
    scored = me.score_trades(me.normalize_trades(raw), markets)
    assert list(scored["trade_id"]) == ["1"]
    assert set(markets["ticker"]) == {"KXHIGHNY-26JAN01-B40", "KXHIGHNY-26JAN01-B42"}


def test_maker_pnl_signs_and_zero_sum(markets):
    raw = [
        # taker buys a 5c longshot YES that loses: maker (short YES) earns 5c each
        _trade("1", "KXHIGHNY-26JAN01-B40", "2026-01-01T12:00:00Z", 0.05, 10, "yes"),
        # taker buys NO at 30c on the bracket that hits: maker long YES at 70c earns 30c
        _trade("2", "KXHIGHNY-26JAN01-B42", "2026-01-01T13:00:00Z", 0.70, 4, "no"),
    ]
    s = me.score_trades(me.normalize_trades(raw), markets).set_index("trade_id")
    assert s.loc["1", "maker_gross"] == pytest.approx(0.50)
    assert s.loc["1", "maker_price"] == pytest.approx(0.95)
    assert s.loc["2", "taker_price"] == pytest.approx(0.30)
    assert s.loc["2", "maker_gross"] == pytest.approx(1.20)
    assert (s["maker_gross"] + s["taker_gross"]).abs().max() == pytest.approx(0)
    # maker pays no fee by default, taker always does
    assert (s["maker_fee"] == 0).all() and (s["taker_fee"] > 0).all()
    assert s.loc["1", "hours_to_close"] == pytest.approx(17)
    assert s.loc["1", "local_hour"] == 7  # 12:00 UTC is 7 AM in New York in January


def test_maker_fee_rate_is_applied(markets):
    raw = [_trade("1", "KXHIGHNY-26JAN01-B40", "2026-01-01T12:00:00Z", 0.50, 100, "yes")]
    s = me.score_trades(me.normalize_trades(raw), markets, maker_fee_rate=0.0175)
    assert s.loc[0, "maker_fee"] == pytest.approx(0.44)  # 0.4375 rounded up
    assert s.loc[0, "maker_net"] == pytest.approx(50 - 0.44)


def test_markouts(markets):
    raw = [
        _trade("1", "KXHIGHNY-26JAN01-B42", "2026-01-01T12:00:00Z", 0.40, 1, "yes"),
        _trade("2", "KXHIGHNY-26JAN01-B42", "2026-01-01T12:03:00Z", 0.55, 1, "yes"),
        _trade("3", "KXHIGHNY-26JAN01-B42", "2026-01-02T04:30:00Z", 0.90, 1, "no"),
    ]
    s = me.add_markouts(me.score_trades(me.normalize_trades(raw), markets), (5, 60))
    s = s.set_index("trade_id")
    # maker sold YES at 40c, 5m later last trade is 55c: -15c against the maker
    assert s.loc["1", "markout_5m"] == pytest.approx(-0.15)
    # trade 3: maker long YES at 90c; 60m later the market has closed -> settles 1
    assert s.loc["3", "markout_60m"] == pytest.approx(0.10)
    assert s.loc["1", "markout_settle"] == pytest.approx(-0.60)


def test_summary_and_bootstrap_on_synthetic_longshot_bias():
    """Simulate a market where longshots are overpriced and check that the
    pipeline recovers a positive maker edge with a CI that excludes zero."""
    rng = np.random.default_rng(1)
    trades, mkts = [], []
    for e in range(400):
        ev = f"KXHIGHX-E{e}"
        for b in range(5):
            tk = f"{ev}-B{b}"
            true_p = 0.03
            mkts.append({"ticker": tk, "event_ticker": ev,
                         "result": "yes" if rng.random() < true_p else "no",
                         "close_time": "2026-02-01T00:00:00Z"})
            trades.append(_trade(f"{tk}-t", tk, "2026-01-31T12:00:00Z", 0.08, 10, "yes"))
    s = me.score_trades(me.normalize_trades(trades), me.normalize_markets(mkts))
    summ = me.summarize(s)
    assert summ.loc["all", "maker_net_per_contract_c"] > 0
    ci = me.bootstrap_maker_edge(s, n_boot=500)
    assert ci.lo > 0 and ci.p_le_zero < 0.05
    by = me.summarize(s, "taker_price_bucket")
    assert len(by) == 1
    cal = me.calibration_table(s)
    assert cal["yes_rate_minus_price"].iloc[0] < 0
