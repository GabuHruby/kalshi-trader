import gzip

import pytest

from kalshi_trader.paper import recorder as rec
from kalshi_trader.paper.report import add_settlement, render
from kalshi_trader.paper.simulator import Simulator, TapeBenchmark
from kalshi_trader.paper.strategy import StrategyConfig

E = "KXHIGHNY-26JUN22"
START = 1782140400.0  # 2026-06-22 11:00 in New York, outside the observation hours


def market(n, kind, floor, cap):
    return {
        "ticker": f"{E}-{n}", "event_ticker": E, "strike_type": kind, "floor_strike": floor,
        "cap_strike": cap, "open_time": "2026-06-21T14:00:00Z", "close_time": "2026-06-23T03:59:00Z",
    }


MARKETS = [market("LO", "less", None, 80), market("MID", "between", 80, 81), market("HI", "greater", 81, None)]
BOOKS = {
    f"{E}-LO": [[[9, 50]], [[89, 50]]],
    f"{E}-MID": [[[49, 50]], [[49, 50]]],
    f"{E}-HI": [[[39, 50]], [[59, 50]]],
}
HI = f"{E}-HI"


def feed(sim, seconds, start=START, books=BOOKS):
    """``seconds`` of quiet market: one book record a second."""
    sim.handle({"k": "markets", "t": start, "markets": MARKETS})
    for i in range(seconds):
        sim.handle({"k": "book", "t": start + i, "m": books if i == 0 else {}})


def tape(ticker, upto, trades=()):
    return {"k": "tape", "t": upto + 1, "ticker": ticker, "upto": upto, "trades": list(trades)}


def sweep(ts, n, yes=42):
    return {"id": str(ts), "ts": ts, "taker": "yes", "yes": yes, "n": n}


def live_orders(sim):
    return {(o.ticker, o.side): o.price for o in sim.quotes.values()}


def test_quotes_and_fill_flow_into_position_and_markouts():
    sim = Simulator(StrategyConfig("t"))
    feed(sim, 5)
    assert live_orders(sim) == {(f"{E}-LO", "no"): 89, (HI, "no"): 59}
    sim.handle(tape(HI, START + 4, [sweep(START + 3, 10)]))
    assert sim.position[HI] == -10
    # Paid 59c for NO that is worth 60c at the mid.
    assert sim.equity() == pytest.approx(0.10)
    for i in range(5, 400):
        sim.handle({"k": "book", "t": START + i, "m": {}})
    assert [r["markout_300s"] for r in sim.fill_rows] == [1.0]


def test_blind_feed_cancels_when_the_limit_passed_not_when_it_came_back():
    sim = Simulator(StrategyConfig("t"))
    feed(sim, 3)
    sim.handle({"k": "book", "t": START + 60, "m": {}})
    first = sim.exchange.orders[0]
    assert first.cancel_reason == "blind"
    assert first.cancel_at == pytest.approx(START + 2 + 5 + 0.25)
    assert live_orders(sim)  # resynced, so it quotes again


def test_kill_switch_can_be_turned_off_for_comparison():
    at_1250 = START + 110 * 60
    on, off = Simulator(StrategyConfig("t")), Simulator(StrategyConfig("t", kill_switch=False))
    feed(on, 3, at_1250)
    feed(off, 3, at_1250)
    assert not live_orders(on) and live_orders(off)
    assert [k["rule"] for k in on.kill_rows] == ["observation"]


def test_price_drop_moves_the_quote_at_once():
    sim = Simulator(StrategyConfig("t"))
    feed(sim, 2)
    sim.handle({"k": "book", "t": START + 2, "m": {HI: [[[41, 50]], [[57, 50]]]}})
    assert live_orders(sim)[HI, "no"] == 57


def test_report_renders_before_and_after_settlement():
    sim, bench = Simulator(StrategyConfig("t")), TapeBenchmark()
    for target in (sim, bench):
        feed(target, 5)
        target.handle(tape(HI, START + 4, [sweep(START + 3, 10)]))
    coverage = {"start": "a", "end": "b", "hours": 0.1, "gaps": 0, "lag": 1.0}
    assert "0 settled" in render([sim], bench.rows, {}, coverage)
    results = {HI: "no"}
    assert add_settlement(sim.fill_rows, results)["settle_pnl"].tolist() == [41]
    assert "1 settled" in render([sim], bench.rows, results, coverage)


# ------------------------------------------------------------------- recorder
class FakeApi:
    def __init__(self, pages):
        self.pages, self.calls = pages, []

    def get(self, path, params=None):
        self.calls.append((path, params))
        return self.pages.pop(0)


def raw_trade(tid, second):
    return {
        "trade_id": tid, "created_time": f"2026-06-22T15:00:{second:02d}Z", "taker_outcome_side": "yes",
        "yes_price_dollars": "0.4200", "count_fp": "3.00",
    }


def test_tape_fetch_pages_and_drops_duplicates():
    out = []
    api = FakeApi([
        {"trades": [raw_trade("b", 9), raw_trade("a", 5)], "cursor": "x"}, {"trades": []},
        {"trades": [raw_trade("c", 11), raw_trade("b", 9)]},
    ])
    now = [START + 10]
    r = rec.Recorder(api, out.append, clock=lambda: now[0])
    r.tape_upto[HI], r.seen[HI] = START, set()
    r.fetch_tape(HI)
    now[0] = START + 12
    r.fetch_tape(HI)
    assert [[t["id"] for t in o["trades"]] for o in out] == [["a", "b"], ["c"]]
    assert [o["upto"] for o in out] == [START + 9, START + 11]


def test_touch_changes_flag_a_possible_trade():
    old = [[[40, 10]], [[58, 10]]]
    assert not rec.may_have_traded(old, [[[40, 12], [39, 5]], [[58, 10]]])
    assert rec.may_have_traded(old, [[[40, 9]], [[58, 10]]])
    assert rec.may_have_traded(old, [[[39, 10]], [[58, 10]]])
    assert rec.may_have_traded(old, [[[41, 5], [40, 10]], [[58, 10]]])
    assert rec.may_have_traded(old, [[], [[58, 10]]])


def test_truncated_recording_keeps_later_files(tmp_path):
    for name, t in (("weather-1.jsonl.gz", 1), ("weather-2.jsonl.gz", 2)):
        with gzip.open(tmp_path / name, "wt") as fh:
            fh.write('{"k":"book","t":%d,"m":{}}\n' % t * 50)
    broken = tmp_path / "weather-1.jsonl.gz"
    broken.write_bytes(broken.read_bytes()[:-9])
    assert list(rec.read_records(list(tmp_path.glob("*"))))[-1]["t"] == 2
