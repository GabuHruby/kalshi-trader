import pytest

from kalshi_trader.paper.exchange import SimExchange

T = "KXHIGHNY-X-B50"


def book(yes, no):
    return [[list(x) for x in yes], [list(x) for x in no]]


def trade(ts, taker, yes, n):
    return {"id": str(ts), "ts": ts, "taker": taker, "yes": yes, "n": n}


def resting(queue_model="back", size=10, side="yes", price=40, yes=((40, 100),), no=((58, 100),)):
    """An order live since t=1 behind the size shown at t=0."""
    ex = SimExchange(queue_model, latency_s=0.5)
    ex.on_book(0, T, book(yes, no))
    order = ex.place(0.5, T, side, price, size)
    ex.on_tape(1, T, 1, [])
    return ex, order


def test_waits_for_the_queue_ahead():
    ex, order = resting()
    assert order.ahead == 100
    assert ex.on_tape(3, T, 3, [trade(2, "no", 40, 100)]) == []
    fills = ex.on_tape(5, T, 5, [trade(4, "no", 40, 4)])
    assert [(f.size, f.how) for f in fills] == [(4, "queue")]
    assert order.remaining == 6


def test_only_takers_on_the_other_side_reach_us():
    ex, order = resting()
    assert ex.on_tape(3, T, 3, [trade(2, "yes", 40, 500)]) == []
    assert order.ahead == 100


def test_no_side_uses_the_complement_price():
    ex, _ = resting(side="no", price=58)
    fills = ex.on_tape(3, T, 3, [trade(2, "yes", 42, 105)])
    assert [(f.price, f.size) for f in fills] == [(58, 5)]


def test_trade_at_a_worse_price_fills_us_despite_the_queue():
    ex, _ = resting()
    fills = ex.on_tape(3, T, 3, [trade(2, "no", 39, 25)])
    assert [(f.size, f.how, f.price) for f in fills] == [(10, "through", 40)]


def test_one_sweep_uses_up_the_queue_before_reaching_us():
    """The tape listed the far price first; 100 were ahead and 104 traded."""
    ex, _ = resting()
    fills = ex.on_tape(3, T, 3, [trade(2, "no", 39, 4), trade(2, "no", 40, 100)])
    assert [(f.size, f.how) for f in fills] == [(4, "through")]


def test_order_resting_through_our_price_fills_us():
    ex, _ = resting()
    ex.on_book(2, T, book([(38, 5)], [(61, 7)]))
    fills = ex.on_tape(3, T, 3, [])
    assert [(f.size, f.how) for f in fills] == [(7, "crossed")]


@pytest.mark.parametrize("model, ahead", [("back", 60), ("prorata", 60)])
def test_a_trade_is_not_counted_again_when_the_book_shows_it(model, ahead):
    ex, order = resting(model)
    ex.on_book(3, T, book([(40, 60)], [(58, 100)]))
    ex.on_tape(4, T, 4, [trade(2, "no", 40, 40)])
    assert order.ahead == ahead


@pytest.mark.parametrize("model, ahead", [("back", 100), ("prorata", 75)])
def test_queue_models_differ_on_who_cancelled(model, ahead):
    """100 join behind us, then 50 of the 200 cancel."""
    ex, order = resting(model)
    ex.on_book(2, T, book([(40, 200)], [(58, 100)]))
    ex.on_book(3, T, book([(40, 150)], [(58, 100)]))
    ex.on_tape(4, T, 4, [])
    assert order.ahead == ahead


def test_back_model_cannot_be_behind_more_than_is_shown():
    ex, order = resting("back")
    ex.on_book(2, T, book([(40, 30)], [(58, 100)]))
    ex.on_tape(3, T, 3, [])
    assert order.ahead == 30


def test_late_tape_still_fills_an_order_cancelled_since():
    ex, order = resting()
    ex.cancel(5, order, "burst")  # lands at 5.5
    fills = ex.on_tape(9, T, 9, [trade(5.4, "no", 39, 3), trade(5.6, "no", 39, 3)])
    assert [f.ts for f in fills] == [5.4]


def test_post_only_order_that_would_cross_is_rejected():
    ex, order = resting(price=42)
    assert order.rejected and not order.active


def test_block_trades_do_not_touch_the_queue():
    ex, order = resting()
    ex.on_tape(3, T, 3, [{**trade(2, "no", 40, 500), "block": True}])
    assert order.ahead == 100
