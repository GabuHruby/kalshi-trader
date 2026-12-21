from kalshi_trader.data.kalshi_client import KalshiClient


class FakeResp:
    def __init__(self, payload, status=200):
        self._p, self.status_code, self.headers = payload, status, {}

    def json(self):
        return self._p

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class FakeSession:
    """Serves canned pages keyed by (path, cursor) and records calls."""

    def __init__(self, pages):
        self.pages, self.calls = pages, []

    def get(self, url, params=None, timeout=None):
        path = url.split("/trade-api/v2")[1]
        self.calls.append((path, dict(params or {})))
        return FakeResp(self.pages[(path, (params or {}).get("cursor"))])


def _client(pages):
    return KalshiClient(min_interval_s=0, session=FakeSession(pages))


CUTOFF = {"market_settled_ts": "2026-06-01T00:00:00Z", "trades_created_ts": 1780000000}


def test_trades_paginate_and_dedupe_across_archive():
    pages = {
        ("/historical/cutoff", None): CUTOFF,
        ("/historical/trades", None): {"trades": [{"trade_id": "a"}], "cursor": "c1"},
        ("/historical/trades", "c1"): {"trades": [{"trade_id": "b"}], "cursor": ""},
        ("/markets/trades", None): {"trades": [{"trade_id": "b"}, {"trade_id": "c"}], "cursor": None},
    }
    c = _client(pages)
    ids = sorted(t["trade_id"] for t in c.trades("T", open_ts=1, close_ts=2_000_000_000))
    assert ids == ["a", "b", "c"]


def test_trades_skip_archive_when_market_is_recent():
    pages = {
        ("/historical/cutoff", None): CUTOFF,
        ("/markets/trades", None): {"trades": [{"trade_id": "x"}], "cursor": ""},
    }
    c = _client(pages)
    c.trades("T", open_ts=1_790_000_000, close_ts=1_790_100_000)
    assert all(p != "/historical/trades" for p, _ in c.session.calls)


def test_settled_markets_merge_live_and_archive():
    pages = {
        ("/markets", None): {"markets": [{"ticker": "B", "v": "live"}], "cursor": ""},
        ("/historical/markets", None): {"markets": [{"ticker": "A"}, {"ticker": "B", "v": "old"}], "cursor": ""},
    }
    ms = {m["ticker"]: m for m in _client(pages).settled_markets("S")}
    assert set(ms) == {"A", "B"} and ms["B"]["v"] == "live"
