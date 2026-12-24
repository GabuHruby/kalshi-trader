"""Tests for the NBM parser, the daily-high model and its evaluation."""

from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

from kalshi_trader.analysis import fair_value as fv
from kalshi_trader.data.kalshi_client import _retry_delay, candle_quotes
from kalshi_trader.data.nbm import parse_block, parse_nbs_block
from kalshi_trader.models.daily_high import (
    HighModel, bracket_bounds, interval_prob, raw_nbm_probs,
)

UP = datetime(2026, 6, 10, 8, 13, tzinfo=timezone.utc)
BLOCK = """ KNYC    NBM V5.0 NBP GUIDANCE    6/10/2026  0700 UTC
        THU 11| FRI 12| SAT 13
 UTC    00  12| 00  12| 00  12
 FHR    17  29| 41  53| 65  77
 TXNMN  82  73| 93  76| 94  74
 TXNSD   3   2|  3   3|  4   3
 TXNP1  79  70| 89  72| 90  70
 TXNP2  81  72| 91  74| 92  72
 TXNP5  83  73| 93  75| 95  74
 TXNP7  84  74| 96  77| 97  76
 TXNP9  86  75| 98  78|100  77
 WSPP1   0   0|  0   0|  0   0
"""


# ------------------------------------------------------------------- parser
@pytest.mark.parametrize("header", ["NBM V5.0 NBP", "NBM  NBP"])  # tag dropped in Nov 2026
def test_parse_block_picks_highs_and_local_day(header):
    today, tomorrow = parse_block(BLOCK.replace("NBM V5.0 NBP", header), UP)
    assert (today.target_date, tomorrow.target_date) == (date(2026, 6, 10), date(2026, 6, 11))
    assert (today.mean, today.p10, today.p90) == (82, 79, 86)  # not the 73 overnight low
    assert today.available_at == UP


def test_parse_block_rejects_truncated_bulletin():
    with pytest.raises(ValueError):
        parse_block(BLOCK.split(" TXNP5")[0], UP)


NBS = """ KNYC    NBM V4.2 NBS GUIDANCE    1/03/2025  0700 UTC
 DT /JAN   3      /JAN   4                /JAN   5
 UTC  12 15 18 21 00 03 06 09 12 15 18 21 00 03 06
 FHR  05 08 11 14 17 20 23 26 29 32 35 38 41 44 47
 TXN              39          28          34
 TMP  41 34 37 37 36 34 32 30 29 31 34 33 32 30 29
"""


def test_nbs_max_covers_the_settlement_day_not_just_daytime():
    got = parse_nbs_block(NBS, "America/New_York")
    # Jan 3: the 41 at 12 UTC (7 AM) beats every afternoon value and counts
    assert got[date(2025, 1, 3)] == {"t3h_max": 41, "txn": 39}
    # Jan 4 starts at 05 UTC, so the 34 at 03 UTC belongs to Jan 3
    assert got[date(2025, 1, 4)] == {"t3h_max": 34, "txn": 34}


def test_nbs_day_boundary_ignores_daylight_saving():
    # 04 UTC in July is midnight EDT but 11 PM EST, still the previous climate day
    block = """ KNYC    NBM V5.0 NBS GUIDANCE    7/03/2025  0100 UTC
 DT /JUL   3
 UTC  04 05 00
 FHR  03 04 23
 TXN        88
 TMP  95 80 85
"""
    assert parse_nbs_block(block, "America/New_York")[date(2025, 7, 3)] == {"t3h_max": 85, "txn": 88}


def test_candle_quotes_reads_live_and_archived_field_names():
    live = {"end_period_ts": 5, "volume_fp": "2.00", "yes_bid": {"close_dollars": "0.10"},
            "yes_ask": {"close_dollars": "0.12"}}
    old = {"end_period_ts": 5, "volume": "2.00", "yes_bid": {"close": "0.10"}, "yes_ask": {"close": "0.12"}}
    assert candle_quotes(live) == candle_quotes(old) == (5, 0.10, 0.12, 2.0)


def test_retry_delay_follows_the_server():
    assert _retry_delay({"x-ratelimit-reset": "2.9"}, 6) == pytest.approx(3.0)
    assert _retry_delay({}, 3) == 8


# -------------------------------------------------------------------- model
def _history(n_days=500, bias=2.0, noise=3.0, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for d in pd.date_range("2024-01-01", periods=n_days):
        for st in ("KAAA", "KBBB"):
            mu = rng.uniform(40, 90)
            sd = 2.0
            q = {k: round(mu + z * sd) for k, z in
                 zip(("p10", "p25", "p50", "p75", "p90"), (-1.28, -0.67, 0, 0.67, 1.28))}
            high = mu + (bias if st == "KAAA" else 0.0) + noise * rng.standard_normal()
            rows.append({"station": st, "target_date": d, "mean": round(mu), "sd": sd, **q,
                         "high_f": round(high)})
    return pd.DataFrame(rows)


def test_fit_recovers_station_bias_and_spread():
    h = _history()
    m = HighModel.fit(h)
    loc, scale = m.params(h)
    center = h[["mean"]].to_numpy().ravel()
    gap = pd.Series(loc - center).groupby(h["station"]).mean()
    assert gap["KAAA"] == pytest.approx(2.0, abs=0.35)
    assert gap["KBBB"] == pytest.approx(0.0, abs=0.35)
    assert np.mean(scale) == pytest.approx(3.0, abs=0.3)  # NBM claimed 2


def test_fit_beats_raw_nbm_out_of_sample():
    h = _history(700)
    train, test = h.iloc[:1000], h.iloc[1000:]
    y = test["high_f"].to_numpy(float)
    fitted = np.log(HighModel.fit(train).bracket_probs(test, y, y)).mean()
    raw = np.log(raw_nbm_probs(test, y, y)).mean()
    assert fitted > raw + 0.05


def test_bracket_probs_partition_to_one():
    h = _history()
    f = pd.concat([h.iloc[[0]]] * 4)
    p = HighModel.fit(h).bracket_probs(f, [-np.inf, 60, 62, 64], [59, 61, 63, np.inf])
    assert p.sum() == pytest.approx(1.0)


def test_interval_prob_keeps_precision_in_upper_tail():
    lower = interval_prob(-41.0, -40.0, 0.0, 1.0, 30.0)
    assert interval_prob(40.0, 41.0, 0.0, 1.0, 30.0) == pytest.approx(float(lower))
    assert lower > 0


def test_bracket_bounds_match_kalshi_wording():
    assert bracket_bounds({"strike_type": "greater", "floor_strike": 82}) == (83, np.inf)
    assert bracket_bounds({"strike_type": "less", "cap_strike": 75}) == (-np.inf, 74)
    assert bracket_bounds({"strike_type": "between", "floor_strike": 81, "cap_strike": 82}) == (81, 82)


def test_model_learns_to_use_nbs_and_survives_its_absence():
    h = _history(700)
    h["txn"] = h["high_f"] + np.random.default_rng(1).normal(0, 1, len(h)).round()
    h["t3h_max"] = h["txn"] - 1
    m = HighModel.fit(h)
    err = np.abs(m.params(h)[0] - h["high_f"]).mean()
    blind = h.assign(txn=np.nan, t3h_max=np.nan)
    assert err < 1.2 < np.abs(m.params(blind)[0] - h["high_f"]).mean() < 4
    assert np.isfinite(HighModel.fit(blind).params(blind)[1]).all()


# --------------------------------------------------------------- evaluation
SNAP = fv.Snapshot("t", 0, 9)
DAY = pd.Timestamp("2026-06-10")


def _utc(s):
    return pd.Timestamp(s, tz="UTC")


def test_forecast_uploaded_after_snapshot_is_not_used():
    f = pd.DataFrame({
        "station": "KNYC", "target_date": DAY, "run": [_utc("2026-06-10 01:00"), _utc("2026-06-10 07:00")],
        "available_at": [_utc("2026-06-10 02:10"), _utc("2026-06-10 09:01")], "mean": [80, 85],
    })
    days = pd.DataFrame({"station": ["KNYC"], "target_date": [DAY]})
    assert fv.latest_forecasts(f, days, SNAP)["mean"].tolist() == [80]


def test_quote_after_snapshot_is_not_used():
    b = pd.DataFrame({"ticker": ["A"], "target_date": [DAY]})
    q = pd.DataFrame({"ticker": "A", "ts": [_utc("2026-06-10 09:00"), _utc("2026-06-10 10:00")],
                      "bid": [0.1, 0.8], "ask": [0.2, 0.9]})
    assert fv.quotes_at(q, b, SNAP)["bid"].tolist() == [0.1]


def _events(n=400, seed=1):
    """Three-bracket events: the model knows the truth, the market is noisy."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        truth = rng.dirichlet([2, 2, 2])
        market = truth * np.exp(0.8 * rng.standard_normal(3))
        market /= market.sum()
        win = rng.choice(3, p=truth)
        for j in range(3):
            rows.append({"event_ticker": f"E{i}", "ticker": f"E{i}-{j}", "snapshot": "t", "station": "K",
                         "target_date": DAY + pd.Timedelta(days=i), "won": j == win,
                         "p_model": truth[j], "p_market": market[j],
                         "bid": market[j] - 0.01, "ask": market[j] + 0.01})
    return pd.DataFrame(rows)


def test_compare_and_blend_find_a_better_model():
    df = _events()
    d = fv.compare(df, "p_model")
    assert d.estimate < 0 and d.hi < 0
    a, b = fv.fit_pool(df)
    assert b > 0.6 and b > a


def test_blend_ignores_a_useless_model():
    df = _events()
    df["p_model"], df["p_market"] = np.random.default_rng(0).dirichlet([2, 2, 2], 400).ravel(), df["p_model"]
    a, b = fv.fit_pool(df)
    assert abs(b) < 0.2 and a == pytest.approx(1.0, abs=0.25)


def test_sharpened_market_control_contains_no_model():
    df = _events()
    other = df.assign(p_model=np.random.default_rng(5).dirichlet([1, 1, 1], 400).ravel())
    pd.testing.assert_series_equal(fv.add_blend(df)["p_sharp"], fv.add_blend(other)["p_sharp"])


def test_blend_is_walk_forward():
    df = _events()
    base = fv.add_blend(df)
    cut = DAY + pd.Timedelta(days=200)
    changed = df.copy()
    late = changed["target_date"] >= cut
    changed.loc[late, "won"] = changed.loc[late, "won"].to_numpy()[::-1]
    again = fv.add_blend(changed)
    month = cut.to_period("M").start_time
    early = base["target_date"] < month
    assert base.loc[early, "p_blend"].isna().any()  # nothing before enough history
    pd.testing.assert_series_equal(base.loc[early, "p_blend"], again.loc[early, "p_blend"])


def test_taker_trade_pays_spread_and_fee():
    df = _events(1).assign(bid=[0.38, 0.0, 0.0], ask=[0.40, 1.0, 1.0], won=[True, False, False],
                           p_model=[0.60, 0.2, 0.2])
    t = fv.taker_trades(df, "p_model", 0.05)
    assert len(t) == 1 and t["side"].item() == "yes"
    assert t["pnl"].item() == pytest.approx(1 - 0.40 - 0.07 * 0.4 * 0.6)
