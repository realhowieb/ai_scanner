"""Risk tools: stop by setup, ADR check, position cap, setup dips, journal open risk."""
from __future__ import annotations

from unittest import mock

from analytics.setup_record import summarize
from api import trading
from ui.trade_plan import adr, build_trade_plan, setup_level, setup_stop


def bars(n=20, high=100.0, low=96.0, close=98.0):
    return [{"high": high, "low": low, "close": close} for _ in range(n)]


BREAKOUT = {"Last": 103.0, "PctChange": 3.0, "GapPct": 0.5, "BreakoutPos20D": 1.0, "VolRel20": 2.0,
            "Volatility20D%": 6.0, "named_setups": [{"id": "breakout", "name": "Breakout"}]}


def test_breakout_stop_sits_just_under_the_cleared_high():
    r = setup_stop(BREAKOUT, 103.0, bars())
    assert r["source"] == "setup" and r["setup"] == "breakout" and r["level"] == 100.0
    p = build_trade_plan(BREAKOUT, daily=bars())
    assert p["stop"] == round(100.0 * 0.997, 2)
    assert p["stop_rule"]["source"] == "setup" and p["stop_rule"]["setup_name"] == "Breakout"
    assert p["stop_rule"]["level"] == 100.0


def test_without_a_setup_the_volatility_rule_stays():
    p = build_trade_plan({"Last": 100.0, "Volatility20D%": 6.0}, daily=bars())
    assert p["stop_rule"]["source"] == "volatility" and p["stop_pct"] == 3.0


def test_setup_stop_clamped_to_2_and_8_percent_with_warnings():
    near = dict(BREAKOUT, Last=100.5)
    p = build_trade_plan(near, daily=bars())
    assert p["stop_pct"] == 2.0 and any("2% minimum" in w for w in p["warnings"])
    far = dict(BREAKOUT, Last=120.0)
    p = build_trade_plan(far, daily=bars())
    assert p["stop_pct"] == 8.0 and any("extended" in w for w in p["warnings"])
    assert p["stop_rule"]["setup_stop_pct"] > 8


def test_setup_not_holding_falls_back_and_says_so():
    below = dict(BREAKOUT, Last=99.0)
    p = build_trade_plan(below, daily=bars())
    assert p["stop_rule"]["source"] == "volatility"
    assert any("isn't holding" in w for w in p["warnings"])


def test_other_setup_levels():
    gap = {"Last": 110.0, "PctChange": 10.0, "GapPct": 5.0}
    assert round(setup_level(gap, "gap_and_go"), 2) == 105.0
    spark = {"Spark10D": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]}
    assert setup_level(spark, "pullback") == 14.5
    assert setup_level(spark, "coiled") == 10
    b = [{"high": 10 + i, "low": 9 + i, "close": 9.5 + i} for i in range(12)]
    assert setup_level({}, "coiled", b) == 11  # lowest low of the last 10 sessions
    assert setup_level({}, "breakout", b) is None  # needs 20 sessions


def test_adr_and_tight_stop_warning():
    assert adr(bars(14, high=104.0, low=100.0)) == 4.0
    assert adr(bars(5)) is None
    p = build_trade_plan(BREAKOUT, daily=bars(20, high=100.0, low=90.0))  # ADR $10, risk ~3.3
    assert p["adr"] == 10.0 and p["stop_adr"] < 1
    assert any("average daily range" in w for w in p["warnings"])


def test_position_cap():
    p = build_trade_plan({"Last": 100.0, "Volatility20D%": 4.0}, account_size=10_000, risk_pct=1.0)
    assert p["shares"] == 50 and p["capped_by_position"] is False   # $100 / $2 risk
    p = build_trade_plan({"Last": 100.0, "Volatility20D%": 4.0}, account_size=10_000, risk_pct=1.0,
                         max_position_pct=25)
    assert p["shares"] == 25 and p["shares_by_risk"] == 50 and p["capped_by_position"] is True
    assert p["position_pct_of_account"] == 25.0 and p["risk_if_stopped"] == 50.0


def test_setup_record_dips():
    rows = [{"setup": "breakout", "entry_day": None, "return_5d": 0.02 if i % 2 else -0.03,
             "mae_5d": -0.01 * (i % 10), "mfe_5d": 0.03, "benchmark_return_5d": 0.0} for i in range(40)]
    g = next(x for x in summarize(rows)["setups"] if x["id"] == "breakout")
    assert g["dip_median"] is not None and g["dip_median"] < 0
    assert 0 < g["dip_4_rate"] < 100 and g["dip_8_rate"] < g["dip_4_rate"]
    few = next(x for x in summarize(rows[:5])["setups"] if x["id"] == "breakout")
    assert few["dip_median"] is None   # hidden below min picks


def test_journal_open_risk():
    t = {"entry_price": 100.0, "shares": 10, "stop_price": 95.0}
    assert trading._open_risk(t, 102.0, None) == {"stop": 95.0, "stop_source": "yours", "at_risk": 70.0}
    assert trading._open_risk({"entry_price": 100.0, "shares": 10}, None, {"stop": 97.0})["at_risk"] == 30.0
    assert trading._open_risk({"entry_price": 100.0, "shares": 10}, 101.0, None)["stop"] is None
    assert trading._open_risk(dict(t, stop_price=103.0), 101.0, None)["at_risk"] == 0.0


def test_journal_summary_totals_open_risk():
    trades = [{"id": 1, "ticker": "AAA", "entry_price": 100.0, "shares": 10, "stop_price": 95.0, "closed_at": None},
              {"id": 2, "ticker": "BBB", "entry_price": 50.0, "shares": 4, "stop_price": None, "closed_at": None}]
    with mock.patch("db.trades.list_trades", return_value=trades), \
            mock.patch("db.trades.journal_stats", return_value=None), \
            mock.patch.object(trading, "_reconcile"), \
            mock.patch.object(trading, "_quotes", return_value={"AAA": 100.0, "BBB": 50.0}), \
            mock.patch("api.trade_alerts.for_journal", return_value={}):
        out = trading.journal("u")
    assert out["summary"]["open_risk"] == 50.0 and out["summary"]["open_without_stop"] == 1
