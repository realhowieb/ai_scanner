import datetime as dt
import unittest
from unittest import mock

from api import ticker_pages as tp


def row(**kw):
    base = {"Ticker": "ABC", "Last": 100.0, "PctChange": 2.0, "GapPct": 0.5, "BreakoutPos20D": 1.0,
            "VolRel20": 2.0, "Trend20D%": 8.0, "EMACross": None,
            "Spark10D": [95, 96, 97, 98, 99, 99.5, 99, 98.5, 99.5, 100],
            "IndicatorEvidence": {"sma50": 90.0, "rsi_14": 62.0, "prior_5_rsi_low": 50.0, "close": 100.0}}
    base.update(kw)
    return base


def sighting(day, setup="breakout", r5=0.03, b5=0.01, mae=-0.02, price=50.0):
    return {"ticker": "ABC", "setup": setup, "entry_day": day, "scan_price": price, "return_5d": r5,
            "benchmark_return_5d": b5, "mae_5d": mae}


RUN = {"run_id": 7, "scan_at": "2026-12-24T20:37:00+00:00",
       "rows": {"ABC": [row()], "XYZ": [row(Ticker="XYZ")]},
       "matched": {"ABC": ["breakout"], "XYZ": ["breakout"]}}


class PageTest(unittest.TestCase):
    def setUp(self):
        tp._pages._items.clear()
        tp._shared._items.clear()
        self.patches = [
            mock.patch.object(tp, "_latest_run", return_value=RUN),
            mock.patch.object(tp, "_name", return_value=("ABC Corp", True)),
            mock.patch.object(tp, "_record", return_value={"breakout": {
                "id": "breakout", "name": "Breakout", "summary": "s", "picks": 300, "matured": 280,
                "enough_data": True, "avg_return_5d": -0.4, "avg_vs_spy_5d": -0.3, "up_rate": 48.0,
                "hit_rate": 30.0, "worst_5pct": -9.0, "dip_median": -2.3, "first_day": "2026-09-24"}}),
            mock.patch.object(tp, "_condition", return_value={"available": True, "condition": "risk_off", "label": "Risk-off"}),
            mock.patch.object(tp, "_sector_strength", return_value=None),
            mock.patch.object(tp, "_earnings", return_value=None),
            mock.patch.object(tp, "_counts", return_value=[]),
            mock.patch("db.setup_observations.fetch_ticker",
                       return_value=[sighting(dt.date(2026, 12, 23), r5=None, b5=None, mae=None),
                                     sighting(dt.date(2026, 12, 1), setup="coiled", r5=-0.02, b5=0.01)]),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def test_page_has_checks_record_and_past_without_score(self):
        p = tp.build_page("abc")
        self.assertEqual(p["ticker"], "ABC")
        self.assertTrue(p["in_latest_scan"])
        self.assertTrue(p["indexable"])
        self.assertEqual(p["checks"][0]["id"], "breakout")
        self.assertTrue(p["checks"][0]["matched"])
        self.assertEqual(len(p["checks"]), 6)
        self.assertEqual([m["id"] for m in p["matched"]][:1], ["breakout"])
        self.assertEqual(p["records"][0]["picks"], 300)
        self.assertEqual(p["price"], 100.0)
        # past: pending first, then a loser shown as such
        self.assertFalse(p["past"][0]["matured"])
        self.assertEqual(p["past"][1]["return_5d"], -2.0)
        self.assertEqual(p["past"][1]["vs_spy_5d"], -3.0)
        self.assertEqual(p["own"], {"picks": 2, "matured": 1, "up": 0, "avg_return_5d": -2.0,
                                    "first_day": "2026-12-01", "last_day": "2026-12-23"})
        self.assertEqual(p["related"]["setup"], ["XYZ"])
        for k in ("hsf_score", "reasons", "risks", "score"):
            self.assertNotIn(k, p)

    def test_unknown_ticker(self):
        with mock.patch.object(tp, "_name", return_value=(None, True)):
            with self.assertRaises(tp.UnknownTicker):
                tp.build_page("ZZZZ")

    def test_listed_stock_without_history_is_not_indexable(self):
        with mock.patch("db.setup_observations.fetch_ticker", return_value=[]), \
             mock.patch.object(tp, "_quote", return_value=(10.0, 1.0, False)):
            p = tp.build_page("QQQQ")
        self.assertFalse(p["indexable"])
        self.assertEqual(p["checks"], [])
        self.assertEqual(p["past"], [])

    def test_index_merges_history_and_latest_scan(self):
        with mock.patch.object(tp, "_counts", return_value=[{"ticker": "ABC", "picks": 5, "last_day": dt.date(2026, 12, 23)}]):
            idx = tp.build_index()
        got = {r["ticker"]: r for r in idx["tickers"]}
        self.assertEqual(set(got), {"ABC", "XYZ"})
        self.assertEqual(got["ABC"]["picks"], 5)
        self.assertEqual(got["XYZ"]["today"], ["breakout"])
        self.assertEqual(idx["tickers"][0]["ticker"], "ABC")


if __name__ == "__main__":
    unittest.main()
