import datetime as dt
import unittest

from analytics import setup_record as sr
from scan import setups as st


def row(**kw):
    base = {"Ticker": "ABC", "Last": 100.0, "PctChange": 2.0, "GapPct": 0.5, "BreakoutPos20D": 1.0,
            "VolRel20": 2.0, "Trend20D%": 8.0, "EMACross": None,
            "Spark10D": [95, 96, 97, 98, 99, 99.5, 99, 98.5, 99.5, 100],
            "IndicatorEvidence": {"sma50": 90.0, "rsi_14": 62.0, "prior_5_rsi_low": 50.0, "close": 100.0}}
    base.update(kw)
    return base


def ids(r):
    return [s["id"] for s in st.matched(r)]


class RulesTest(unittest.TestCase):
    def test_breakout(self):
        self.assertIn("breakout", ids(row()))
        self.assertNotIn("breakout", ids(row(VolRel20=1.2)))
        self.assertNotIn("breakout", ids(row(BreakoutPos20D=0.98)))
        self.assertNotIn("breakout", ids(row(PctChange=-0.5)))

    def test_pullback(self):
        r = row(Last=100.0, BreakoutPos20D=0.95, Spark10D=[104, 103, 102, 101, 100, 99, 99, 98, 99, 100])
        self.assertIn("pullback", ids(r))
        self.assertNotIn("pullback", ids({**r, "IndicatorEvidence": {"sma50": 105.0}}))
        self.assertNotIn("pullback", ids({**r, "Trend20D%": -1.0}))

    def test_gap_and_go_holds_open(self):
        self.assertIn("gap_and_go", ids(row(GapPct=4.0, PctChange=5.0, VolRel20=2.0)))
        self.assertNotIn("gap_and_go", ids(row(GapPct=4.0, PctChange=2.0, VolRel20=2.0)))  # faded below open

    def test_coiled(self):
        r = row(BreakoutPos20D=0.98, VolRel20=0.7, Spark10D=[98, 98.5, 99, 98, 98.2, 99, 99.4, 98.8, 99.1, 99.0], Last=99.0)
        self.assertIn("coiled", ids(r))
        self.assertNotIn("coiled", ids({**r, "VolRel20": 1.4}))

    def test_golden_cross_needs_cross_and_50d(self):
        self.assertIn("golden_cross", ids(row(EMACross="Golden")))
        self.assertNotIn("golden_cross", ids(row(EMACross="Death")))
        self.assertNotIn("golden_cross", ids(row(EMACross="Golden", IndicatorEvidence={"sma50": 120.0})))

    def test_oversold_bounce(self):
        ev = {"sma50": 110.0, "rsi_14": 38.0, "prior_5_rsi_low": 27.0}
        self.assertIn("oversold_bounce", ids(row(IndicatorEvidence=ev, PctChange=1.5, VolRel20=1.2)))
        self.assertNotIn("oversold_bounce", ids(row(IndicatorEvidence={**ev, "prior_5_rsi_low": 35.0})))

    def test_missing_inputs_are_unknown_not_matched(self):
        checks = {c["id"]: c for c in st.evaluate({"Ticker": "X", "Last": 10.0})}
        self.assertFalse(any(c["matched"] for c in checks.values()))
        self.assertIsNone(checks["breakout"]["rules"][0]["passed"])

    def test_rule_checklist_shows_numbers(self):
        b = next(c for c in st.matched(row()) if c["id"] == "breakout")
        self.assertEqual([r["passed"] for r in b["rules"]], [True, True, True])
        self.assertEqual(b["rules"][1]["value"], "2.0×")

    def test_merge_unions_rows_in_fixed_order(self):
        got = [s["id"] for s in st.merge([row(EMACross="Golden"), row(GapPct=4.0, PctChange=5.0)])]
        self.assertEqual(got, [i for i in st.SETUP_IDS if i in got])
        self.assertIn("golden_cross", got)
        self.assertIn("gap_and_go", got)

    def test_garbage_never_raises(self):
        self.assertEqual(st.matched(row(Spark10D="x", IndicatorEvidence="y", VolRel20="nan")), [])
        self.assertEqual(st.evaluate(None), [])


class RecordTest(unittest.TestCase):
    def test_sightings_one_per_ticker_setup(self):
        t = dt.datetime(2026, 12, 23, 15, 0, tzinfo=dt.timezone.utc)
        got = sr.sightings_from_rows([row(), row(), row(Ticker="XYZ", VolRel20=0.5, BreakoutPos20D=0.5, **{"Trend20D%": -5.0})],
                                     run_id=1, created_at=t)
        self.assertEqual([(g["ticker"], g["setup"]) for g in got], [("ABC", "breakout")])
        self.assertEqual(got[0]["entry_day"], dt.date(2026, 12, 23))

    def test_entry_day_is_et(self):
        t = dt.datetime(2026, 12, 24, 2, 0, tzinfo=dt.timezone.utc)  # 9 PM ET on the 23rd
        self.assertEqual(sr.sightings_from_rows([row()], run_id=1, created_at=t)[0]["entry_day"], dt.date(2026, 12, 23))

    def test_summary_hides_numbers_until_enough_picks(self):
        d = dt.date(2026, 11, 2)
        rows = [{"setup": "breakout", "entry_day": d, "return_5d": 0.01, "mfe_5d": 0.05, "benchmark_return_5d": 0.0}] * 5
        got = {g["id"]: g for g in sr.summarize(rows)["setups"]}
        self.assertEqual(got["breakout"]["matured"], 5)
        self.assertFalse(got["breakout"]["enough_data"])
        self.assertIsNone(got["breakout"]["avg_return_5d"])

    def test_summary_numbers(self):
        d = dt.date(2026, 11, 2)
        rows = ([{"setup": "gap_and_go", "entry_day": d, "return_5d": 0.02, "mfe_5d": 0.06, "benchmark_return_5d": 0.01}] * 20
                + [{"setup": "gap_and_go", "entry_day": d, "return_5d": -0.10, "mfe_5d": 0.01, "benchmark_return_5d": 0.01}] * 10
                + [{"setup": "gap_and_go", "entry_day": d, "return_5d": None}] * 3)
        g = next(x for x in sr.summarize(rows)["setups"] if x["id"] == "gap_and_go")
        self.assertEqual((g["picks"], g["matured"], g["pending"]), (33, 30, 3))
        self.assertTrue(g["enough_data"])
        self.assertAlmostEqual(g["hit_rate"], 66.67, places=2)
        self.assertAlmostEqual(g["avg_return_5d"], -2.0, places=2)
        self.assertAlmostEqual(g["avg_vs_spy_5d"], -3.0, places=2)
        self.assertEqual(g["worst"], -10.0)
        self.assertEqual(sr.summarize(rows)["setups"][0]["id"], "gap_and_go")  # most matured first


if __name__ == "__main__":
    unittest.main()
