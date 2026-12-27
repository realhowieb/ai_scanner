import datetime as dt
import unittest
from unittest import mock

from api import market_days as md


def sighting(ticker, setup="pullback", r5=0.03, b5=0.01, mae=-0.02, price=50.0, recomputed=True):
    return {"ticker": ticker, "setup": setup, "entry_day": dt.date(2026, 12, 15), "scan_price": price,
            "return_5d": r5, "benchmark_return_5d": b5, "mae_5d": mae, "recomputed": recomputed}


DAYS = [{"day": "2026-12-12", "picks": 3, "matured": 3, "live": 0},
        {"day": "2026-12-15", "picks": 4, "matured": 3, "live": 0},
        {"day": "2026-12-24", "picks": 4, "matured": 0, "live": 4}]
CLOSES = {"SPY": [("2026-12-12", 600.0), ("2026-12-15", 606.0)], "QQQ": [("2026-12-15", 500.0)]}


class GroupTest(unittest.TestCase):
    def test_groups_in_setup_order_with_losers_and_pending_last(self):
        g = md.group_picks([sighting("AAA", r5=0.10), sighting("BBB", r5=-0.05), sighting("CCC", r5=None, b5=None),
                            sighting("DDD", setup="breakout", r5=0.02, b5=0.03)])
        self.assertEqual([x["id"] for x in g], ["breakout", "pullback"])
        pb = g[1]
        self.assertEqual([p["ticker"] for p in pb["picks"]], ["AAA", "BBB", "CCC"])
        self.assertEqual((pb["count"], pb["matured"], pb["up"], pb["beat_spy"]), (3, 2, 1, 1))
        self.assertAlmostEqual(pb["avg_return_5d"], 2.5)
        self.assertAlmostEqual(pb["avg_vs_spy_5d"], 1.5)
        self.assertIsNone(pb["picks"][2]["dip_5d"])
        self.assertFalse(pb["picks"][2]["matured"])
        self.assertAlmostEqual(g[0]["picks"][0]["vs_spy_5d"], -1.0)

    def test_index_moves_need_the_previous_close(self):
        self.assertEqual(md.index_moves("2026-12-15", CLOSES), [{"ticker": "SPY", "close": 606.0, "chg_pct": 1.0}])


class PageTest(unittest.TestCase):
    def setUp(self):
        md._cache._items.clear()
        self.patches = [
            mock.patch.object(md, "_days", return_value=DAYS),
            mock.patch.object(md, "_closes", return_value=CLOSES),
            mock.patch.object(md, "_condition", return_value={"available": True, "condition": "choppy", "label": "Choppy"}),
            mock.patch("db.setup_observations.fetch_day",
                       return_value=[sighting("AAA", r5=0.10), sighting("BBB", r5=-0.05), sighting("AAA", setup="coiled"),
                                     sighting("CCC", r5=None, b5=None)]),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def test_page_counts_links_and_backfill_flag(self):
        with mock.patch.object(md, "published", side_effect=lambda d, now=None: d <= dt.date(2026, 12, 24)):
            p = md.build_page(dt.date(2026, 12, 15))
        self.assertEqual((p["picks"], p["stocks"], p["matured"], p["beat_spy"], p["trailed_spy"]), (4, 3, 2, 1, 1))
        self.assertTrue(p["backfilled"])
        self.assertEqual(p["live_since"], "2026-12-24")
        self.assertEqual((p["previous_day"], p["next_day"]), ("2026-12-12", "2026-12-24"))
        self.assertEqual(p["indexes"][0]["ticker"], "SPY")
        self.assertNotIn("score", str(p).lower().replace("scan", ""))

    def test_unpublished_or_unknown_day_is_missing(self):
        with mock.patch.object(md, "published", side_effect=lambda d, now=None: d <= dt.date(2026, 12, 15)):
            with self.assertRaises(md.UnknownDay):
                md.build_page(dt.date(2026, 12, 24))
            with self.assertRaises(md.UnknownDay):
                md.build_page(dt.date(2026, 12, 13))
        for bad in ("2026-13-01", "2026-12-5", "x"):
            with self.assertRaises(md.UnknownDay):
                md.parse_day(bad)

    def test_index_newest_first_and_only_published(self):
        with mock.patch.object(md, "published", side_effect=lambda d, now=None: d <= dt.date(2026, 12, 15)):
            ix = md.build_index()
        self.assertEqual([d["day"] for d in ix["days"]], ["2026-12-15", "2026-12-12"])
        self.assertIsNone(ix["live_since"])


class PublishTest(unittest.TestCase):
    def test_a_day_publishes_after_the_close(self):
        day = dt.date(2026, 12, 15)
        before = dt.datetime(2026, 12, 15, 20, 0, tzinfo=dt.timezone.utc)   # 15:00 ET
        after = dt.datetime(2026, 12, 15, 21, 30, tzinfo=dt.timezone.utc)   # 16:30 ET
        self.assertFalse(md.published(day, before))
        self.assertTrue(md.published(day, after))
        self.assertTrue(md.published(day, dt.datetime(2026, 12, 16, 14, 0, tzinfo=dt.timezone.utc)))


if __name__ == "__main__":
    unittest.main()
