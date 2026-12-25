"""Part D: setup record by market condition; sector strength (context only)."""
from __future__ import annotations

import datetime as dt

from analytics.setup_record import summarize
from api.sector_strength import compute


def rows(n, day, ret):
    return [{"setup": "coiled", "entry_day": day, "return_5d": ret, "benchmark_return_5d": 0.0,
             "mfe_5d": 0.05, "mae_5d": -0.01} for _ in range(n)]


def test_by_condition_split_and_thin_cells_hidden():
    d1, d2 = dt.date(2026, 12, 1), dt.date(2026, 12, 2)
    data = rows(40, d1, 0.02) + rows(5, d2, -0.03)
    cond = {d1: "trending_up", d2: "risk_off"}
    g = next(x for x in summarize(data, lambda d: cond.get(d))["setups"] if x["id"] == "coiled")
    by = {c["condition"]: c for c in g["by_condition"]}
    assert by["trending_up"]["matured"] == 40 and by["trending_up"]["avg_vs_spy_5d"] == 2.0
    assert by["risk_off"]["matured"] == 5 and by["risk_off"]["avg_vs_spy_5d"] is None
    assert by["choppy"]["matured"] == 0
    assert "by_condition" not in next(x for x in summarize(data)["setups"] if x["id"] == "coiled")


def test_sector_strength_ranks_vs_spy():
    def series(start, end):
        return [(f"2026-11-{i + 1:02d}", start + (end - start) * i / 20) for i in range(21)]
    out = compute({"SPY": series(100, 102), "XLK": series(100, 106), "XLU": series(100, 99)})
    assert out["available"] and out["count"] == 2 and out["spy_return_20d"] == 2.0
    xlk, xlu = out["sectors"]
    assert (xlk["etf"], xlk["rank"], xlk["vs_spy_20d"]) == ("XLK", 1, 4.0)
    assert (xlu["etf"], xlu["rank"], xlu["vs_spy_20d"]) == ("XLU", 2, -3.0)
    assert compute({})["available"] is False
