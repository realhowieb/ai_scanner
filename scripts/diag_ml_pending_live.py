"""Read-only: live 5d maturity states of Sep 14-Dec 14 signal-days (counts only, no labels)."""
from __future__ import annotations

import datetime as dt
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from analytics import ml_v3_audit as A
    from analytics import research_dataset as rd
    from db.research_datasets import fetch_opportunity_rows, fetch_scan_records

    lo = dt.datetime(2026, 9, 14, tzinfo=dt.timezone.utc)
    hi = dt.datetime(2026, 12, 15, tzinfo=dt.timezone.utc)
    raw = fetch_opportunity_rows(lo, hi)
    scans = fetch_scan_records({r["ticker"] for r in raw}, lo - rd.MAX_SCAN_LAG - dt.timedelta(hours=1), hi)
    rows = A.build_audit_rows(rd.build_records(raw, scans), raw, unit="signal_day")
    st = Counter(str(r.maturity.get("5d")) for r in rows)
    pend = [r for r in rows if r.maturity.get("5d") == rd.PENDING]
    print(json.dumps({"signal_days": len(rows), "states": dict(st),
                      "pending_by_entry_day": dict(Counter(r.entry_day.isoformat() for r in pend))}, indent=1))


if __name__ == "__main__":
    main()
