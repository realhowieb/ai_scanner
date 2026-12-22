"""Read-only: which signal-days of a frozen dataset are pending at 5d, by entry day and stage (counts only)."""
from __future__ import annotations

import datetime as dt
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from analytics import ml_readiness as MR
    from analytics import research_dataset as rd
    from scripts.ml_v4_train import load_audit_rows

    loaded = load_audit_rows("hsf-ml-2026-12-22-v1")
    rows = loaded["audit_rows"]
    frozen = loaded["frozen_at"]
    raw = {int(r["id"]): r for r in loaded["raw_rows"]}
    pend = [r for r in rows if r.maturity.get("5d") not in (rd.MATURED, rd.UNAVAILABLE, rd.INVALID)]
    now = dt.datetime.now(dt.timezone.utc)
    out = {"frozen_at": str(frozen), "signal_days": len(rows), "pending": len(pend),
           "by_state": dict(Counter(str(r.maturity.get("5d")) for r in pend)),
           "by_entry_day": dict(Counter(r.entry_day.isoformat() for r in pend)),
           "by_window_end": dict(Counter(r.window_end[5].isoformat() for r in pend)),
           "stage_at_freeze": dict(Counter(MR.maturation_stage(raw[r.observation_id], frozen)["category"] for r in pend)),
           "has_outcome_now_live": None}
    from db.research_datasets import fetch_opportunity_rows
    ids = [r.observation_id for r in pend]
    if ids:
        live = fetch_opportunity_rows(dt.datetime(2026, 9, 14, tzinfo=dt.timezone.utc), now, ids=ids)
        out["has_outcome_now_live"] = sum(1 for r in live if r.get("outcome_computed_at") is not None)
        out["outcome_written_after_freeze"] = sum(1 for r in live if r.get("outcome_computed_at") and rd.to_dt(r["outcome_computed_at"]) > frozen)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
