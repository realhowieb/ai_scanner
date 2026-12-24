"""WRITES: store named-setup sightings rebuilt from saved market scans since START in
setup_observations (recomputed = true; first sighting per stock/setup/day, existing rows
kept), then score every unscored row whose 5-day window has closed, with the same scoring
as the cron (bars long enough to reach the oldest rows). Run via Diagnostics on Howard's go."""
from __future__ import annotations

import datetime as dt
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

START = dt.datetime(2026, 9, 14, tzinfo=dt.timezone.utc)


def main() -> int:
    from analytics.setup_backfill import rebuild, score_in_memory
    from db.setup_observations import fetch_all, insert_sightings, save_outcome
    from scan.setups import RULES_VERSION

    sightings, stats = rebuild(START)
    n = insert_sightings(sightings)
    print(f"runs={stats['runs']} sightings={len(sightings)} insert_attempts={n}")
    cutoff = dt.date.today() - dt.timedelta(days=8)
    todo = [r for r in fetch_all(RULES_VERSION) if r.get("outcome_computed_at") is None and r["entry_day"] < cutoff]
    scored = score_in_memory(todo, period="200d")
    saved = 0
    for r in scored:
        if r.get("return_5d") is None:
            continue  # no bars or window still open: left for the cron
        out = {k: r.get(k) for k in ("return_1d", "return_3d", "return_5d", "mfe_5d", "mae_5d")}
        if save_outcome(int(r["id"]), out, r.get("benchmark_return_5d")):
            saved += 1
    print(f"to_score={len(todo)} scored={saved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
