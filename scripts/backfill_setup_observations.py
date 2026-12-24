"""WRITES: store named-setup sightings rebuilt from saved market scans since START in
setup_observations (recomputed = true; first sighting per stock/setup/day, existing rows
kept). The cron then scores them. Run once via the Diagnostics workflow on Howard's go."""
from __future__ import annotations

import datetime as dt
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

START = dt.datetime(2026, 9, 14, tzinfo=dt.timezone.utc)


def main() -> int:
    from analytics.setup_backfill import rebuild
    from analytics.setup_record import score_pending
    from db.setup_observations import insert_sightings

    sightings, stats = rebuild(START)
    n = insert_sightings(sightings)
    print(f"runs={stats['runs']} sightings={len(sightings)} insert_attempts={n}")
    total = 0
    for _ in range(40):  # score in bounded batches (1,500 per call)
        got = score_pending()
        total += got
        if not got:
            break
    print(f"scored={total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
