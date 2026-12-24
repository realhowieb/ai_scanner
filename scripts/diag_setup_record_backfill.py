"""Read-only: rebuild named-setup sightings from saved market scans since START and print
each setup's record (nothing is written). Run via the Diagnostics workflow."""
from __future__ import annotations

import datetime as dt
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

START = dt.datetime(2026, 9, 14, tzinfo=dt.timezone.utc)


def main() -> int:
    from analytics.setup_backfill import rebuild, score_in_memory
    from analytics.setup_record import summarize

    sightings, stats = rebuild(START)
    print(f"runs={stats['runs']} unreadable={stats['runs_unreadable']} rows={stats['rows']} sightings={len(sightings)}")
    by_month = Counter((s["setup"], s["entry_day"].strftime("%Y-%m")) for s in sightings)
    for k in sorted(by_month):
        print(f"  {k[0]:16s} {k[1]} {by_month[k]}")
    scored = score_in_memory(sightings)
    rec = summarize(scored)
    print(f"\n{'setup':16s} {'picks':>6s} {'matured':>7s} {'hit+4%':>7s} {'avg5d':>7s} {'med5d':>7s} "
          f"{'vsSPY':>7s} {'up%':>6s} {'worst5%':>8s} {'worst':>7s} first..last")
    fmt = lambda v: "    -" if v is None else f"{v:7.2f}"  # noqa: E731
    from analytics.setup_record import _metrics
    for g in rec["setups"]:
        m = _metrics([s for s in scored if s["setup"] == g["id"]])  # unhidden numbers for the report
        print(f"{g['id']:16s} {m['picks']:6d} {m['matured']:7d} {fmt(m['hit_rate'])} {fmt(m['avg_return_5d'])} "
              f"{fmt(m['median_return_5d'])} {fmt(m['avg_vs_spy_5d'])} {fmt(m['up_rate'])} {fmt(m['worst_5pct'])} "
              f"{fmt(m['worst'])} {m['first_day']}..{m['last_day']}")
    allm = _metrics(scored)
    print(f"{'ALL (overlap)':16s} {allm['picks']:6d} {allm['matured']:7d} {fmt(allm['hit_rate'])} "
          f"{fmt(allm['avg_return_5d'])} {fmt(allm['median_return_5d'])} {fmt(allm['avg_vs_spy_5d'])}")
    # Since 2026-11-06 every setup's inputs exist: the fair window for comparing setups.
    fair = [s for s in scored if s["entry_day"] >= dt.date(2026, 11, 6)]
    print("\nSince 2026-11-06 (all inputs saved):")
    for sid in sorted({s["setup"] for s in fair}):
        m = _metrics([s for s in fair if s["setup"] == sid])
        print(f"{sid:16s} {m['picks']:6d} {m['matured']:7d} {fmt(m['hit_rate'])} {fmt(m['avg_return_5d'])} "
              f"{fmt(m['avg_vs_spy_5d'])} {fmt(m['up_rate'])} {fmt(m['worst_5pct'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
