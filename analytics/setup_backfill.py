"""Rebuild named-setup sightings from saved past market scans (scan.setups).

Shared by scripts/diag_setup_record_backfill.py (read-only: computes everything
in memory, prints the per-setup record) and scripts/backfill_setup_observations.py
(writes the sightings, marked recomputed, for the cron to score). Rows of runs
saved before a column existed simply can't match the setups that need it
(IndicatorEvidence since 2026-11-06, Spark10D/EMACross since July).
"""
from __future__ import annotations

import datetime as dt
import json
from typing import Any, Dict, List, Optional, Tuple

from analytics.setup_record import sightings_from_rows


def market_runs_since(start: dt.datetime) -> List[Dict[str, Any]]:
    from db.engine import get_neon_conn
    from ui.market_scans import MARKET_LABEL, MARKET_USER

    conn = get_neon_conn()
    if conn is None:
        return []
    try:
        cur = conn.cursor()
        cur.execute("SELECT id, created_at FROM runs WHERE username = %s AND UPPER(label) = %s "
                    "AND created_at >= %s AND results_json IS NOT NULL ORDER BY created_at ASC",
                    (MARKET_USER, MARKET_LABEL, start))
        rows = cur.fetchall() or []
        cur.close()
    finally:
        conn.close()
    out = []
    for r in rows:
        rid, ts = (r["id"], r["created_at"]) if isinstance(r, dict) else (r[0], r[1])
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=dt.timezone.utc)  # runs.created_at is stored in UTC
        out.append({"id": int(rid), "created_at": ts})
    return out


def rebuild(start: dt.datetime) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """First sighting per (ticker, setup, ET day) across saved runs since `start`."""
    from db.runs import load_run_results

    first: Dict[Tuple[str, str, dt.date], Dict[str, Any]] = {}
    stats = {"runs": 0, "runs_unreadable": 0, "rows": 0}
    for run in market_runs_since(start):
        try:
            raw = load_run_results(run["id"])
            rows = json.loads(raw) if isinstance(raw, str) else (raw or [])
        except Exception:  # noqa: BLE001
            stats["runs_unreadable"] += 1
            continue
        if not isinstance(rows, list):
            stats["runs_unreadable"] += 1
            continue
        stats["runs"] += 1
        stats["rows"] += len(rows)
        for s in sightings_from_rows(rows, run_id=run["id"], created_at=run["created_at"], recomputed=True):
            first.setdefault((s["ticker"], s["setup"], s["entry_day"]), s)
    return list(first.values()), stats


def score_in_memory(sightings: List[Dict[str, Any]], period: str = "200d") -> List[Dict[str, Any]]:
    """Outcomes for sightings from daily bars, with the cron's scoring; nothing is written."""
    from analytics.signal_outcomes import BENCHMARK, complete_session_bars, score_signal
    from data.price_alpaca import download_multi_alpaca

    symbols = sorted({s["ticker"] for s in sightings} | {BENCHMARK})
    bars: Dict[str, Any] = {}
    for i in range(0, len(symbols), 400):
        got = download_multi_alpaca(symbols[i:i + 400], period=period, interval="1d", prepost=False, timeout_s=60.0)
        bars.update({k: complete_session_bars(v) for k, v in (got or {}).items()})
    bench = bars.get(BENCHMARK)
    out = []
    for s in sightings:
        b = bars.get(s["ticker"])
        if b is None:
            b = bars.get(s["ticker"].replace("-", "."))
        o = score_signal(b, s["entry_day"]) if b is not None else None
        r = dict(s)
        if o:
            r.update(o)
            sb = score_signal(bench, s["entry_day"]) if bench is not None else None
            r["benchmark_return_5d"] = sb.get("return_5d") if sb else None
        out.append(r)
    return out
