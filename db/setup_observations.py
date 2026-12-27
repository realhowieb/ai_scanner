"""Named-setup sightings (scan.setups) and their settled forward outcomes.

One row per (ticker, setup, ET entry day, rules version): the first scan of the
day that saw the stock match the setup. Separate from signal_outcomes on
purpose, so the per-setup track record never changes the Scanner track record,
ML datasets or forward cohorts that read that table.

Outcome columns use the same scoring as signal_outcomes
(analytics.signal_outcomes.score_signal): close of the entry day to the close
1/3/5 sessions later, plus 5-day best/worst (MFE/MAE) and SPY over the same days.
`recomputed` marks rows rebuilt from saved past scans rather than tagged live.
"""
from __future__ import annotations

import datetime as dt
from typing import Any, Dict, Iterable, List, Optional

from db.engine import get_neon_conn, schema_once

COLUMNS = ("id", "ticker", "setup", "entry_day", "first_seen_at", "run_id", "scan_price", "rules_version",
           "recomputed", "return_1d", "return_3d", "return_5d", "mfe_5d", "mae_5d",
           "benchmark_return_5d", "outcome_computed_at")


@schema_once
def _ensure_schema(conn) -> None:
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS setup_observations (
            id BIGSERIAL PRIMARY KEY,
            ticker TEXT NOT NULL,
            setup TEXT NOT NULL,
            entry_day DATE NOT NULL,
            first_seen_at TIMESTAMPTZ NOT NULL,
            run_id BIGINT,
            scan_price DOUBLE PRECISION,
            rules_version TEXT NOT NULL,
            recomputed BOOLEAN NOT NULL DEFAULT FALSE,
            return_1d DOUBLE PRECISION,
            return_3d DOUBLE PRECISION,
            return_5d DOUBLE PRECISION,
            mfe_5d DOUBLE PRECISION,
            mae_5d DOUBLE PRECISION,
            benchmark_return_5d DOUBLE PRECISION,
            outcome_computed_at TIMESTAMPTZ,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            UNIQUE (ticker, setup, entry_day, rules_version)
        )
        """
    )
    cur.execute("CREATE INDEX IF NOT EXISTS idx_setup_obs_pending "
                "ON setup_observations (outcome_computed_at, entry_day)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_setup_obs_setup_day ON setup_observations (setup, entry_day)")
    conn.commit()
    cur.close()


def _row(r: Any, cols: Iterable[str]) -> Dict[str, Any]:
    return dict(r) if isinstance(r, dict) else dict(zip(cols, r))


def insert_sightings(rows: List[Dict[str, Any]]) -> int:
    """Insert sightings; an existing (ticker, setup, day, version) keeps its first sighting.
    Returns rows attempted (0 when the database is unavailable)."""
    if not rows:
        return 0
    conn = get_neon_conn()
    if conn is None:
        return 0
    try:
        _ensure_schema(conn)
        cur = conn.cursor()
        for r in rows:
            cur.execute(
                """
                INSERT INTO setup_observations
                    (ticker, setup, entry_day, first_seen_at, run_id, scan_price, rules_version, recomputed)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (ticker, setup, entry_day, rules_version) DO NOTHING
                """,
                (str(r["ticker"]).upper(), r["setup"], r["entry_day"], r["first_seen_at"], r.get("run_id"),
                 r.get("scan_price"), r["rules_version"], bool(r.get("recomputed"))),
            )
        conn.commit()
        cur.close()
        return len(rows)
    finally:
        conn.close()


def list_pending(min_age_days: int = 8, limit: int = 1500) -> List[Dict[str, Any]]:
    """Sightings old enough for a complete 5-day window and not scored yet."""
    conn = get_neon_conn()
    if conn is None:
        return []
    try:
        _ensure_schema(conn)
        cur = conn.cursor()
        cur.execute(
            "SELECT id, ticker, entry_day FROM setup_observations "
            "WHERE outcome_computed_at IS NULL AND entry_day < CURRENT_DATE - %s "
            "ORDER BY entry_day ASC LIMIT %s",
            (int(min_age_days), int(limit)),
        )
        rows = [_row(r, ("id", "ticker", "entry_day")) for r in cur.fetchall() or []]
        cur.close()
        return rows
    finally:
        conn.close()


def save_outcome(obs_id: int, outcome: Dict[str, Optional[float]], benchmark_5d: Optional[float]) -> bool:
    conn = get_neon_conn()
    if conn is None:
        return False
    try:
        cur = conn.cursor()
        cur.execute(
            "UPDATE setup_observations SET return_1d=%s, return_3d=%s, return_5d=%s, mfe_5d=%s, mae_5d=%s, "
            "benchmark_return_5d=%s, outcome_computed_at=NOW() WHERE id=%s",
            (outcome.get("return_1d"), outcome.get("return_3d"), outcome.get("return_5d"),
             outcome.get("mfe_5d"), outcome.get("mae_5d"), benchmark_5d, int(obs_id)),
        )
        conn.commit()
        cur.close()
        return True
    finally:
        conn.close()


def fetch_all(rules_version: str, since: Optional[dt.date] = None) -> List[Dict[str, Any]]:
    """Every sighting of one rules version (matured or not), oldest first."""
    conn = get_neon_conn()
    if conn is None:
        return []
    try:
        _ensure_schema(conn)
        cur = conn.cursor()
        cols = [c for c in COLUMNS]
        sql = f"SELECT {', '.join(cols)} FROM setup_observations WHERE rules_version = %s"  # nosec B608 - fixed columns
        args: List[Any] = [rules_version]
        if since is not None:
            sql += " AND entry_day >= %s"
            args.append(since)
        cur.execute(sql + " ORDER BY entry_day ASC, id ASC", tuple(args))
        rows = [_row(r, cols) for r in cur.fetchall() or []]
        cur.close()
        return rows
    finally:
        conn.close()


def fetch_ticker(rules_version: str, ticker: str, limit: int = 40) -> List[Dict[str, Any]]:
    """One stock's sightings of one rules version, newest first (public ticker page)."""
    conn = get_neon_conn()
    if conn is None:
        return []
    try:
        _ensure_schema(conn)
        cur = conn.cursor()
        cols = [c for c in COLUMNS]
        cur.execute(
            f"SELECT {', '.join(cols)} FROM setup_observations "  # nosec B608 - fixed columns
            "WHERE rules_version = %s AND ticker = %s ORDER BY entry_day DESC, id DESC LIMIT %s",
            (rules_version, str(ticker).upper(), int(limit)),
        )
        rows = [_row(r, cols) for r in cur.fetchall() or []]
        cur.close()
        return rows
    finally:
        conn.close()


def ticker_counts(rules_version: str) -> List[Dict[str, Any]]:
    """Every stock with at least one sighting: {ticker, picks, last_day}, most picks first."""
    conn = get_neon_conn()
    if conn is None:
        return []
    try:
        _ensure_schema(conn)
        cur = conn.cursor()
        cur.execute(
            "SELECT ticker, COUNT(*) AS picks, MAX(entry_day) AS last_day FROM setup_observations "
            "WHERE rules_version = %s GROUP BY ticker ORDER BY COUNT(*) DESC, ticker ASC",
            (rules_version,),
        )
        rows = [_row(r, ("ticker", "picks", "last_day")) for r in cur.fetchall() or []]
        cur.close()
        return rows
    finally:
        conn.close()


def fetch_day(rules_version: str, day: dt.date) -> List[Dict[str, Any]]:
    """Every sighting of one rules version on one ET day (public market-day page)."""
    conn = get_neon_conn()
    if conn is None:
        return []
    try:
        _ensure_schema(conn)
        cur = conn.cursor()
        cols = [c for c in COLUMNS]
        cur.execute(
            f"SELECT {', '.join(cols)} FROM setup_observations "  # nosec B608 - fixed columns
            "WHERE rules_version = %s AND entry_day = %s ORDER BY setup ASC, ticker ASC",
            (rules_version, day),
        )
        rows = [_row(r, cols) for r in cur.fetchall() or []]
        cur.close()
        return rows
    finally:
        conn.close()


def fetch_range(rules_version: str, start: dt.date, end: dt.date) -> List[Dict[str, Any]]:
    """Every sighting of one rules version from start to end (ET days, inclusive): the
    Friday setup record post (services/social_posts.compose_record)."""
    conn = get_neon_conn()
    if conn is None:
        return []
    try:
        _ensure_schema(conn)
        cur = conn.cursor()
        cols = [c for c in COLUMNS]
        cur.execute(
            f"SELECT {', '.join(cols)} FROM setup_observations "  # nosec B608 - fixed columns
            "WHERE rules_version = %s AND entry_day BETWEEN %s AND %s ORDER BY entry_day ASC, setup ASC, ticker ASC",
            (rules_version, start, end),
        )
        rows = [_row(r, cols) for r in cur.fetchall() or []]
        cur.close()
        return rows
    finally:
        conn.close()


def day_counts(rules_version: str) -> List[Dict[str, Any]]:
    """Every ET day with a sighting: {day, picks, matured, live}, oldest first. live counts
    sightings tagged by the scan itself (recomputed = false), not by the backfill."""
    conn = get_neon_conn()
    if conn is None:
        return []
    try:
        _ensure_schema(conn)
        cur = conn.cursor()
        cur.execute(
            "SELECT entry_day AS day, COUNT(*) AS picks, COUNT(return_5d) AS matured, "
            "COUNT(*) FILTER (WHERE NOT recomputed) AS live FROM setup_observations "
            "WHERE rules_version = %s GROUP BY entry_day ORDER BY entry_day ASC",
            (rules_version,),
        )
        rows = [_row(r, ("day", "picks", "matured", "live")) for r in cur.fetchall() or []]
        cur.close()
        return rows
    finally:
        conn.close()
