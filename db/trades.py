"""Persistence for the user trade journal ("I took this trade").

Plain cursor + commit + close pattern like the rest of db/. Trades are logged
from a scan result / trade plan, optionally closed later with an exit price;
open positions get live P&L in the UI at render time.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from db.engine import get_neon_conn, schema_once


@schema_once
def _ensure_schema(conn) -> None:
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS user_trades (
            id BIGSERIAL PRIMARY KEY,
            user_id TEXT NOT NULL,
            ticker TEXT NOT NULL,
            entry_price DOUBLE PRECISION NOT NULL,
            shares INTEGER NOT NULL DEFAULT 0,
            source TEXT,
            entered_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            exit_price DOUBLE PRECISION,
            closed_at TIMESTAMPTZ
        )
        """
    )
    cur.execute(
        "CREATE INDEX IF NOT EXISTS idx_user_trades_user ON user_trades (user_id, entered_at DESC)"
    )
    # Paper-trading + provenance columns (added over time; all nullable so
    # existing manual trades are untouched).
    for col, ddl in (
        ("alpaca_order_id", "TEXT"),
        ("stop_price", "DOUBLE PRECISION"),
        ("target_price", "DOUBLE PRECISION"),
        ("breakout_score", "DOUBLE PRECISION"),
        ("ai_confidence", "DOUBLE PRECISION"),
        ("hsf_score", "DOUBLE PRECISION"),
    ):
        cur.execute(f"ALTER TABLE user_trades ADD COLUMN IF NOT EXISTS {col} {ddl}")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_user_trades_paper_order ON user_trades (user_id, alpaca_order_id)")
    conn.commit()
    cur.close()


def _get_conn():
    conn = get_neon_conn()
    if conn is None:
        raise RuntimeError("Neon is not available.")
    _ensure_schema(conn)
    return conn


def log_trade(
    user_id: str,
    ticker: str,
    entry_price: float,
    shares: int,
    source: str = "scan",
    *,
    alpaca_order_id: Optional[str] = None,
    stop_price: Optional[float] = None,
    target_price: Optional[float] = None,
    breakout_score: Optional[float] = None,
    ai_confidence: Optional[float] = None,
    hsf_score: Optional[float] = None,
) -> None:
    """Record a trade. The keyword fields carry paper-order + provenance data
    (Alpaca order id, plan stop/target, and the scanner score / AI confidence at
    entry); all optional so manual logging is unchanged."""
    def _f(v):
        try:
            return None if v is None else float(v)
        except (TypeError, ValueError):
            return None

    conn = _get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO user_trades
            (user_id, ticker, entry_price, shares, source,
             alpaca_order_id, stop_price, target_price, breakout_score, ai_confidence, hsf_score)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            user_id, (ticker or "").upper(), float(entry_price), int(shares), source,
            (str(alpaca_order_id) if alpaca_order_id else None),
            _f(stop_price), _f(target_price), _f(breakout_score), _f(ai_confidence), _f(hsf_score),
        ),
    )
    conn.commit()
    cur.close()


def reconcile_paper_fill(user_id: str, order_id: str, ticker: str, price: float, shares: int, context: dict) -> None:
    """Import/update one actual fill atomically, including retries on other servers.

    A transaction lock avoids imposing a unique index on older journals that may
    already contain duplicate paper rows. Manual trades and closed flags are kept.
    """
    conn = _get_conn()
    try:
        cur = conn.cursor()
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (f"paper-fill:{user_id}:{order_id}",))
        cur.execute("SELECT id FROM user_trades WHERE user_id = %s AND alpaca_order_id = %s ORDER BY id LIMIT 1 FOR UPDATE",
                    (user_id, order_id))
        existing = cur.fetchone()
        if existing:
            trade_id = existing["id"] if isinstance(existing, dict) else existing[0]
            cur.execute("UPDATE user_trades SET entry_price = %s, shares = %s WHERE id = %s AND user_id = %s AND shares <= %s",
                        (price, shares, trade_id, user_id, shares))
        else:
            cur.execute("""INSERT INTO user_trades
                (user_id,ticker,entry_price,shares,source,alpaca_order_id,stop_price,target_price,breakout_score,ai_confidence)
                VALUES (%s,%s,%s,%s,'paper',%s,%s,%s,%s,%s)""",
                        (user_id, ticker, price, shares, order_id, context.get("stop_price"), context.get("target_price"),
                         context.get("breakout_score"), context.get("ai_confidence")))
        conn.commit()
        cur.close()
    finally:
        conn.close()


def _row_to_trade(r: Any) -> Dict[str, Any]:
    if isinstance(r, dict):
        return dict(r)
    return {
        "id": r[0],
        "ticker": r[1],
        "entry_price": r[2],
        "shares": r[3],
        "source": r[4],
        "entered_at": r[5],
        "exit_price": r[6],
        "closed_at": r[7],
        "stop_price": r[8] if len(r) > 8 else None,
    }


def list_trades(user_id: str, limit: int = 50, offset: int = 0) -> List[Dict[str, Any]]:
    """User's trades, open first then most recent."""
    conn = _get_conn()
    cur = conn.cursor()
    try:
        cur.execute(
            """
            SELECT id, ticker, entry_price, shares, source, entered_at, exit_price, closed_at, stop_price
            FROM user_trades
            WHERE user_id = %s
            ORDER BY (closed_at IS NOT NULL), entered_at DESC, id DESC
            LIMIT %s OFFSET %s
            """,
            (user_id, int(limit), int(offset)),
        )
        return [_row_to_trade(r) for r in cur.fetchall()]
    finally:
        cur.close()
        conn.close()


def get_trade(user_id: str, trade_id: int) -> Optional[Dict[str, Any]]:
    """Look up an owned trade directly, independent of journal page limits."""
    conn = _get_conn()
    cur = conn.cursor()
    try:
        cur.execute("""SELECT id, ticker, entry_price, shares, source, entered_at, exit_price, closed_at, stop_price
            FROM user_trades WHERE user_id = %s AND id = %s""", (user_id, int(trade_id)))
        row = cur.fetchone()
        return None if row is None else _row_to_trade(row)
    finally:
        cur.close()
        conn.close()


def close_trade(trade_id: int, user_id: str, exit_price: float) -> None:
    conn = _get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        UPDATE user_trades SET exit_price = %s, closed_at = NOW()
        WHERE id = %s AND user_id = %s AND closed_at IS NULL
        """,
        (float(exit_price), int(trade_id), user_id),
    )
    conn.commit()
    cur.close()


def set_stop(trade_id: int, user_id: str, stop_price: Optional[float]) -> None:
    """Set (or clear, with None) the stop on an owned open trade."""
    conn = _get_conn()
    cur = conn.cursor()
    cur.execute(
        "UPDATE user_trades SET stop_price = %s WHERE id = %s AND user_id = %s AND closed_at IS NULL",
        (None if stop_price is None else float(stop_price), int(trade_id), user_id),
    )
    conn.commit()
    cur.close()


def delete_trade(trade_id: int, user_id: str) -> None:
    conn = _get_conn()
    cur = conn.cursor()
    cur.execute(
        "DELETE FROM user_trades WHERE id = %s AND user_id = %s", (int(trade_id), user_id)
    )
    conn.commit()
    cur.close()


def closed_trades(user_id: str, limit: int = 2000) -> List[Dict[str, Any]]:
    """Closed trades oldest close first, with the score recorded at entry (journal insights)."""
    conn = _get_conn()
    cur = conn.cursor()
    try:
        cur.execute(
            """
            SELECT id, ticker, entry_price, shares, source, entered_at, exit_price, closed_at,
                   breakout_score, hsf_score
            FROM user_trades
            WHERE user_id = %s AND closed_at IS NOT NULL AND exit_price IS NOT NULL
            ORDER BY closed_at, id
            LIMIT %s
            """,
            (user_id, int(limit)),
        )
        keys = ("id", "ticker", "entry_price", "shares", "source", "entered_at", "exit_price", "closed_at",
                "breakout_score", "hsf_score")
        return [dict(r) if isinstance(r, dict) else dict(zip(keys, r)) for r in cur.fetchall()]
    finally:
        cur.close()
        conn.close()


def journal_stats(user_id: str) -> Optional[Dict[str, Any]]:
    """Closed-trade summary: {closed, wins, avg_return_pct}."""
    conn = _get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT COUNT(*),
               COUNT(*) FILTER (WHERE exit_price > entry_price),
               AVG((exit_price - entry_price) / NULLIF(entry_price, 0) * 100.0)
        FROM user_trades
        WHERE user_id = %s AND closed_at IS NOT NULL
        """,
        (user_id,),
    )
    row = cur.fetchone()
    cur.close()
    if not row:
        return None
    vals = list(row.values()) if isinstance(row, dict) else list(row)
    closed = int(vals[0] or 0)
    if closed == 0:
        return None
    return {
        "closed": closed,
        "wins": int(vals[1] or 0),
        "avg_return_pct": float(vals[2]) if vals[2] is not None else None,
    }
