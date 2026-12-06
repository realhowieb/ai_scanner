"""One-time codes that prove an inbox before an HS Finest account is connected to an existing HSF account.

accounts.hsfinest.com says an email is confirmed, but HSF doesn't take its word for it when the link would
open someone's existing account: HSF emails a 6-digit code to the address itself and connects only once it's
typed in. Same shape as db.sign_in_links: only a hash is stored, a code works once, expires after
TTL_MINUTES, allows MAX_ATTEMPTS wrong tries, and an account gets at most MAX_PER_HOUR codes. A new code
replaces any older unused one for the account.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone
from typing import Optional

from db.engine import get_neon_conn, schema_once

TTL_MINUTES = 15
MAX_PER_HOUR = 3
MAX_ATTEMPTS = 5

OK, WRONG, GONE = "ok", "wrong", "gone"


@schema_once
def _ensure_schema(conn) -> None:
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS hsf_connect_codes (
            id SERIAL PRIMARY KEY,
            username TEXT NOT NULL,
            hsf_user_id TEXT NOT NULL,
            salt TEXT NOT NULL,
            code_hash TEXT NOT NULL,
            expires_at TIMESTAMPTZ NOT NULL,
            attempts INTEGER NOT NULL DEFAULT 0,
            used BOOLEAN NOT NULL DEFAULT FALSE,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
        """
    )
    cur.execute("CREATE INDEX IF NOT EXISTS idx_hcc_user_created ON hsf_connect_codes (username, created_at)")
    conn.commit()
    cur.close()


def _conn():
    conn = get_neon_conn()
    if conn is None:
        raise RuntimeError("Neon DB is not available")
    _ensure_schema(conn)
    return conn


def _hash(salt: str, code: str) -> str:
    return hashlib.sha256(f"{salt}:{code}".encode()).hexdigest()


def _cell(row, i: int):
    return row[i] if isinstance(row, (tuple, list)) else list(row.values())[i]


def create_code(username: str, hsf_user_id: str) -> Optional[str]:
    """A new 6-digit code for connecting this HS Finest user to this account, or None when the account
    already got MAX_PER_HOUR codes this hour."""
    username = (username or "").strip().lower()
    conn = _conn()
    try:
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM hsf_connect_codes WHERE username = %s AND created_at > NOW() - INTERVAL '1 hour'",
                    (username,))
        row = cur.fetchone()
        if row and int(_cell(row, 0) or 0) >= MAX_PER_HOUR:
            cur.close()
            return None
        code = f"{secrets.randbelow(1_000_000):06d}"
        salt = secrets.token_hex(16)
        expires = datetime.now(timezone.utc) + timedelta(minutes=TTL_MINUTES)
        cur.execute("UPDATE hsf_connect_codes SET used = TRUE WHERE username = %s AND used = FALSE", (username,))
        cur.execute("INSERT INTO hsf_connect_codes (username, hsf_user_id, salt, code_hash, expires_at) "
                    "VALUES (%s, %s, %s, %s, %s)", (username, hsf_user_id, salt, _hash(salt, code), expires))
        conn.commit()
        cur.close()
        return code
    finally:
        conn.close()


def check_code(username: str, hsf_user_id: str, code: str) -> str:
    """OK (and the code is used up), WRONG (try again), or GONE (no live code: expired, used, replaced,
    or too many wrong tries). The newest unused code for this account and HS Finest user is the only one
    that counts; the row is locked so two tries can't race past MAX_ATTEMPTS."""
    username = (username or "").strip().lower()
    conn = _conn()
    try:
        cur = conn.cursor()
        cur.execute("SELECT id, salt, code_hash, attempts FROM hsf_connect_codes WHERE username = %s AND hsf_user_id = %s "
                    "AND used = FALSE AND expires_at > NOW() ORDER BY created_at DESC LIMIT 1 FOR UPDATE",
                    (username, hsf_user_id))
        row = cur.fetchone()
        if row is None:
            conn.commit()
            cur.close()
            return GONE
        row_id, salt, code_hash, attempts = (_cell(row, i) for i in range(4))
        if hmac.compare_digest(_hash(str(salt), (code or "").strip()), str(code_hash)):
            cur.execute("UPDATE hsf_connect_codes SET used = TRUE WHERE id = %s", (row_id,))
            result = OK
        else:
            attempts = int(attempts or 0) + 1
            cur.execute("UPDATE hsf_connect_codes SET attempts = %s, used = %s WHERE id = %s",
                        (attempts, attempts >= MAX_ATTEMPTS, row_id))
            result = WRONG if attempts < MAX_ATTEMPTS else GONE
        conn.commit()
        cur.close()
        return result
    finally:
        conn.close()
