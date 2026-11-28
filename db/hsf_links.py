"""Links between HSF accounts and HS Finest accounts (accounts.hsfinest.com).

`users.hsf_user_id` holds the HS Finest (Supabase Auth) user id of the person who signed in
with "Sign in with HS Finest". One HS Finest account links to at most one HSF account.
"""
from __future__ import annotations

from typing import Optional

from db.engine import get_neon_conn, schema_once


@schema_once
def ensure_hsf_link_schema(conn) -> None:
    cur = conn.cursor()
    cur.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS hsf_user_id TEXT")
    cur.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS email_verified BOOLEAN DEFAULT FALSE")  # as db.email_verification
    cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS users_hsf_user_id ON users (hsf_user_id) WHERE hsf_user_id IS NOT NULL")
    conn.commit()
    cur.close()


def _conn():
    conn = get_neon_conn()
    if conn is None:
        raise RuntimeError("Neon DB is not available")
    ensure_hsf_link_schema(conn)
    return conn


def _first(cur) -> Optional[str]:
    row = cur.fetchone()
    if row is None:
        return None
    value = row[0] if isinstance(row, (tuple, list)) else next(iter(row.values()))
    return str(value) if value is not None else None


def username_for(hsf_user_id: str) -> Optional[str]:
    """The HSF account linked to this HS Finest user, or None."""
    conn = _conn()
    try:
        cur = conn.cursor()
        cur.execute("SELECT username FROM users WHERE hsf_user_id = %s LIMIT 1", (hsf_user_id,))
        name = _first(cur)
        cur.close()
        return name.strip().lower() if name else None
    finally:
        conn.close()


def linked_id(username: str) -> Optional[str]:
    """The HS Finest user id already linked to this HSF account, or None."""
    conn = _conn()
    try:
        cur = conn.cursor()
        cur.execute("SELECT hsf_user_id FROM users WHERE lower(username) = %s LIMIT 1", ((username or "").strip().lower(),))
        value = _first(cur)
        cur.close()
        return value
    finally:
        conn.close()


def link(username: str, hsf_user_id: str) -> bool:
    """Link an HSF account that isn't linked yet. False if it's already linked (to anyone)."""
    conn = _conn()
    try:
        cur = conn.cursor()
        cur.execute("UPDATE users SET hsf_user_id = %s WHERE lower(username) = %s AND hsf_user_id IS NULL",
                    (hsf_user_id, (username or "").strip().lower()))
        changed = cur.rowcount == 1
        conn.commit()
        cur.close()
        return changed
    finally:
        conn.close()


def mark_email_verified(username: str) -> None:
    """HS Finest confirmed the address, so HSF doesn't ask again."""
    conn = _conn()
    try:
        cur = conn.cursor()
        cur.execute("UPDATE users SET email_verified = TRUE WHERE lower(username) = %s", ((username or "").strip().lower(),))
        conn.commit()
        cur.close()
    finally:
        conn.close()
