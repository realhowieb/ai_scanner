"""Product waitlists ("tell me when it's available"), e.g. TollGuard on hsfinest.com/tollguard.

One row per (email, product). No email is sent on joining; the list is for announcing the
product later. Read it with: SELECT email, created_at FROM hsf_product_waitlist WHERE product = 'tollguard'.
"""
from __future__ import annotations

from typing import Optional

from .engine import get_neon_conn, schema_once

PRODUCTS = ("tollguard",)


@schema_once
def ensure_waitlist_schema(conn) -> None:
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS hsf_product_waitlist (
            id SERIAL PRIMARY KEY,
            email TEXT NOT NULL,
            product TEXT NOT NULL,
            surface TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            UNIQUE (email, product)
        )
        """
    )
    conn.commit()
    cur.close()


def join(email: str, product: str, surface: Optional[str] = None) -> Optional[bool]:
    """Add the address to the product's waitlist. True if new, False if already on it,
    None if the database is unavailable."""
    if product not in PRODUCTS:
        raise ValueError(f"unknown product {product!r}")
    try:
        conn = get_neon_conn()
    except Exception:
        return None
    if conn is None:
        return None
    try:
        ensure_waitlist_schema(conn)
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO hsf_product_waitlist (email, product, surface) VALUES (%s, %s, %s) "
            "ON CONFLICT (email, product) DO NOTHING",
            (email, product, (surface or "")[:40] or None),
        )
        added = cur.rowcount == 1
        conn.commit()
        cur.close()
        return added
    except Exception:
        return None
    finally:
        conn.close()
