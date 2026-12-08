#!/usr/bin/env python3
"""Give the Live acceptance test accounts the plans the checks expect (run through Diagnostics).

The accounts are found by the ACC_<ROLE>_EMAIL repository secrets, never by a written address:
FREE -> Starter (basic, any new-account free Pro trial ended), PRO and PRO2 -> pro,
PREMIUM -> premium, ADMIN -> admin. Only these five rows change; nothing is deleted.
An account not linked to its HS Finest account yet is linked here: the script signs in to HS Finest
with ACC_<ROLE>_PASSWORD and links the HS Finest user only when its email is the same and confirmed
(what the app's emailed 6-digit code would otherwise prove; these are our own test inboxes).
The log names roles only (the workflow's logs are public): found, linked to HS Finest,
plan before -> after.

    ACC_FREE_EMAIL=... ACC_PRO_EMAIL=... python scripts/grant_acceptance_plans.py
"""
from __future__ import annotations

import datetime as dt
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from db.engine import get_neon_conn  # noqa: E402
from db.hsf_links import ensure_hsf_link_schema  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hsf_signin  # noqa: E402

PLANS = {"FREE": "basic", "PRO": "pro", "PRO2": "pro", "PREMIUM": "premium", "ADMIN": "admin"}


def link(cur, role: str, email: str) -> bool:
    password = os.environ.get(f"ACC_{role}_PASSWORD") or ""
    if not password:
        print(f"{role:8} not linked and no ACC_{role}_PASSWORD to link it")
        return False
    try:
        user = hsf_signin.hs_finest_user(email, password)
    except hsf_signin.HsfSignInFailed as e:
        print(f"{role:8} HS Finest sign-in failed: {e}")
        return False
    uid, same = str(user.get("id") or ""), str(user.get("email") or "").strip().lower() == email
    if not uid or not same or not user.get("email_confirmed_at"):
        print(f"{role:8} HS Finest account not linkable (id={bool(uid)}, same email={same}, "
              f"confirmed={bool(user.get('email_confirmed_at'))})")
        return False
    cur.execute("SELECT 1 FROM users WHERE hsf_user_id = %s", (uid,))
    if cur.fetchone():
        print(f"{role:8} that HS Finest account is already linked to another HSF account")
        return False
    cur.execute("UPDATE users SET hsf_user_id = %s, email_verified = TRUE WHERE lower(username) = %s AND hsf_user_id IS NULL",
                (uid, email))
    print(f"{role:8} linked to its HS Finest account")
    return cur.rowcount == 1


def main() -> int:
    conn = get_neon_conn()
    if conn is None:
        print("no database connection")
        return 1
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    problems = 0
    ensure_hsf_link_schema(conn)
    cur = conn.cursor()
    for role, plan in PLANS.items():
        email = (os.environ.get(f"ACC_{role}_EMAIL") or "").strip().lower()
        if not email:
            print(f"{role:8} no ACC_{role}_EMAIL secret: skipped")
            problems += 1
            continue
        cur.execute("SELECT tier, is_admin, is_active, hsf_user_id IS NOT NULL FROM users WHERE lower(username) = %s",
                    (email,))
        row = cur.fetchone()
        if row is None:
            print(f"{role:8} no HSF account with that email (sign in to the app once with HS Finest first)")
            problems += 1
            continue
        tier, is_admin, active, linked = (row if isinstance(row, (tuple, list)) else tuple(row.values()))
        cur.execute("UPDATE users SET tier = %s, is_admin = %s, is_active = TRUE WHERE lower(username) = %s",
                    (plan, plan == "admin", email))
        ended = 0
        if plan == "basic":
            # A new account gets a free Pro trial, which would make Starter read as Pro.
            cur.execute("UPDATE hsf_plan_grants SET until_at = %s, reason = 'acceptance: Starter', updated_at = %s "
                        "WHERE user_id = %s AND tier = 'pro'", (now, now, email))
            ended = cur.rowcount
        if not linked:
            linked = link(cur, role, email)
        conn.commit()
        print(f"{role:8} found, linked to HS Finest={bool(linked)}, active={bool(active)}, "
              f"plan {tier}{' (admin)' if is_admin else ''} -> {plan}{', Pro trial ended' if ended else ''}")
        if not linked:
            problems += 1
    cur.close()
    conn.close()
    print("done" if not problems else f"done, {problems} account(s) need a look")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
