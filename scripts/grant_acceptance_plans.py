#!/usr/bin/env python3
"""Give the Live acceptance test accounts the plans the checks expect (run through Diagnostics).

The accounts are found by the ACC_<ROLE>_EMAIL repository secrets, never by a written address:
FREE -> Starter (basic, any new-account free Pro trial ended), PRO and PRO2 -> pro,
PREMIUM -> premium, ADMIN -> admin. Only these five rows change; nothing is deleted.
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

PLANS = {"FREE": "basic", "PRO": "pro", "PRO2": "pro", "PREMIUM": "premium", "ADMIN": "admin"}


def main() -> int:
    conn = get_neon_conn()
    if conn is None:
        print("no database connection")
        return 1
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    problems = 0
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
