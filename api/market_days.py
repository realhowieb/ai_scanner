"""Public daily market pages (/market/{YYYY-MM-DD} on the website) and their index.

The live Market Brief is built from the moment's quotes and isn't saved day by day, so
each archived day is built from what HSF already keeps for every trading day:

  * every stock a named setup (scan.setups) flagged that day (setup_observations), grouped
    by setup, with its price at that scan and the next 5 trading days: the move, the move
    vs SPY and the deepest dip, losers listed next to winners;
  * the market condition going into the day (analytics.market_condition, from the close
    BEFORE the day, as a scan that day knew it) and how SPY, QQQ and IWM closed.

Days before the setups went live were found by running the same rules over that day's
saved scan (recomputed = true). The page says so; those picks were never shown live.

A day is published once its session is over (PUBLISH_AFTER ET), so today's setups stay in
the app while the market is open. The HSF Score is never returned. Read-only; cached.
"""
from __future__ import annotations

import datetime as dt
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from api.today import TTLCache
from utils.swallowed import swallowed

PAGE_TTL_S = 1800
INDEX_TTL_S = 1800
PUBLISH_AFTER = dt.time(16, 15)  # ET: the day's page appears once the session has closed
INDEXES = ("SPY", "QQQ", "IWM")
DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_cache = TTLCache(128, name="market_days")


class UnknownDay(Exception):
    pass


def _num(v: Any) -> Optional[float]:
    try:
        if v is None or isinstance(v, bool):
            return None
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _pct(v: Optional[float]) -> Optional[float]:
    return None if v is None else round(v * 100, 2)


def _iso(d: Any) -> Optional[str]:
    if d is None:
        return None
    return d.isoformat()[:10] if hasattr(d, "isoformat") else str(d)[:10]


def _et():
    from analytics import market_calendar as mc

    return mc.ET


def parse_day(raw: str) -> dt.date:
    if not DAY_RE.match(str(raw or "")):
        raise UnknownDay(raw)
    try:
        return dt.date.fromisoformat(raw)
    except ValueError:
        raise UnknownDay(raw) from None


def published(day: dt.date, now: Optional[dt.datetime] = None) -> bool:
    now = (now or dt.datetime.now(dt.timezone.utc)).astimezone(_et())
    return day < now.date() or (day == now.date() and now.time() >= PUBLISH_AFTER)


# ---- shared: the days, index closes, conditions ------------------------------------------------
def _days() -> List[Dict[str, Any]]:
    """Every day with a sighting (published or not), oldest first."""
    from db.setup_observations import day_counts
    from scan.setups import RULES_VERSION

    def load() -> List[Dict[str, Any]]:
        return [{"day": _iso(r["day"]), "picks": int(r["picks"]), "matured": int(r["matured"]),
                 "live": int(r["live"])} for r in day_counts(RULES_VERSION) or []]

    return _cache.get("days", load, ttl_s=INDEX_TTL_S, stale_s=6 * 3600)


def _closes() -> Dict[str, List[Tuple[str, float]]]:
    try:
        from api.watchlist_perf import _closes as closes

        return closes(list(INDEXES)) or {}
    except Exception as e:  # noqa: BLE001
        swallowed("api.market_days._closes", e)
        return {}


def index_moves(day: str, closes: Dict[str, Sequence[Tuple[str, float]]]) -> List[Dict[str, Any]]:
    """[{ticker, close, chg_pct}] for SPY, QQQ, IWM on `day` (left out when that day's or
    the previous close is missing)."""
    out = []
    for t in INDEXES:
        series = list(closes.get(t) or [])
        for i, (d, c) in enumerate(series):
            if d == day and i > 0 and series[i - 1][1]:
                out.append({"ticker": t, "close": round(c, 2), "chg_pct": round((c / series[i - 1][1] - 1) * 100, 2)})
                break
    return out


def _condition(day: str) -> Dict[str, Any]:
    try:
        from analytics.market_condition import LABELS
        from api.market_condition import condition_of, labels_by_day

        key = condition_of(labels_by_day())(day)
        return {"available": key is not None, "condition": key, "label": LABELS.get(key) if key else None}
    except Exception:  # noqa: BLE001
        return {"available": False, "condition": None, "label": None}


# ---- one day ------------------------------------------------------------------------------------
def _pick(r: Dict[str, Any]) -> Dict[str, Any]:
    r5, b5 = _num(r.get("return_5d")), _num(r.get("benchmark_return_5d"))
    return {
        "ticker": str(r.get("ticker") or "").upper(),
        "price": _num(r.get("scan_price")),
        "matured": r5 is not None,
        "return_5d": _pct(r5),
        "vs_spy_5d": _pct(r5 - b5) if r5 is not None and b5 is not None else None,
        "dip_5d": _pct(_num(r.get("mae_5d"))) if r5 is not None else None,
        "live": not bool(r.get("recomputed")),
    }


def _avg(xs: List[float]) -> Optional[float]:
    return round(sum(xs) / len(xs), 2) if xs else None


def group_picks(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One group per setup (the setups' own order), each pick sorted best 5-day move first,
    unfinished picks after, with the group's plain numbers over its finished picks."""
    from scan.setups import SETUPS

    by: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by.setdefault(str(r.get("setup")), []).append(_pick(r))
    out = []
    for s in SETUPS:
        picks = by.get(s["id"])
        if not picks:
            continue
        picks.sort(key=lambda p: (not p["matured"], -(p["return_5d"] or 0), p["ticker"]))
        done = [p for p in picks if p["matured"]]
        vs = [p["vs_spy_5d"] for p in done if p["vs_spy_5d"] is not None]
        out.append({
            "id": s["id"], "name": s["name"], "summary": s["summary"],
            "picks": picks, "count": len(picks), "matured": len(done),
            "up": sum(1 for p in done if (p["return_5d"] or 0) > 0),
            "beat_spy": sum(1 for v in vs if v > 0),
            "avg_return_5d": _avg([p["return_5d"] for p in done]),
            "avg_vs_spy_5d": _avg(vs),
        })
    return out


def build_page(day: dt.date) -> Dict[str, Any]:
    from db.setup_observations import fetch_day
    from scan.setups import RULES_VERSION

    key = day.isoformat()
    days = [d for d in _days() if published(dt.date.fromisoformat(d["day"]))]
    keys = [d["day"] for d in days]
    if key not in keys:
        raise UnknownDay(key)
    rows = list(fetch_day(RULES_VERSION, day) or [])
    groups = group_picks(rows)
    # Day totals count each stock once (a stock matching two setups has one 5-day result).
    done = list({p["ticker"]: p for g in groups for p in g["picks"] if p["matured"]}.values())
    vs = [p["vs_spy_5d"] for p in done if p["vs_spy_5d"] is not None]
    i = keys.index(key)
    try:
        from api.public_recap import is_published, week_key

        wk = week_key(day)
        week = wk if is_published(wk, dt.datetime.now(dt.timezone.utc)) else None
    except Exception:  # noqa: BLE001
        week = None
    return {
        "day": key,
        "rules_version": RULES_VERSION,
        "condition": _condition(key),
        "indexes": index_moves(key, _closes()),
        "setups": groups,
        "picks": len(rows),
        "stocks": len({str(r.get("ticker") or "").upper() for r in rows}),
        "matured": len(done),
        "beat_spy": sum(1 for v in vs if v > 0),
        "trailed_spy": sum(1 for v in vs if v <= 0),
        "backfilled": any(bool(r.get("recomputed")) for r in rows),
        "live_since": next((d["day"] for d in days if d["live"]), None),
        "previous_day": keys[i - 1] if i > 0 else None,
        "next_day": keys[i + 1] if i + 1 < len(keys) else None,
        "week": week,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }


def page(raw: str) -> Dict[str, Any]:
    day = parse_day(raw)
    if not published(day):
        raise UnknownDay(raw)
    return _cache.get(("page", day.isoformat()), lambda: build_page(day), ttl_s=PAGE_TTL_S, stale_s=6 * 3600)


# ---- the index (and the sitemap) ---------------------------------------------------------------
def build_index() -> Dict[str, Any]:
    days = [d for d in _days() if published(dt.date.fromisoformat(d["day"]))]
    days.reverse()
    return {"count": len(days), "days": days, "live_since": next((d["day"] for d in reversed(days) if d["live"]), None),
            "generated_at": dt.datetime.now(dt.timezone.utc).isoformat()}


def index() -> Dict[str, Any]:
    return _cache.get("index", build_index, ttl_s=INDEX_TTL_S, stale_s=6 * 3600)
