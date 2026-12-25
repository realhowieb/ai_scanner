"""Public, search-friendly ticker pages (/ticker/{T} on the website) and their index.

Built only from what HSF already records, so every page has numbers no other page has:
  * today's setup check: the six named rule sets (scan.setups) checked against the stock's
    row in the latest saved scan, each rule ticked or crossed with its number;
  * how each setup the stock matches has done across all stocks (analytics.setup_record);
  * the stock's own past setup sightings (setup_observations) with their 5-day results,
    losers included;
  * market condition, its sector's strength vs SPY, and its next earnings date.

The HSF Score, reasons, risks, trade plan and alerts stay behind the free account and are
never returned here. A stock with no past sightings and no row in the latest scan is
marked indexable=false so the page asks search engines not to list it (thin page).
Everything is read from caches or one small query, and each page is cached per ticker.
"""
from __future__ import annotations

import datetime as dt
import math
from typing import Any, Dict, List, Optional

from api.today import TTLCache
from utils.swallowed import swallowed

PAGE_TTL_S = 900
INDEX_TTL_S = 1800
PAST_LIMIT = 20
RELATED_LIMIT = 8
INDEX_MAX = 2000

_pages = TTLCache(256, name="ticker_pages")
_shared = TTLCache(8, name="ticker_pages_shared")


class UnknownTicker(Exception):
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
    return d.isoformat() if hasattr(d, "isoformat") else str(d)


# ---- shared, per scan: the latest run's rows and which setups each stock matches ------------
def _latest_run() -> Dict[str, Any]:
    """{run_id, scan_at, rows_by_ticker, matched_by_ticker} for the latest market run."""
    from api.today import _iso as iso
    from api.today import market_runs, run_df

    runs = market_runs()
    run = runs[0] if runs else None
    if run is None:
        return {"run_id": None, "scan_at": None, "rows": {}, "matched": {}}

    def load() -> Dict[str, Any]:
        from scan.setups import merge

        df = run_df(int(run["id"]))
        rows: Dict[str, List[Dict[str, Any]]] = {}
        if df is not None and "Ticker" in getattr(df, "columns", []):
            for r in df.to_dict(orient="records"):
                t = str(r.get("Ticker") or "").strip().upper()
                if t:
                    rows.setdefault(t, []).append(r)
        matched = {t: [s["id"] for s in merge(trs)] for t, trs in rows.items()}
        return {"run_id": int(run["id"]), "scan_at": iso(run["created_at"]), "rows": rows, "matched": matched}

    return _shared.get(("run", int(run["id"])), load, ttl_s=PAGE_TTL_S, stale_s=6 * 3600)


def _record() -> Dict[str, Dict[str, Any]]:
    """{setup id: its public record} (cached by analytics.setup_record)."""
    try:
        from analytics.setup_record import public_setups

        return {s["id"]: s for s in (public_setups().get("setups") or [])}
    except Exception as e:  # noqa: BLE001
        swallowed("api.ticker_pages._record", e)
        return {}


def _counts() -> List[Dict[str, Any]]:
    from db.setup_observations import ticker_counts
    from scan.setups import RULES_VERSION

    def load() -> List[Dict[str, Any]]:
        return list(ticker_counts(RULES_VERSION) or [])

    try:
        return _shared.get("counts", load, ttl_s=INDEX_TTL_S, stale_s=6 * 3600)
    except Exception as e:  # noqa: BLE001
        swallowed("api.ticker_pages._counts", e)
        return []


def _facts(ticker: str) -> Dict[str, Any]:
    from api import sectors

    sector, industry, cap = (sectors.facts_map().get(sectors._key(ticker)) or (None, None, None))
    size = None
    if cap is not None:
        size = next((label for _id, label, lo, hi in sectors.CAP_BUCKETS if cap >= lo and (hi is None or cap < hi)), None)
    return {"sector": sector or None, "industry": industry, "market_cap": cap, "size": size}


def _name(ticker: str) -> tuple[Optional[str], bool]:
    """(name, directory reachable). The name is None for a symbol the directory doesn't list."""
    from api import symbol_search

    try:
        hit = symbol_search.lookup(ticker)
        return (hit or {}).get("name"), bool(symbol_search._rows())
    except Exception:  # noqa: BLE001
        return None, False


# ---- one page -------------------------------------------------------------------------------
def _past(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    from scan.setups import SETUP_NAMES

    out = []
    for r in rows[:PAST_LIMIT]:
        r5, b5 = _num(r.get("return_5d")), _num(r.get("benchmark_return_5d"))
        out.append({
            "day": _iso(r.get("entry_day")),
            "setup": r.get("setup"),
            "setup_name": SETUP_NAMES.get(r.get("setup"), r.get("setup")),
            "price": _num(r.get("scan_price")),
            "matured": r5 is not None,
            "return_5d": _pct(r5),
            "vs_spy_5d": _pct(r5 - b5) if r5 is not None and b5 is not None else None,
            "dip_5d": _pct(_num(r.get("mae_5d"))),
        })
    return out


def _own_summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    matured = [r for r in rows if _num(r.get("return_5d")) is not None]
    r5 = [_num(r["return_5d"]) for r in matured]
    days = sorted(r["entry_day"] for r in rows if r.get("entry_day"))
    return {"picks": len(rows), "matured": len(matured),
            "up": sum(1 for v in r5 if v > 0),
            "avg_return_5d": _pct(sum(r5) / len(r5)) if r5 else None,
            "first_day": _iso(days[0]) if days else None, "last_day": _iso(days[-1]) if days else None}


def _checks(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Every setup checked against the stock's first scan row, matched ones first."""
    from scan.setups import evaluate, merge

    if not rows:
        return []
    matched = {s["id"]: s for s in merge(rows)}
    out = []
    for c in evaluate(rows[0]):
        c = matched.get(c["id"], c)
        rules = [{"label": r["label"], "passed": r["passed"], "value": r["value"]} for r in c["rules"]]
        out.append({"id": c["id"], "name": c["name"], "summary": c["summary"], "matched": bool(c["matched"]),
                    "passed": sum(1 for r in rules if r["passed"] is True), "total": len(rules), "rules": rules})
    out.sort(key=lambda c: (not c["matched"], -(c["passed"] / c["total"] if c["total"] else 0)))
    return out


def _record_brief(rec: Dict[str, Any]) -> Dict[str, Any]:
    keys = ("id", "name", "summary", "picks", "matured", "enough_data", "avg_return_5d", "avg_vs_spy_5d",
            "up_rate", "hit_rate", "worst_5pct", "dip_median", "first_day")
    return {k: rec.get(k) for k in keys}


def _condition() -> Dict[str, Any]:
    try:
        from api.market_condition import current

        c = current() or {}
        return {"available": bool(c.get("available")), "condition": c.get("condition"), "label": c.get("label")}
    except Exception:  # noqa: BLE001
        return {"available": False, "condition": None, "label": None}


def _sector_strength(sector: Optional[str]) -> Optional[Dict[str, Any]]:
    if not sector:
        return None
    try:
        from api.sector_strength import current

        s = current() or {}
        row = next((r for r in s.get("sectors") or [] if r.get("sector") == sector), None)
        if not row:
            return None
        return {"etf": row["etf"], "label": row["label"], "vs_spy_20d": row["vs_spy_20d"], "rank": row["rank"],
                "count": s.get("count")}
    except Exception:  # noqa: BLE001
        return None


def _earnings(ticker: str) -> Optional[str]:
    try:
        from db.earnings import load_earnings_map

        d = load_earnings_map([ticker]).get(ticker)
        if d is not None and d >= dt.date.today():
            return d.isoformat()
    except Exception as e:  # noqa: BLE001
        swallowed("api.ticker_pages._earnings", e)
    return None


def _quote(ticker: str, rows: List[Dict[str, Any]]) -> tuple[Optional[float], Optional[float], bool]:
    """(price, day change %, from the scan)."""
    for r in rows:
        if _num(r.get("Last")) is not None:
            return _num(r.get("Last")), _num(r.get("PctChange")), True
    try:
        from api.scans import latest_quotes

        q = (latest_quotes([ticker]).get("quotes") or {}).get(ticker) or {}
        return _num(q.get("last")), _num(q.get("chg_pct")), False
    except Exception:  # noqa: BLE001
        return None, None, False


def _related(ticker: str, sector: Optional[str], first_setup: Optional[str], run: Dict[str, Any]) -> Dict[str, Any]:
    from api import sectors

    same_sector: List[str] = []
    if sector:
        for c in _counts():
            t = c["ticker"]
            if t != ticker and sectors.sector_for(t) == sector:
                same_sector.append(t)
            if len(same_sector) >= RELATED_LIMIT:
                break
    same_setup: List[str] = []
    if first_setup:
        same_setup = [t for t, ids in (run.get("matched") or {}).items()
                      if t != ticker and first_setup in ids][:RELATED_LIMIT]
    return {"sector": same_sector, "setup": same_setup}


def build_page(ticker: str) -> Dict[str, Any]:
    from db.setup_observations import fetch_ticker
    from scan.setups import RULES_VERSION, SETUP_NAMES

    t = ticker.strip().upper()
    run = _latest_run()
    rows = (run.get("rows") or {}).get(t) or []
    name, directory_up = _name(t)
    if name is None and directory_up and not rows:
        raise UnknownTicker(t)
    try:
        seen = list(fetch_ticker(RULES_VERSION, t, limit=200) or [])
    except Exception as e:  # noqa: BLE001
        swallowed("api.ticker_pages.fetch_ticker", e)
        seen = []
    if name is None and not rows and not seen:
        raise UnknownTicker(t)
    facts = _facts(t)
    checks = _checks(rows)
    matched_ids = [c["id"] for c in checks if c["matched"]]
    record = _record()
    price, change, from_scan = _quote(t, rows)
    return {
        "ticker": t,
        "name": name,
        **facts,
        "price": price,
        "change_pct": change,
        "price_from_scan": from_scan,
        "scan_at": run.get("scan_at"),
        "in_latest_scan": bool(rows),
        "rules_version": RULES_VERSION,
        "checks": checks,
        "matched": [{"id": i, "name": SETUP_NAMES.get(i, i)} for i in matched_ids],
        "records": [_record_brief(record[i]) for i in matched_ids if i in record],
        "past": _past(seen),
        "own": _own_summary(seen),
        "condition": _condition(),
        "sector_strength": _sector_strength(facts["sector"]),
        "next_earnings": _earnings(t),
        "related": _related(t, facts["sector"], matched_ids[0] if matched_ids else None, run),
        "indexable": bool(rows or seen),
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }


def page(ticker: str) -> Dict[str, Any]:
    t = ticker.strip().upper()
    return _pages.get(t, lambda: build_page(t), ttl_s=PAGE_TTL_S, stale_s=6 * 3600)


# ---- the index (and the sitemap) --------------------------------------------------------------
def build_index() -> Dict[str, Any]:
    """Every indexable stock: those with a past setup sighting or a row in the latest scan.
    Sorted by sightings; each with its sector and today's matched setups."""
    from api import sectors

    run = _latest_run()
    matched = run.get("matched") or {}
    out: Dict[str, Dict[str, Any]] = {}
    for c in _counts():
        out[c["ticker"]] = {"ticker": c["ticker"], "picks": int(c["picks"]), "last_day": _iso(c.get("last_day"))}
    for t in (run.get("rows") or {}):
        out.setdefault(t, {"ticker": t, "picks": 0, "last_day": None})
    items = []
    for t, it in out.items():
        items.append({**it, "sector": sectors.sector_for(t), "today": list(matched.get(t) or [])})
    items.sort(key=lambda x: (-x["picks"], x["ticker"]))
    return {"scan_at": run.get("scan_at"), "count": min(len(items), INDEX_MAX), "tickers": items[:INDEX_MAX],
            "generated_at": dt.datetime.now(dt.timezone.utc).isoformat()}


def index() -> Dict[str, Any]:
    return _shared.get("index", build_index, ttl_s=INDEX_TTL_S, stale_s=6 * 3600)
