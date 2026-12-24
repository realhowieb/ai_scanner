"""GET /v1/scans/latest and GET /v1/stocks/{ticker} (P1-59 step 5).

Built from the same saved market scans and the same helpers as the Streamlit
Scanner and Stock Intelligence pages, so the app and the web show one answer.
Premium model output is redacted below Premium, as on the web.
"""
from __future__ import annotations

import datetime as dt
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from api.today import RUN_TTL_S, TTLCache, _cached, _iso, _num, market_runs, run_df, run_freshness, scan_freshness
from utils.swallowed import swallowed

SCAN_FIELDS = ("ticker", "score", "primary_setup", "status", "n_signals")
SCAN_NUMBERS = ("last", "chg_pct", "gap_pct", "rvol", "breakout_score", "prob", "prob_rank", "rs_10d", "rs_20d")
CALIBRATION_TTL_S = 1800  # matured outcomes change once a day; same as the web
CALIBRATION_STALE_S = 6 * 3600  # past the TTL, served while one background rebuild runs
BAR_LIMIT = 260  # about a year of sessions, for the chart's 1Y range
EMA_WARMUP_BARS = 22  # ema_cross_detail needs 23 bars before it reports a cross
# Stock pages get their own cache so a client paging through many tickers can't
# push the scan runs out of the shared one.
stock_cache = TTLCache(max_entries=128, name="stocks")
# Stock pages are built from the latest scan (no live quote), so a page is reused for
# two minutes and, past that, served while one background rebuild runs.
STOCK_TTL_S = 120
STOCK_STALE_S = 1800


def json_safe(value: Any) -> Any:
    """NaN/inf -> None, datetimes -> ISO strings, recursively (strict JSON)."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (dt.datetime, dt.date)):
        return _iso(value)            # datetimes always with a timezone (UTC when stored without one)
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    if hasattr(value, "item"):  # numpy scalars
        try:
            return json_safe(value.item())
        except (TypeError, ValueError):
            return None
    return value


def run_opportunities(run_id: int) -> List[Dict[str, Any]]:
    """Ranked HSF opportunities of one saved run (one per ticker), cached."""
    def load():
        from ui.market_scans import top_setups

        df = run_df(run_id)
        return top_setups(df, n=100_000) if df is not None else []

    # Ranking a whole run is CPU work: past the minute it's served while one rebuild runs.
    return _cached(("opps", int(run_id)), load, stale_s=RUN_TTL_S)


# A candidates row belongs to the latest scan when it was scored within this window of it.
PREBREAKOUT_CANDIDATE_MAX_AGE_S = 6 * 3600


def prebreakout_candidates(run: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    """The near-setup names the scan's PreBreakout model scored, as HSF opportunities,
    strongest model score first. None when the scan has none stored (older scans, or
    the kill switch), so callers fall back to the scan's own rows."""
    created = run.get("created_at")

    def load():
        from db.prebreakout_candidates import load_latest
        from ui.results_intelligence import consolidate_scanner_results

        latest = load_latest("US_MARKET")
        if not latest or not latest.get("rows"):
            return None
        try:
            scanned = latest["scanned_at"]
            ref = created if isinstance(created, dt.datetime) else dt.datetime.fromisoformat(str(created))
            if ref.tzinfo is None:
                ref = ref.replace(tzinfo=dt.timezone.utc)
            if scanned.tzinfo is None:
                scanned = scanned.replace(tzinfo=dt.timezone.utc)
            if abs((ref - scanned).total_seconds()) > PREBREAKOUT_CANDIDATE_MAX_AGE_S:
                return None
        except Exception:
            return None
        opps = consolidate_scanner_results(list(latest["rows"]), top_n=None)
        return sorted(opps, key=lambda o: -(_num(o.get("prob_raw")) if _num(o.get("prob_raw")) is not None else -1.0))

    try:
        return _cached(("prebreakout_candidates", str(run.get("id"))), load, stale_s=RUN_TTL_S)
    except Exception as e:
        swallowed("api.scans.prebreakout_candidates", e)
        return None


def prebreakout_tab(run: Dict[str, Any], opps: List[Dict[str, Any]]) -> tuple[List[Dict[str, Any]], bool]:
    """The PreBreakout tab's names: the model's top near-setup candidates when the scan
    stored them (True), else its strongest names among the scan's own rows (False)."""
    from ui.results_intelligence import prebreakout_picks

    cands = prebreakout_candidates(run)
    if cands:
        return prebreakout_picks(cands), True
    return prebreakout_picks(opps), False


def max_results_for(tier: str) -> int:
    """Rows a plan sees in the Scanner (config.TIERS_CONFIG max_results)."""
    from config import TIERS_CONFIG

    cfg = TIERS_CONFIG.get(tier) or TIERS_CONFIG["basic"]
    return int(cfg.get("max_results") or 25)


def _scan_row(o: Dict[str, Any]) -> Dict[str, Any]:
    return {**{k: o.get(k) for k in SCAN_FIELDS},
            "signals": [str(s) for s in o.get("signals") or []],
            "fading": bool(o.get("fading")),
            "rs_line_high": None if o.get("rs_line_high") is None else bool(o.get("rs_line_high")),
            "named_setups": list(o.get("named_setups") or []),
            **{k: _num(o.get(k)) for k in SCAN_NUMBERS}}


def latest_scan(entitlements: Dict[str, bool], tier: str, *, limit: int, offset: int,
                min_score: int = 0, signal: Optional[str] = None, sort: str = "score",
                min_price: Optional[float] = None, max_price: Optional[float] = None,
                min_rvol: Optional[float] = None, sector: Optional[str] = None,
                size: Optional[str] = None, beating_spy: bool = False,
                stocks_only: bool = False, named_setup: Optional[str] = None) -> Dict[str, Any]:
    from analytics.data_freshness import describe
    from scan.setups import SETUP_IDS, SETUP_NAMES
    from api.sectors import cap_bucket, market_cap_for, sector_for
    from ui.entitlement_view import redact_prebreakout_rows

    cap = max_results_for(tier)
    runs = market_runs()
    if not runs:
        return {"scan_at": None, "total": 0, "scan_total": 0, "max_results": cap, "limited": False, "setups": [],
                'freshness': describe(None)}
    allowed = bool(entitlements.get("can_early_breakout"))
    opps = redact_prebreakout_rows(run_opportunities(int(runs[0]["id"])), allowed=allowed)
    scan_total = len(opps)
    # Each row's place in the whole scan, and in the scan before (shared with the Brief's
    # radar and watchlist intel, so the previous run is usually cached already).
    rank = {id(o): i + 1 for i, o in enumerate(opps)}
    prev_rank = previous_ranks(runs)
    pickup_of = pickups()
    sector_of = {id(o): sector_for(o.get("ticker")) for o in opps}
    cap_of = {id(o): market_cap_for(o.get("ticker")) for o in opps}
    if min_score:
        opps = [o for o in opps if int(o.get("score") or 0) >= int(min_score)]
    # Price and relative volume use the scan's own numbers, like scan alerts (SCAN_MATCH);
    # a row without the number never passes that limit.
    for field, lo, hi in (("last", min_price, max_price), ("rvol", min_rvol, None)):
        if lo is None and hi is None:
            continue
        def keep(o: Dict[str, Any], field: str = field, lo: Optional[float] = lo, hi: Optional[float] = hi) -> bool:
            v = _num(o.get(field))
            return v is not None and (lo is None or v >= lo) and (hi is None or v <= hi)
        opps = [o for o in opps if keep(o)]
    if signal == "prebreakout":
        # The model's top near-setup names (not yet setups, so not in the HSF list), strongest
        # first; older scans fall back to its strongest names among the scan's own rows.
        cands = prebreakout_candidates(runs[0]) if allowed else None
        if cands:
            from ui.results_intelligence import prebreakout_picks

            opps = prebreakout_picks(cands)
            for o in opps:
                sector_of[id(o)] = sector_for(o.get("ticker"))
                cap_of[id(o)] = market_cap_for(o.get("ticker"))
            for field, lo, hi in (("last", min_price, max_price), ("rvol", min_rvol, None)):
                if lo is None and hi is None:
                    continue
                opps = [o for o in opps if _num(o.get(field)) is not None
                        and (lo is None or _num(o.get(field)) >= lo) and (hi is None or _num(o.get(field)) <= hi)]
        else:
            from ui.results_intelligence import prebreakout_picks

            picked = {id(o) for o in prebreakout_picks(opps)}
            opps = [o for o in opps if id(o) in picked]
    elif signal:
        opps = [o for o in opps if signal in (o.get("signals") or [])]
    # Setup filter choices: how many of the plan's rows match each named setup (before that filter).
    setup_counts: Dict[str, int] = {}
    for o in opps[:cap]:
        for n in o.get("named_setups") or []:
            setup_counts[n["id"]] = setup_counts.get(n["id"], 0) + 1
    if named_setup:
        opps = [o for o in opps if any(n.get("id") == named_setup for n in o.get("named_setups") or [])]
    if beating_spy:
        # Up more than SPY over the last 20 sessions; a row without the number never passes.
        opps = [o for o in opps if (_num(o.get("rs_20d")) or 0.0) > 0.0]
    if stocks_only:
        # Top setups lists (landing preview, starter watchlist) leave ETFs out, like Today's.
        opps = [o for o in opps if sector_of[id(o)] != "ETF"]
    if size:
        # Company size from the screener's market cap; a name without one never passes.
        opps = [o for o in opps if cap_bucket(cap_of[id(o)]) == size]
    # Sector choices come from the rows the other filters leave, before the sector itself.
    sector_counts: Dict[str, int] = {}
    for o in opps[:cap]:
        if sector_of[id(o)]:
            sector_counts[sector_of[id(o)]] = sector_counts.get(sector_of[id(o)], 0) + 1
    if sector:
        opps = [o for o in opps if sector_of[id(o)] == sector]
    visible = opps[:cap]
    try:  # when Day Trader's Moving now spotted a pickup first that day (display only)
        from api.moving_now import with_spotted

        pickup_of = {**pickup_of, **with_spotted({t: pickup_of.get(t) for t in
                                                  {str(o.get("ticker") or "").upper() for o in visible[offset:offset + limit]}})}
    except Exception as exc:
        swallowed("api.scans.spotted", exc)
    if sort != "score":
        # Re-orders only the rows the plan already sees (its top HSF-ranked setups); missing values last.
        def key(o: Dict[str, Any]) -> Any:
            v = _num(o.get(sort))
            return (v is None, -(v or 0.0))
        visible = sorted(visible, key=key)
    return {"scan_at": _iso(runs[0]["created_at"]), "total": len(opps), "scan_total": scan_total,
            "max_results": cap, "limited": len(opps) > cap,
            "stale": scan_freshness(runs[0]["created_at"], dt.datetime.now(dt.timezone.utc))["stale"],
            'freshness': run_freshness(runs[0]),
            "previous_scan_at": _iso(runs[1]["created_at"]) if prev_rank is not None else None,
            "sectors": [{"sector": k, "count": v} for k, v in sorted(sector_counts.items(), key=lambda kv: (-kv[1], kv[0]))],
            "named_setup_counts": [{"id": i, "name": SETUP_NAMES[i], "count": setup_counts.get(i, 0)} for i in SETUP_IDS],
            "setups": [{**_scan_row(o), "rank": rank.get(id(o)), "sector": sector_of[id(o)], "market_cap": cap_of[id(o)],
                        "previous_rank": (prev_rank or {}).get(str(o.get("ticker") or "").upper()),
                        "pickup": pickup_of.get(str(o.get("ticker") or "").upper())}
                       for o in visible[offset:offset + limit]]}


def previous_ranks(runs: List[Dict[str, Any]]) -> Optional[Dict[str, int]]:
    """Ticker -> rank in the scan before the latest one; None when there is no earlier scan
    (or it can't be read), so rows aren't all marked new."""
    if len(runs) < 2:
        return None
    try:
        prev = run_opportunities(int(runs[1]["id"]))
    except Exception:
        return None
    if not prev:
        return None
    return {str(o.get("ticker") or "").upper(): i + 1 for i, o in enumerate(prev)}


# ---- Setup mix (Today) -------------------------------------------------------------------------
# The Scanner's own setup filters, so each count matches what /scanner?signal=<id> lists.
# PreBreakout (a fixed top 10, Premium) and Earnings (a calendar, not a signal) aren't mix rows.
SETUP_MIX_SIGNALS = (("breakout", "Breakout"), ("gapper", "Gapper"),
                     ("golden_cross", "Golden cross"), ("gainer", "Gainer"))


def setup_mix() -> Optional[Dict[str, Any]]:
    """How many of the latest scan's setups carry each Scanner signal, with the
    highest-scored name for each. None when there is no scan yet. A name can carry
    more than one signal, so the counts can add up to more than `total`."""
    runs = market_runs()
    if not runs:
        return None
    opps = run_opportunities(int(runs[0]["id"]))
    rows = []
    for sig, label in SETUP_MIX_SIGNALS:
        hits = [o for o in opps if sig in (o.get("signals") or [])]
        lead = hits[0] if hits else None  # opportunities are in HSF order
        rows.append({"signal": sig, "label": label, "count": len(hits),
                     "top_ticker": str(lead["ticker"]) if lead else None,
                     "top_score": int(round(_num(lead.get("score")) or 0)) if lead else None})
    return {"scan_at": _iso(runs[0]["created_at"]), "total": len(opps), "rows": rows}


# ---- Earnings scanner ---------------------------------------------------------------------------
# Day offsets from today's ET date, inclusive. Today is free; the others need can_earnings (Pro).
EARNINGS_WINDOWS = {"today": (0, 0), "tomorrow": (1, 1), "week": (0, 7)}
EARNINGS_TIMES = ("bmo", "amc")


def _ticker_key(ticker: Any) -> str:
    """BRK-B, BRK.B and BRKB match: the calendar stores symbols without separators."""
    return "".join(ch for ch in str(ticker or "").upper() if ch.isalnum())


def _et_date(now: Optional[dt.datetime] = None) -> dt.date:
    from zoneinfo import ZoneInfo

    return (now or dt.datetime.now(dt.timezone.utc)).astimezone(ZoneInfo("America/New_York")).date()


def _earnings_time(raw: Any) -> Optional[str]:
    t = str(raw or "").strip().lower()
    return t or None


def earnings_tickers(window: str, now: Optional[dt.datetime] = None) -> List[str]:
    """Every symbol in the earnings calendar that reports in `window` (ET days), soonest first."""
    from db.earnings import fetch_earnings_this_week

    lo, hi = EARNINGS_WINDOWS[window]
    today = _et_date(now)
    start, end = today + dt.timedelta(days=lo), today + dt.timedelta(days=hi)
    rows = []
    for r in fetch_earnings_this_week(days_ahead=hi - lo, start=start) or []:
        d = r.get("earnings_date")
        d = d.date() if isinstance(d, dt.datetime) else d
        sym = str(r.get("symbol") or "").strip().upper()
        if sym and isinstance(d, dt.date) and start <= d <= end:
            rows.append((d, sym))
    out: List[str] = []
    for _, sym in sorted(rows):
        if sym not in out:
            out.append(sym)
    return out


EARNINGS_UNRANKED_PREMIUM = 500   # unranked reporters Premium sees on the Earnings tab


def earnings_scan(entitlements: Dict[str, bool], tier: str, *, window: str = "today",
                  time: Optional[str] = None, include_unranked: bool = False,
                  watched: Optional[set] = None, custom: Optional[Dict[str, Any]] = None,
                  auto: Optional[Dict[str, Any]] = None,
                  now: Optional[dt.datetime] = None) -> Dict[str, Any]:
    """Setups in the latest market scan that report earnings in `window` (ET days), joined with
    the earnings calendar. Soonest day first, then HSF Score. With include_unranked, names that
    report but did not rank in the scan follow each day's ranked names: scored from `custom`
    (the user's recent earnings custom scan job) when it has them, then from `auto` (Premium:
    the scheduled scan's pass over every reporter, see earnings_autoscore), else with live
    quotes only."""
    from analytics.data_freshness import describe
    from db.earnings import fetch_earnings_this_week
    from ui.entitlement_view import redact_prebreakout_rows

    cap = max_results_for(tier)
    lo, hi = EARNINGS_WINDOWS[window]
    today = _et_date(now)
    start, end = today + dt.timedelta(days=lo), today + dt.timedelta(days=hi)
    base = {"window": window, "start": start.isoformat(), "end": end.isoformat(), "max_results": cap}

    calendar: Dict[str, Dict[str, Any]] = {}
    for r in fetch_earnings_this_week(days_ahead=hi - lo, start=start) or []:
        d = r.get("earnings_date")
        if isinstance(d, dt.datetime):
            d = d.date()
        key = _ticker_key(r.get("symbol"))
        if not key or not isinstance(d, dt.date) or not (start <= d <= end):
            continue
        t = _earnings_time(r.get("earnings_time"))
        if time and t != time:
            continue
        calendar[key] = {"ticker": str(r.get("symbol")).strip().upper(), "earnings_date": d, "time": t}

    watched_keys = {_ticker_key(t) for t in watched or ()}

    def earnings_fields(e: Dict[str, Any], key: str) -> Dict[str, Any]:
        return {"earnings_date": e["earnings_date"].isoformat(), "days_until": (e["earnings_date"] - today).days,
                "time": e["time"], "on_watchlist": key in watched_keys}

    runs = market_runs()
    opps = (redact_prebreakout_rows(run_opportunities(int(runs[0]["id"])),
                                    allowed=bool(entitlements.get("can_early_breakout"))) if runs else [])
    ranked, seen = [], set()
    for i, o in enumerate(opps):
        key = _ticker_key(o.get("ticker"))
        if key in calendar and key not in seen:
            seen.add(key)
            ranked.append({**_scan_row(o), "rank": i + 1, "ranked": True, **earnings_fields(calendar[key], key)})
    for r in ranked:
        r["score_source"] = "scan"
    scored: Dict[str, Dict[str, Any]] = {}
    for o in ((custom or {}).get("result") or {}).get("setups") or []:
        k = _ticker_key(o.get("ticker"))
        if k and k not in scored:
            scored[k] = o
    auto_rows = (auto or {}).get("rows") or {}
    unranked = []
    for key, e in calendar.items():
        if key in seen:
            continue
        o = scored.get(key)
        if o:
            row = {**_scan_row(o), "score_source": "custom"}
        elif key in auto_rows:
            row = {**_scan_row(auto_rows[key]), "score_source": "auto"}
        else:
            row = {"score": None, "signals": [], "score_source": None}
        unranked.append({**row, "ticker": e["ticker"], "rank": None, "ranked": False, **earnings_fields(e, key)})

    def order(row: Dict[str, Any]) -> Any:
        return (row["earnings_date"], not row["ranked"], -(row.get("score") or 0), row["ticker"])

    rows = sorted(ranked[:cap], key=order)
    extra: List[Dict[str, Any]] = []
    if include_unranked:
        # Premium's auto-score pass scores the week's reporters, so it sees more of them.
        extra_cap = max(cap, EARNINGS_UNRANKED_PREMIUM) if entitlements.get("can_earnings_autoscore") else cap
        extra = sorted(unranked, key=order)[:extra_cap]
        _fill_quotes([r for r in extra if r.get("last") is None])
        rows = sorted(rows + extra, key=order)
    out = {**base, "total": len(ranked), "unranked_total": len(unranked), "limited": len(ranked) > cap,
           "setups": rows}
    if include_unranked:
        out["unranked_shown"] = len(extra)
    if custom and scored:
        out.update(custom_scan_id=custom.get("id"), custom_scan_at=_iso(custom.get("finished_at")))
    if include_unranked and auto is not None:
        out["auto_scored_at"] = _iso(auto.get("at")) if auto_rows else None
    if not runs:
        return {**out, "scan_at": None, "stale": None, "freshness": describe(None)}
    return {**out, "scan_at": _iso(runs[0]["created_at"]),
            "stale": scan_freshness(runs[0]["created_at"], dt.datetime.now(dt.timezone.utc))["stale"],
            "freshness": run_freshness(runs[0])}


AUTOSCORE_MAX_AGE_S = 4 * 24 * 3600   # a Friday evening pass still serves Monday's pre-open
AUTOSCORE_ROWS_TTL_S = 6 * 3600


def earnings_autoscore(entitlements: Dict[str, bool]) -> Dict[str, Any]:
    """{at, rows: {ticker key: scanner row}} from the newest scheduled pass over every
    earnings reporter (Premium auto-score), or {at: None, rows: {}} when there is none.
    The stamp is checked once a minute; the rows are read once per pass and cached."""
    from api.today import _cached
    from db.earnings_autoscore import latest_stamp, load_setups

    stamp = _cached("earnings_autoscore_stamp", lambda: latest_stamp(AUTOSCORE_MAX_AGE_S) or {})
    if not stamp:
        return {"at": None, "rows": {}}
    raw = _cached(("earnings_autoscore", int(stamp["id"])), lambda: load_setups(int(stamp["id"])),
                  ttl_s=AUTOSCORE_ROWS_TTL_S)
    if not entitlements.get("can_early_breakout"):
        from ui.entitlement_view import redact_prebreakout_opportunity

        raw = [_scan_row(redact_prebreakout_opportunity(r, allowed=False)) for r in raw]
    rows: Dict[str, Dict[str, Any]] = {}
    for r in raw:
        k = _ticker_key(r.get("ticker"))
        if k and k not in rows:
            rows[k] = r
    return {"at": stamp.get("created_at"), "rows": rows}


def _autoscore_rows(stamp: Dict[str, Any], entitlements: Dict[str, bool]) -> Dict[str, Dict[str, Any]]:
    """{ticker key: scanner row} for one watchlist auto-score pass, redacted below Premium."""
    from api.today import _cached
    from db.watchlist_autoscore import load_setups

    raw = _cached(("watchlist_autoscore", int(stamp["id"])), lambda: load_setups(int(stamp["id"])),
                  ttl_s=AUTOSCORE_ROWS_TTL_S)
    if not entitlements.get("can_early_breakout"):
        from ui.entitlement_view import redact_prebreakout_opportunity

        raw = [_scan_row(redact_prebreakout_opportunity(r, allowed=False)) for r in raw]
    rows: Dict[str, Dict[str, Any]] = {}
    for r in raw:
        k = _ticker_key(r.get("ticker"))
        if k and k not in rows:
            rows[k] = r
    return rows


def watchlist_autoscore(entitlements: Dict[str, bool]) -> Dict[str, Any]:
    """{at, rows: {ticker key: scanner row}} from the newest scheduled pass over watchlist
    stocks the market scan didn't rank (Premium auto-score), or {at: None, rows: {}}.
    Cached like earnings_autoscore: stamp once a minute, rows once per pass."""
    from api.today import _cached
    from db.watchlist_autoscore import latest_stamp

    stamp = _cached("watchlist_autoscore_stamp", lambda: latest_stamp(AUTOSCORE_MAX_AGE_S) or {})
    if not stamp:
        return {"at": None, "rows": {}}
    return {"at": stamp.get("created_at"), "rows": _autoscore_rows(stamp, entitlements)}


def watchlist_autoscore_pair(entitlements: Dict[str, bool], scan_at: Any) -> Optional[Dict[str, Any]]:
    """The auto-score pass for the latest market scan and the one for the scan before it
    ({at, rows, previous_at, previous_rows}), so the Watchlists "Since last scan" compares
    unranked stocks over the same span as ranked ones. "For a scan" = the newest pass made
    at or after it. Passes also run after session (after-hours) scans, so the two newest
    passes can both postdate the latest market scan; those are never compared with each
    other. None while the latest scan's pass is still running or no earlier pass exists."""
    from api.today import _cached
    from db.watchlist_autoscore import KEEP_ROWS, recent_stamps

    def aware(v: Any) -> Optional[dt.datetime]:
        if isinstance(v, str):
            v = dt.datetime.fromisoformat(v)
        return (v if v.tzinfo else v.replace(tzinfo=dt.timezone.utc)) if isinstance(v, dt.datetime) else None

    at = aware(scan_at)
    stamps = _cached("watchlist_autoscore_stamps", lambda: recent_stamps(AUTOSCORE_MAX_AGE_S, KEEP_ROWS))
    if at is None or not stamps or (aware(stamps[0].get("created_at")) or at) < at:
        return None
    prev = next((st for st in stamps if (aware(st.get("created_at")) or at) < at), None)
    if prev is None:
        return None
    cur = stamps[0]
    return {"at": cur.get("created_at"), "rows": _autoscore_rows(cur, entitlements),
            "previous_at": prev.get("created_at"), "previous_rows": _autoscore_rows(prev, entitlements)}


def _fill_quotes(rows: List[Dict[str, Any]]) -> None:
    """Live last / change / gap for rows the scan never priced, QUOTE_MAX tickers per provider
    call (each set cached like the Watchlists Refresh). No quote leaves the row as it is."""
    for i in range(0, len(rows), QUOTE_MAX):
        chunk = rows[i:i + QUOTE_MAX]
        quotes = latest_quotes([r["ticker"] for r in chunk]).get("quotes") or {}
        for r in chunk:
            q = quotes.get(str(r["ticker"]).strip().upper())
            if q:
                r.update(last=q.get("last"), chg_pct=q.get("chg_pct"), gap_pct=q.get("gap_pct"))


MOVERS_MAX = 10


def score_movers(tier: str, *, limit: int = 5) -> Dict[str, Any]:
    """The setups whose HSF Score moved most between the two latest full-market scans.

    Read-only over the same observation the watchlist and alert-rule code use (no
    provider calls). Only tickers ranked in both scans count, and only within the
    plan's row cap (risers by their rank now, fallers by their rank before), so a
    plan never sees setups below its Scanner cap. Never raises: no data reads as empty."""
    from api import watchlist_intel

    out: Dict[str, Any] = {"scan_at": None, "previous_scan_at": None, "rising": [], "falling": [],
                           "max_results": max_results_for(tier)}
    try:
        obs = watchlist_intel.market_observation()
    except Exception:
        return out
    if not obs or obs.get("previous_run_id") is None:
        if obs:
            out["scan_at"] = _iso(obs.get("scan_at"))
        return out
    cap = out["max_results"]
    rows = []
    for t, cur in obs["ranked"].items():
        prev = obs["previous_ranked"].get(t)
        now_s, was_s = _num(cur.get("score")), _num((prev or {}).get("score"))
        if prev is None or now_s is None or was_s is None or now_s == was_s:
            continue
        rows.append({"ticker": t, "score": int(round(now_s)), "previous_score": int(round(was_s)),
                     "change": int(round(now_s - was_s)), "rank": int(cur["rank"]),
                     "previous_rank": int(prev["rank"]), "setup": cur.get("primary_setup"),
                     "last": _num(cur.get("last")), "chg_pct": _num(cur.get("chg_pct"))})
    n = max(1, min(int(limit), MOVERS_MAX))
    rising = sorted((r for r in rows if r["change"] > 0 and r["rank"] <= cap),
                    key=lambda r: (-r["change"], r["rank"]))[:n]
    falling = sorted((r for r in rows if r["change"] < 0 and r["previous_rank"] <= cap),
                     key=lambda r: (r["change"], r["previous_rank"]))[:n]
    out.update(scan_at=_iso(obs.get("scan_at")), previous_scan_at=_iso(obs.get("previous_scan_at")),
               rising=rising, falling=falling)
    return out


def watchlist_scan_state(tickers: List[str], entitlements: Dict[str, bool]) -> Dict[str, Any]:
    """Each ticker's row in the latest market scan's ranked setups (None when it isn't one),
    with its rank in that scan. The same rows as /v1/scans/latest, without the plan's row
    cap: these are the user's own tickers, as on the stock page. Never raises; an
    unavailable scan reads as no state."""
    from ui.entitlement_view import redact_prebreakout_rows

    try:
        runs = market_runs()
        if not runs:
            return {"scan_at": None, "stale": None, "rows": {}}
        allowed = bool(entitlements.get("can_early_breakout"))
        opps = redact_prebreakout_rows(run_opportunities(int(runs[0]["id"])), allowed=allowed)
        wanted = {str(t).strip().upper() for t in tickers}
        rows: Dict[str, Dict[str, Any]] = {}
        for i, o in enumerate(opps):
            t = str(o.get("ticker") or "").strip().upper()
            if t in wanted and t not in rows:
                rows[t] = {**_scan_row(o), "rank": i + 1}
        return {"scan_at": _iso(runs[0]["created_at"]), "total": len(opps),
                "stale": scan_freshness(runs[0]["created_at"], dt.datetime.now(dt.timezone.utc))["stale"],
                "rows": rows}
    except Exception:
        return {"scan_at": None, "stale": None, "rows": {}}


def _calibration_records() -> List[Dict[str, Any]]:
    def load():
        from analytics.hsf_calibration import build_calibration_dataset

        return build_calibration_dataset(days_back=180).get("records") or []

    return _cached("calibration", load, ttl_s=CALIBRATION_TTL_S, stale_s=CALIBRATION_STALE_S)


def warm_stock_pages() -> None:
    """Load what every Stock Intelligence page shares (the latest scan, its ranked
    opportunities and the calibration records) so the first stock visited after a
    restart doesn't pay for them."""
    runs = market_runs()
    if runs:
        run_opportunities(int(runs[0]["id"]))
    _calibration_records()
    warm_score_history()


def _ticker_rows(df: Any, ticker: str) -> List[Dict[str, Any]]:
    if df is None or "Ticker" not in getattr(df, "columns", []):
        return []
    sub = df[df["Ticker"].astype(str).str.strip().str.upper() == ticker]
    return sub.to_dict(orient="records")


BARS_TTL_S = 900  # a provider top-up is reused for 15 minutes per ticker
BARS_STALE_S = 6 * 3600  # past that, served while one background refetch runs


def _last_session_day(now: Optional[dt.datetime] = None) -> dt.date:
    """The latest weekday whose regular session has closed, in ET (holidays are not
    known here, so on a holiday the previous day's bars simply count as current)."""
    from zoneinfo import ZoneInfo

    et = (now or dt.datetime.now(dt.timezone.utc)).astimezone(ZoneInfo("America/New_York"))
    day = et.date() if et.hour >= 16 else et.date() - dt.timedelta(days=1)
    while day.weekday() >= 5:
        day -= dt.timedelta(days=1)
    return day


def _frame_bars(df: Any, limit: int, through: dt.date) -> List[Dict[str, Any]]:
    """Completed daily bars (through `through`) from an OHLCV frame, oldest first."""
    if df is None or getattr(df, "empty", True):
        return []
    cols = {str(c).lower().replace("adj close", "adj_close"): c for c in df.columns}
    pick = {k: cols.get(k) for k in ("open", "high", "low", "close", "volume")}
    if pick["close"] is None:
        return []
    bars = []
    for idx, row in df.iterrows():
        day = idx.date().isoformat() if hasattr(idx, "date") else str(idx)[:10]
        if day > through.isoformat():  # today's session is still trading
            continue
        bar = {"date": day, **{k: _num(row[c]) if c is not None else None for k, c in pick.items()}}
        if bar["close"] is not None:
            bars.append(bar)
    _add_emas(bars)
    return bars[-limit:]


def _add_emas(bars: List[Dict[str, Any]]) -> None:
    """EMA 9/21 per bar, the same lines the scanner's golden cross uses
    (scan.indicators.ema_cross_detail: ewm adjust=False over the whole history),
    so the chart's crossovers match the signal. Left None during the warm-up."""
    fast = slow = None
    for i, b in enumerate(bars):
        c = b["close"]
        fast = c if fast is None else fast + (c - fast) * 2 / 10
        slow = c if slow is None else slow + (c - slow) * 2 / 22
        warm = i >= EMA_WARMUP_BARS
        b["ema9"] = round(fast, 4) if warm else None
        b["ema21"] = round(slow, 4) if warm else None
    for n in (20, 50):
        total = 0.0
        for i, b in enumerate(bars):
            total += b["close"]
            if i >= n:
                total -= bars[i - n]["close"]
            b[f"sma{n}"] = round(total / n, 4) if i >= n - 1 else None


def _provider_bars(ticker: str, limit: int, through: dt.date) -> List[Dict[str, Any]]:
    from data.prices import fetch_price_data_batch

    # Two years, so the moving averages are warmed up across the whole 1Y view.
    frames, _skipped = fetch_price_data_batch([ticker], period="2y", timeout_s=8.0, batch_retries=1)
    return _frame_bars(frames.get(ticker), limit, through)


def daily_bars(ticker: str, limit: int = BAR_LIMIT) -> Dict[str, Any]:
    """Daily OHLCV for the Stock Intelligence chart.

    Starts from the frames the scans cached. Scheduled scans don't write that cache
    (only admin full-universe scans do) and its frames are short, so when its last bar
    is older than the last completed session, or it holds fewer than `limit` bars, the
    ticker's bars are fetched once from the price provider and reused for BARS_TTL_S.
    The cached bars stand if that fetch fails."""
    from db.prices import get_price_data_snapshot

    through = _last_session_day()
    frames, _stale = get_price_data_snapshot([ticker], max_age_minutes=7 * 24 * 60)
    bars = _frame_bars(frames.get(ticker), limit, through)
    # Scan frames hold only a few months; a year of history comes from the provider.
    if len(bars) < limit or bars[-1]["date"] < through.isoformat():
        try:
            fresh = stock_cache.get(("bars", ticker, through.isoformat(), limit),
                                    lambda: _provider_bars(ticker, limit, through),
                                    ttl_s=BARS_TTL_S, stale_s=BARS_STALE_S)
        except Exception:
            fresh = []
        if fresh and (not bars or fresh[-1]["date"] > bars[-1]["date"]
                      or (fresh[-1]["date"] == bars[-1]["date"] and len(fresh) > len(bars))):
            bars = fresh
    return {"bars": bars, "as_of": bars[-1]["date"] if bars else None}


def _stock_core(ticker: str) -> Dict[str, Any]:
    """The Stock Intelligence object for `ticker` before redaction (cached per ticker)."""
    def load():
        from db.signal_outcomes import fetch_ticker_opportunity_history
        from scheduler.morning_digest import _earnings_days_map
        from ui.results_intelligence import _rs_line_high
        from ui.stock_intelligence import build_stock_intelligence

        runs = market_runs()
        run = runs[0] if runs else None
        current_opp, rows = None, []
        if run is not None:
            current_opp = next((o for o in run_opportunities(int(run["id"])) if o["ticker"] == ticker), None)
            rows = _ticker_rows(run_df(int(run["id"])), ticker)
        try:
            history = list(fetch_ticker_opportunity_history(ticker) or [])
        except Exception:
            history = []
        try:
            calibration = _calibration_records()
        except Exception:
            calibration = None
        intel = build_stock_intelligence(
            ticker, current_opp=current_opp, current_row=rows[0] if rows and current_opp is None else None,
            history=history, regime=None, calibration_records=calibration,
            earnings_days=_earnings_days_map([ticker]).get(ticker))
        quote = {"last": None, "chg_pct": None}
        for r in rows:  # price even when the name doesn't qualify as a setup
            quote["last"] = quote["last"] if quote["last"] is not None else _num(r.get("Last"))
            quote["chg_pct"] = quote["chg_pct"] if quote["chg_pct"] is not None else _num(r.get("PctChange"))
        rs = {"rs_10d": None, "rs_20d": None, "rs_line_high": None}
        for r in rows:  # relative strength vs SPY from the scan's own rows
            for col, key in (("RS10D%", "rs_10d"), ("RS20D%", "rs_20d")):
                rs[key] = rs[key] if rs[key] is not None else _num(r.get(col))
            if rs["rs_line_high"] is None:
                rs["rs_line_high"] = _rs_line_high(r.get("RSLineHigh"))
        return {"intel": intel, "scan_at": _iso(run["created_at"]) if run else None,
                "in_latest_scan": bool(rows), "rvol": _num((current_opp or {}).get("rvol")), "quote": quote,
                "rs": rs}

    return stock_cache.get(ticker, load, ttl_s=STOCK_TTL_S, stale_s=STOCK_STALE_S)


def stock_detail(ticker: str, entitlements: Dict[str, bool]) -> Dict[str, Any]:
    from ui.entitlement_view import redact_prebreakout_opportunity

    core = _stock_core(ticker)
    intel = redact_prebreakout_opportunity(core["intel"], allowed=bool(entitlements.get("can_early_breakout")))
    movement = intel.get("movement") or {}
    out = {
        "ticker": ticker,
        "rvol": core.get("rvol"),
        **(core.get("rs") or {}),
        "scan_at": core["scan_at"],
        "in_latest_scan": core["in_latest_scan"],
        "has_setup": bool(intel.get("has_opportunity")),
        "from_history": bool(intel.get("from_history")),
        "price": _num(intel.get("price")) if intel.get("price") is not None else core["quote"]["last"],
        "change_pct": (_num(intel.get("change_pct")) if intel.get("change_pct") is not None
                       else core["quote"]["chg_pct"]),
        "hsf_score": intel.get("hsf_score"),
        "status": intel.get("status"),
        "primary_setup": intel.get("primary_setup"),
        "signals": [str(s) for s in intel.get("signals") or []],
        "score_components": intel.get("score_components"),
        "movement": movement.get("movement_state"),
        "score_change": movement.get("score_delta"),
        "reasons": [str(r) for r in intel.get("reasons") or []],
        "risks": [str(r) for r in intel.get("risks") or []],
        "watch_next": [str(r) for r in intel.get("watch_next") or []],
        "breakout_score": _num((intel.get("model") or {}).get("breakout_score")),
        "prob": _num((intel.get("model") or {}).get("prebreakout_prob")),
        "earnings_days": intel.get("earnings_days"),
        "history_summary": intel.get("history_summary"),
        "historical_context": intel.get("historical_context"),
        "outcome_cohort": intel.get("outcome_cohort"),
        "lifecycle": intel.get("lifecycle") or [],
        # Only while the name is in the latest scan: a pickup belongs to its current run of scans.
        "pickup": pickup_for(ticker) if core["in_latest_scan"] else None,
    }
    # Historical research is Pro (can_track_record), as on the web's stock page (Run 85E).
    out["historical_locked"] = not bool(entitlements.get("can_track_record"))
    if out["historical_locked"]:
        out.update({"history_summary": None, "historical_context": None, "outcome_cohort": None})
    return json_safe(out)


# ---- sparklines and score history (Scanner, Watchlists, Today, Stock page) ----------------------
SPARK_SESSIONS = 21  # 20 sessions of change: the first close is the baseline
SPARK_MAX = 50
SPARK_TTL_S = 900
spark_cache = TTLCache(max_entries=64, name="sparklines")


def daily_closes(tickers: List[str]) -> Dict[str, Any]:
    """The last SPARK_SESSIONS daily closes per ticker (the session in progress included),
    for row sparklines. One provider batch per distinct ticker set, shared by every visitor
    for SPARK_TTL_S; a ticker the provider has no bars for is left out."""
    syms = sorted({str(t).strip().upper() for t in tickers if str(t).strip()})[:SPARK_MAX]
    if not syms:
        return {"series": {}}

    def load() -> Dict[str, Any]:
        from data.prices import fetch_price_data_batch

        frames, _skipped = fetch_price_data_batch(syms, period="2mo", timeout_s=8.0, batch_retries=1)
        out: Dict[str, List[float]] = {}
        last_bar: Dict[str, Any] = {}
        for t in syms:
            df = frames.get(t)
            if df is None or getattr(df, "empty", True):
                continue
            col = next((c for c in df.columns if str(c).lower() == "close"), None)
            if col is None:
                continue
            valid = [(stamp, value) for stamp, raw in df[col].items() if (value := _num(raw)) is not None]
            if len(valid) >= 2:
                out[t] = [round(value, 4) for _, value in valid[-SPARK_SESSIONS:]]
            if valid:
                stamp, value = valid[-1]
                # A numeric index is not a session date. Never invent provenance.
                if isinstance(stamp, (dt.datetime, dt.date)):
                    last_bar[t] = {"close": round(value, 4), "session": stamp.strftime("%Y-%m-%d")}
        return {"series": out, "last_bar": last_bar}

    try:
        return spark_cache.get(("dated-closes", tuple(syms)), load, ttl_s=SPARK_TTL_S, stale_s=6 * 3600)
    except Exception:
        return {"series": {}, "last_bar": {}}


QUOTE_MAX = 50
QUOTE_TTL_S = 60
quote_cache = TTLCache(max_entries=64, name="quotes")


def _trade_day(stamp: Any) -> Optional[str]:
    """The New York calendar day of a provider timestamp (UTC ISO), or None."""
    if not isinstance(stamp, str) or not stamp:
        return None
    try:
        from zoneinfo import ZoneInfo

        when = dt.datetime.fromisoformat(stamp.replace("Z", "+00:00"))
        if when.tzinfo is None:
            when = when.replace(tzinfo=dt.timezone.utc)
        return when.astimezone(ZoneInfo("America/New_York")).date().isoformat()
    except ValueError:
        return None


def latest_quotes(tickers: List[str]) -> Dict[str, Any]:
    """Latest trade per ticker from the quote provider (Alpaca snapshots), for the Watchlists
    Refresh. Change is against the close before the trade's session, so a pre-market trade
    is compared with the last regular close. One provider call per distinct ticker set,
    shared for QUOTE_TTL_S; an empty answer (no keys, provider down) is not cached."""
    syms = sorted({str(t).strip().upper() for t in tickers if str(t).strip()})[:QUOTE_MAX]
    if not syms:
        return {"quotes": {}, "feed": None}

    def load() -> Dict[str, Any]:
        from market_data import _get_alpaca_data_feed, fetch_alpaca_snapshots

        snaps = fetch_alpaca_snapshots(syms) or {}
        out: Dict[str, Any] = {}
        for t in syms:
            snap = snaps.get(t)
            if not isinstance(snap, dict):
                continue
            trade = snap.get("latestTrade") or {}
            day = snap.get("dailyBar") or {}
            prev = snap.get("prevDailyBar") or {}
            last = _num(trade.get("p"))
            at = trade.get("t") if isinstance(trade.get("t"), str) else None
            source = "trade"
            if last is None:
                # No trade in the snapshot: the daily bar's close, labelled as such (its `t` is
                # the bar's session start, not a trade time).
                last, at = _num(day.get("c")), day.get("t") if isinstance(day.get("t"), str) else None
                source = "daily_bar"
            if last is None:
                continue
            # Before the open, dailyBar is still the last finished session: that is the base.
            trade_day, bar_day = _trade_day(at), _trade_day(day.get("t"))
            base_bar = day if trade_day and bar_day and trade_day > bar_day else prev
            base = _num(base_bar.get("c"))
            # A gap exists only once today's session has opened (dailyBar is today's bar).
            opened = _num(day.get("o")) if base_bar is prev else None
            out[t] = {"last": round(last, 4), "prev_close": base,
                      "chg_pct": round((last - base) / base * 100.0, 2) if base else None,
                      "gap_pct": round((opened - base) / base * 100.0, 2) if base and opened else None, "at": at,
                      "source": source}
        feed = None
        try:
            feed = str(_get_alpaca_data_feed()).strip().lower() or None
        except Exception as _ignored:
            swallowed("api.scans.latest_quotes.load", _ignored)
        return {"quotes": out, "feed": feed}

    key = ("quotes", tuple(syms))
    try:
        res = quote_cache.get(key, load, ttl_s=QUOTE_TTL_S)
    except Exception:
        return {"quotes": {}, "feed": None}
    if not res.get("quotes"):
        quote_cache.clear_key(key)
    return res


SCORE_HISTORY_RUNS = 24  # about eight sessions of full-market scans
score_cache = TTLCache(max_entries=2, name="score_history")



@lru_cache(maxsize=1)
def _score_projection_method():
    """Reuse across unrelated deploys; invalidate when scorer/projection code changes."""
    import hashlib

    from ui.opportunities import HSF_SCORE_VERSION

    root = Path(__file__).resolve().parents[1]
    code = b"".join((root / name).read_bytes() for name in
                    ("ui/results_intelligence.py", "ui/opportunities.py"))
    return f"score-history-2:{HSF_SCORE_VERSION}:{hashlib.sha256(code).hexdigest()[:16]}"

def _score_window(runs):
    """One batch for missing payloads; cached by run version and scoring method.

    Daily snapshots can be overwritten. A new created_at/row_count or score
    method invalidates only that projection; never assume run ID is immutable.
    """
    method = _score_projection_method()

    stamps = {int(r["id"]): f"{r['created_at']}|{r.get('row_count')}" for r in runs}
    key = (method, tuple(stamps.items()))

    def load():
        from db.scan_score_cache import load_score_rows, load_scores, save_scores
        from ui.results_intelligence import consolidate_scanner_results

        try:
            saved = load_scores(list(stamps), method)
        except Exception as exc:
            swallowed("api.scans.score_cache.read", exc)
            saved = {}
        result = {rid: saved[rid][1] for rid, stamp in stamps.items()
                  if rid in saved and saved[rid][0] == stamp and isinstance(saved[rid][1], dict)}
        missing = [rid for rid in stamps if rid not in result]
        payloads = load_score_rows(missing) if missing else {}
        records = []
        for rid in missing:
            source = payloads.get(rid)
            if source is None or source.get("stamp") != stamps[rid]:
                continue
            raw = source.get("rows")
            if raw is None:
                continue  # database/provider failure is not a permanently empty scan
            try:
                rows = json.loads(raw) if isinstance(raw, str) else raw
                if not isinstance(rows, list):
                    continue
                scores = {o["ticker"]: {"score": o.get("score"), "signals": list(o.get("signals") or []),
                                        "rank": i + 1, "last": _num(o.get("last"))}
                          for i, o in enumerate(consolidate_scanner_results(rows, top_n=None))}
                result[rid] = scores
                records.append({"run_id": rid, "stamp": stamps[rid], "scores": scores})
            except Exception as exc:
                swallowed("api.scans.score_cache.build", exc)
        try:
            save_scores(records, method)
        except Exception as exc:
            swallowed("api.scans.score_cache.write", exc)
        return result

    result = score_cache.get(key, load, ttl_s=float("inf"))
    if len(result) != len(stamps):
        score_cache.clear_key(key)  # retry missing projections; preserve readable points
    return result


def _run_ticker_scores(run_id: int) -> Dict[str, Dict[str, Any]]:
    runs = [r for r in market_runs()[:SCORE_HISTORY_RUNS] if int(r['id']) == int(run_id)]
    return _score_window(runs).get(int(run_id), {}) if runs else {}


def warm_score_history():
    runs = market_runs()[:SCORE_HISTORY_RUNS]
    if runs:
        _score_window(runs)


def score_history(ticker: str, entitlements: Dict[str, bool]) -> Dict[str, Any]:
    """The ticker's HSF Score in each recent full-market scan, oldest first, with the same
    scores as the Scanner. score is None when the ticker wasn't ranked in that scan.
    signals_added names the signals new since the scan before. PreBreakout is Premium."""
    t = ticker.strip().upper()
    early = bool(entitlements.get("can_early_breakout"))
    runs = list(reversed(market_runs()[:SCORE_HISTORY_RUNS]))
    points: List[Dict[str, Any]] = []
    prev: Optional[set] = None
    try:
        window = _score_window(runs)
    except Exception:
        window = {}  # unreadable history remains a gap, never invented zero scores
    for run in runs:
        try:
            if int(run["id"]) not in window:
                continue
            hit = window[int(run["id"])].get(t)
        except Exception:
            continue  # an unreadable run is a gap, not an error
        signals = [s for s in (hit or {}).get("signals", []) if early or s != "prebreakout"]
        added = sorted(set(signals) - prev) if (hit and prev is not None) else []
        points.append({"time": _iso(run["created_at"]), "score": (hit or {}).get("score"),
                       "signals": signals, "signals_added": added})
        prev = set(signals)
    return {"ticker": t, "points": points}


def _pickups(runs: List[Dict[str, Any]], window: Dict[int, Dict[str, Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    """Ticker -> when HSF picked it up: the first scan of its current unbroken run of scans
    (newest-first `runs`), with its price and rank in that scan. A run whose projection is
    missing (unreadable) is skipped, not counted as a gap. open_ended is True when the ticker
    is in every scan of the window, so the pickup was at or before `at`."""
    readable = [r for r in runs if int(r["id"]) in window]
    if not readable:
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for t in window[int(readable[0]["id"])]:
        first = readable[0]
        for run in readable[1:]:
            if t not in window[int(run["id"])]:
                break
            first = run
        hit = window[int(first["id"])][t]
        out[t] = {"at": _iso(first["created_at"]), "price": _num(hit.get("last")),
                  "rank": hit.get("rank"), "open_ended": first is readable[-1] and len(readable) > 1}
    return out


def pickups() -> Dict[str, Dict[str, Any]]:
    """When HSF picked up each ticker in the latest full-market scan (see _pickups).
    Empty when there is no scan or the history can't be read."""
    runs = market_runs()[:SCORE_HISTORY_RUNS]
    if not runs:
        return {}

    def load():
        window = _score_window(runs)
        if int(runs[0]["id"]) not in window:
            raise RuntimeError("latest scan projection unavailable")  # not cached; retried next call
        return _pickups(runs, window)

    stamps = tuple(f"{r['id']}|{r['created_at']}|{r.get('row_count')}" for r in runs)
    try:
        res = _cached(("pickups", stamps), load, ttl_s=RUN_TTL_S)
    except Exception as exc:
        swallowed("api.scans.pickups", exc)
        return {}
    return res if isinstance(res, dict) else {}


def et_scan_label(stamp: Any, *, with_day: bool = True) -> Optional[str]:
    """'9:35 AM ET Thu Nov 12' (or '9:35 AM ET') for a scan time; None when unreadable."""
    from analytics.market_calendar import ET

    try:
        ts = stamp if isinstance(stamp, dt.datetime) else dt.datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=dt.timezone.utc)
    et = ts.astimezone(ET)
    label = f"{et.hour % 12 or 12}:{et.minute:02d} {'AM' if et.hour < 12 else 'PM'} ET"
    return f"{label} {et:%a %b} {et.day}" if with_day else label


def pickup_text(p: Optional[Dict[str, Any]]) -> Optional[str]:
    """One plain fact for Ask HSF: when and where HSF picked the stock up."""
    when = et_scan_label((p or {}).get("at"))
    if not when:
        return None
    text = (f"in every HSF scan since at least the {when} scan" if p.get("open_ended")
            else f"first picked up by HSF in the {when} scan")
    if p.get("price") is not None:
        text += f" at ${float(p['price']):.2f}"
    if p.get("rank") is not None:
        text += f" (rank #{int(p['rank'])} then)"
    spotted = et_scan_label(p.get("spotted_at"), with_day=False)
    if spotted:
        text += f"; Day Trader's Moving now spotted it at {spotted}"
        if p.get("spotted_price") is not None:
            text += f" at ${float(p['spotted_price']):.2f}"
    return text


def pickup_for(ticker: Any) -> Optional[Dict[str, Any]]:
    try:
        t = str(ticker or "").strip().upper()
        p = pickups().get(t)
        if p:
            try:  # Day Trader's Moving now may have spotted it earlier that day (display only)
                from api.moving_now import with_spotted

                p = with_spotted({t: p})[t]
            except Exception as exc:
                swallowed("api.scans.spotted", exc)
        return p
    except Exception as exc:
        swallowed("api.scans.pickup_for", exc)
        return None


def daily_indicator_evidence(bars):
    """Evaluate displayed chart bars without fetching or mixing scan snapshots."""
    if not bars:
        return None
    import pandas as pd

    from scan.rsi_screen import indicator_evidence

    frame = pd.DataFrame(bars).rename(columns={"close": "Close", "volume": "Volume"})
    frame.index = pd.to_datetime(frame["date"])
    volume = None
    if len(frame) >= 21 and "Volume" in frame:
        history = pd.to_numeric(frame["Volume"].iloc[-21:-1], errors="coerce")
        latest = _num(frame["Volume"].iloc[-1])
        average = _num(history.mean()) if history.notna().all() else None
        if latest is not None and average is not None and average > 0:
            volume = latest / average
    return indicator_evidence(frame, relative_volume=volume)
