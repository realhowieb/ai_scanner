"""Market pages for API clients: earnings (P1-68), Market Brief (P1-69) and
the Day Trader snapshot (P1-70). Each reuses the web page's data code; plan
gates are applied by the routes in api.main.
"""
from __future__ import annotations

import datetime as dt
import re
from typing import Any, Dict, List, Optional, Sequence

from utils.swallowed import swallowed

MAX_EARNINGS_DAYS = 30


def earnings(days: int, tickers: Optional[Sequence[str]] = None,
             today: Optional[dt.date] = None) -> List[Dict[str, Any]]:
    """Upcoming earnings in the next `days` days (DB only, like the web's
    'Earnings this week' panel), optionally only for `tickers`."""
    from db.earnings import fetch_earnings_this_week

    today = today or dt.datetime.now(dt.timezone.utc).date()
    wanted = {t.strip().upper().replace(".", "-") for t in tickers or [] if t.strip()}
    out = []
    for r in fetch_earnings_this_week(days_ahead=int(days)) or []:
        sym = str(r.get("symbol") or "").strip().upper()
        if not sym or (wanted and sym not in wanted and sym.replace("-", ".") not in wanted):
            continue
        d = r.get("earnings_date")
        if isinstance(d, dt.datetime):
            d = d.date()
        out.append({"ticker": sym, "earnings_date": d.isoformat() if isinstance(d, dt.date) else None,
                    "days_until": (d - today).days if isinstance(d, dt.date) else None,
                    "time": (str(r.get("earnings_time")).strip().lower() or None) if r.get("earnings_time") else None})
    out.sort(key=lambda x: (x["days_until"] if x["days_until"] is not None else 10_000, x["ticker"]))
    return out


# ---- Market Brief (P1-69) ------------------------------------------------------------------------
BRIEF_TTL_S = 300   # the web caches the brief for 5 minutes too
BRIEF_STALE_S = 6 * 3600  # past 5 minutes, serve the last brief and rebuild it in the background


def _brief_core() -> Optional[Dict[str, Any]]:
    """The user-independent brief (ui.market_brief._compute_brief, the web's builder)
    plus opportunities compared with the previous snapshot, read-only: the API never
    writes opportunity snapshots or research rows (the web page does that)."""
    from api.today import _cached

    def load():
        from ui.market_brief import _base_ticker, _compute_brief, _market_phase

        data = _compute_brief()
        if not data:
            return None
        compared: List[Dict[str, Any]] = []
        has_previous = False
        try:
            from ui.opportunities import build_opportunities, compare_opportunities

            opps = build_opportunities(data, base_ticker=_base_ticker, top_n=5)
            previous = None
            try:
                from db.opportunity_snapshots import load_previous_opportunity_snapshot

                prev = load_previous_opportunity_snapshot(data.get("snapshot_time"), context="market_brief")
                previous = prev.get("opportunities") if prev else None
            except Exception:
                previous = None
            has_previous = previous is not None
            compared = compare_opportunities(opps, previous)
        except Exception:
            compared = []
        radar = _scan_radar()
        if radar is not None:
            compared, has_previous = radar
        return {"data": data, "compared": compared, "has_previous": has_previous, "phase": _market_phase()}

    return _cached("brief", load, ttl_s=BRIEF_TTL_S, stale_s=BRIEF_STALE_S)


RADAR_N = 5


def _scan_radar() -> Optional[tuple]:
    """The Radar's top names with the Scanner's HSF Scores: the latest saved market run's
    ranked opportunities, each compared with its score and rank in the run before.

    The Brief's own opportunity list scores only the few names in its top-5 signal lists,
    so a ticker read lower there than in the Scanner for the same scan (CCC 50 vs 77).
    None when no saved run is available, and the Brief's list stands."""
    try:
        from api.scans import run_opportunities
        from api.today import market_runs
        from ui.opportunities import compare_opportunities

        runs = market_runs()
        if not runs:
            return None
        current = run_opportunities(int(runs[0]["id"]))[:RADAR_N]
        if not current:
            return None
        previous = run_opportunities(int(runs[1]["id"])) if len(runs) > 1 else None
        prev_rank = {str(o.get("ticker") or "").upper(): i + 1 for i, o in enumerate(previous or [])}
        compared = compare_opportunities(current, previous)
        for i, o in enumerate(compared):
            o["rank"] = i + 1
            o["previous_rank"] = prev_rank.get(str(o.get("ticker") or "").upper())
        return compared, previous is not None
    except Exception:
        return None


_EARN_FLAG = re.compile(r"^\s*(\S+)\s*(?:⚠️\s*E(\d+)d)?\s*$")


def _split_flag(label: Any) -> tuple:
    """'MSFT ⚠️E3d' (the digest's earnings flag) -> ('MSFT', 3); 'MSFT' -> ('MSFT', None)."""
    m = _EARN_FLAG.match(str(label or ""))
    if not m:
        return str(label or "").strip(), None
    return m.group(1), int(m.group(2)) if m.group(2) else None


def _brief_freshness(snapshot_time: Any) -> Dict[str, Any]:
    """Freshness for the Brief's scan, with the run's own market-data and completion
    times (api.today.run_freshness, as Today shows). The Brief data carries only the
    saved time, so without the run its market-data time would always read unavailable."""
    from analytics.data_freshness import describe, timestamp

    try:
        from api.today import market_runs, run_freshness

        saved = timestamp(snapshot_time)
        for run in market_runs()[:5]:
            if saved is not None and timestamp(run.get("created_at")) == saved:
                return run_freshness(run)
    except Exception as _ignored:  # unknown times stay unknown; never fail the Brief
        swallowed("api.market._brief_freshness", _ignored)
    return describe(snapshot_time)


def brief(entitlements: Dict[str, bool]) -> Dict[str, Any]:
    from analytics.data_freshness import describe
    from ui.entitlement_view import redact_prebreakout_rows

    core = _brief_core()
    if not core:
        return {"available": False, "snapshot_time": None, 'freshness': describe(None)}
    d = core["data"]
    early = bool(entitlements.get("can_early_breakout"))
    picks = []
    from analytics.prediction_provenance import customer_opportunity
    for p in (d.get("picks") or []) if early else []:
        p = customer_opportunity(p)
        ticker, edays = _split_flag(p.get("symbol"))
        picks.append({**{k: v for k, v in p.items() if k != "symbol"}, "ticker": ticker, "earnings_days": edays})
    gappers = []
    for g in d.get("gappers") or []:
        ticker, edays = _split_flag(g.get("ticker"))
        gappers.append({"ticker": ticker, "last": g.get("last"), "chg_pct": g.get("chg_pct"),
                        "gap_pct": g.get("gap_pct"), "earnings_days": edays})
    breadth = d.get("breadth")
    return {
        "available": True,
        "snapshot_time": d.get("snapshot_time"),
        'freshness': _brief_freshness(d.get('snapshot_time')),
        "phase": core["phase"],
        "market": [{"label": lbl, "last": last, "chg_pct": chg} for lbl, last, chg in d.get("market_close") or []],
        "breadth": {"advancers": breadth[0], "decliners": breadth[1]} if breadth else None,
        "sectors": [{"sector": s, "chg_pct": c} for s, c in d.get("sectors") or []],
        "opportunities": redact_prebreakout_rows(core["compared"], allowed=early),
        "has_previous_snapshot": core["has_previous"],
        "gappers": gappers,
        "gainers": [{"ticker": t, "chg_pct": c} for t, c in d.get("gainers") or []],
        "losers": [{"ticker": t, "chg_pct": c} for t, c in d.get("losers") or []],
        "golden_crosses": list(d.get("golden") or []),
        "top_breakout_scores": [{"ticker": t, "score": s} for t, s in d.get("top_setups") or []],
        "prebreakout_picks": picks,
        "prebreakout_locked": not early,
        "earnings_today": list(d.get("earnings_today") or []),
    }


# ---- Day Trader (P1-70) --------------------------------------------------------------------------
DT_SOURCES = ("watchlist", "movers", "movers_sp500", "movers_nasdaq", "movers_nyse", "premarket", "postmarket",
              "scan_picks", "megacaps", "custom")
DT_ROWS_TTL_S = 10          # live quotes: shared across users for 10 s (the web refreshes every 15 s while trading)
DT_MOVERS_TTL_S = 120       # the movers screen, as on the web
# Past their TTL, Day Trader lists and quotes are served for this long while one
# background reload runs, so a visitor never waits on the movers screen (~16 s).
DT_MOVERS_STALE_S = 600
DT_ROWS_STALE_S = 45


def _dt_symbols(source: str, custom: Sequence[str], watch: Sequence[str]) -> List[str]:
    from api.today import _cached
    from ui import day_trader as dtm

    if source == "custom":
        return dtm._parse_symbols(",".join(custom), dtm.MAX_SYMBOLS)
    if source == "watchlist":
        return dtm._parse_symbols(",".join(watch), dtm.MAX_SYMBOLS)
    if source == "megacaps":
        return dtm._parse_symbols(dtm.MEGA_CAPS)
    universes = {"movers": None, "movers_sp500": dtm._sp500_universe,
                 "movers_nasdaq": dtm._nasdaq_universe, "movers_nyse": dtm._other_listed_universe}
    loaders = {
        **{name: (lambda u=u: _movers_list(u)) for name, u in universes.items()},
        "premarket": lambda: dtm._session_scan_symbols("premarket"),
        "postmarket": lambda: dtm._session_scan_symbols("postmarket"),
        "scan_picks": lambda: dtm._scan_pick_symbols(),
    }
    return list(_cached(("dt_source", source), loaders[source], ttl_s=DT_MOVERS_TTL_S,
                        stale_s=DT_MOVERS_STALE_S) or [])


def _movers_list(universe_fn) -> List[str]:
    """One movers list. In the regular session every list is cut from one shared
    whole-market pass (DT_MOVERS_TTL_S, stale-while-reloading like the lists), so the
    S&P 500, NASDAQ and NYSE lists cost no extra Alpaca calls. Before the open each
    list ranks its own pre-market gappers, as before."""
    from api.today import _cached
    from market_data import premarket_session_date
    from ui import day_trader as dtm

    if premarket_session_date() is not None:
        return dtm._top_movers_symbols(universe=universe_fn() if universe_fn else None)
    try:
        scored = _cached("dt_movers_scored", lambda: dtm._movers_scored([], rows=dt_universe_rows()),
                         ttl_s=DT_MOVERS_TTL_S, stale_s=DT_MOVERS_STALE_S) or []
    except Exception:
        return []
    if universe_fn is None:
        return dtm._rank_movers(scored)
    members = universe_fn()
    # No universe file (e.g. other_listed.txt missing): fall back to the whole market, as before.
    return dtm._rank_movers(scored, members=members) if members else dtm._rank_movers(scored)


# The snapshot fields the movers ranking and Moving now read; the rest of each
# whole-market row is dropped so the shared pass stays small in memory.
DT_UNIVERSE_FIELDS = ("ticker", "last", "previous_close", "volume", "chg_pct", "gap_pct", "rvol",
                      "vs_vwap_pct", "trade_ts", "day_range")


def dt_universe_rows() -> List[Dict[str, Any]]:
    """One whole-market snapshot pass (regular session), slimmed, shared by the movers
    lists and Moving now (DT_MOVERS_TTL_S, stale-while-reloading)."""
    from api.today import _cached
    from market_data import build_day_trader_metrics
    from ui import day_trader as dtm

    def load():
        rows = build_day_trader_metrics(dtm._movers_universe(), with_rvol=False) or []
        return [{k: r.get(k) for k in DT_UNIVERSE_FIELDS} for r in rows]

    return _cached("dt_universe_rows", load, ttl_s=DT_MOVERS_TTL_S, stale_s=DT_MOVERS_STALE_S) or []


DT_EARNINGS_DAYS = 3        # tag names that report today through 3 days out
DT_EARNINGS_TTL_S = 1800


def _earn_key(sym: Any) -> str:
    return str(sym or "").strip().upper().replace(".", "-")


def dt_earnings_map(today: dt.date, fetch=None) -> Dict[str, Dict[str, Any]]:
    """{ticker: {earnings_date, earnings_time, earnings_days}} for names reporting from `today`
    (the ET market date) through DT_EARNINGS_DAYS out. DB only; an outage gives {}."""
    if fetch is None:
        from db.earnings import fetch_earnings_this_week as fetch
    try:
        raw = fetch(days_ahead=DT_EARNINGS_DAYS, start=today) or []
    except Exception:
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for r in raw:
        d = r.get("earnings_date")
        if isinstance(d, dt.datetime):
            d = d.date()
        key = _earn_key(r.get("symbol"))
        if not key or not isinstance(d, dt.date) or key in out:
            continue
        t = str(r.get("earnings_time") or "").strip().lower()
        out[key] = {"earnings_date": d.isoformat(), "earnings_time": t if t in ("bmo", "amc") else None,
                    "earnings_days": (d - today).days}
    return out


def _dt_earnings(now: dt.datetime) -> Dict[str, Dict[str, Any]]:
    from api.scans import _et_date
    from api.today import _cached

    today = _et_date(now)
    return _cached(("dt_earnings", today.isoformat()), lambda: dt_earnings_map(today),
                   ttl_s=DT_EARNINGS_TTL_S) or {}


DT_BENCHMARK = "SPY"


def vs_spy(chg_pct: Any, spy_chg_pct: Any) -> Optional[float]:
    """Today's move minus SPY's, percentage points (display only; the DT score ignores it)."""
    try:
        if chg_pct is None or spy_chg_pct is None:
            return None
        return round(float(chg_pct) - float(spy_chg_pct), 2)
    except (TypeError, ValueError):
        return None


def day_trader(source: str, custom: Sequence[str] = (), watch: Sequence[str] = ()) -> Dict[str, Any]:
    """The web's Day Trader table: live Alpaca snapshot metrics for the source's
    symbols, with the day-trade score; plus the market state."""
    from analytics.day_trade_display import enrich_row, rank_key
    from api.today import _cached
    from ui import day_trader as dtm

    symbols = _dt_symbols(source, custom, watch)
    state = _cached("dt_state", lambda: dtm.market_state(clock_is_open=dtm._fetch_clock_is_open()), ttl_s=60,
                    stale_s=300)
    rows: List[Dict[str, Any]] = []
    if symbols:
        def load():
            from market_data import build_day_trader_metrics

            # SPY rides in the same snapshot so "vs SPY" compares like with like
            # (same moment, same session rules, pre-market included).
            return build_day_trader_metrics(list(symbols) + ([DT_BENCHMARK] if DT_BENCHMARK not in symbols else [])) or []

        now = dt.datetime.now(dt.timezone.utc)
        earn = _dt_earnings(now)
        raw = _cached(("dt_rows", tuple(symbols)), load, ttl_s=DT_ROWS_TTL_S, stale_s=DT_ROWS_STALE_S) or []
        spy_chg = next((r.get("chg_pct") for r in raw if r.get("ticker") == DT_BENCHMARK), None)
        wanted = set(symbols)
        raw = [r for r in raw if r.get("ticker") in wanted]
        rows = sorted(({**enrich_row(r, state, now), **earn.get(_earn_key(r.get("ticker")), {}),
                        "vs_spy_pct": vs_spy(r.get("chg_pct"), spy_chg)}
                       for r in raw), key=rank_key)
    flagged = [r for r in rows if r.get("quote_flags")]
    bullish = [r for r in rows if r.get("dt_direction") == "bullish" and not r.get("quote_flags")]
    bearish = [r for r in rows if r.get("dt_direction") == "bearish" and not r.get("quote_flags")]
    return {"state": state, "source": source, "symbols": symbols, "missing": max(0, len(symbols) - len(rows)),
            "as_of": dt.datetime.now(dt.timezone.utc), "spy_chg_pct": spy_chg if symbols else None,
            "summary": {"strong": sum(1 for r in rows if r.get("dt_quality") == "strong"),
                        "developing": sum(1 for r in rows if r.get("dt_quality") == "developing"),
                        "flagged": len(flagged), "missing": max(0, len(symbols) - len(rows)),
                        "best_long": (bullish[0].get("ticker") if bullish else None),
                        "best_short": (bearish[0].get("ticker") if bearish else None)},
            "rows": rows}


# Keep every movers table warm while the market is open, so the first visitor after a
# quiet spell (or a deploy) isn't the one who waits for the full rebuild (~10 s). The
# four lists share one whole-market pass in the regular session. Each pass stays inside
# DT_MOVERS_STALE_S, so visitors get the stale-while-reloading path at worst. The first
# pass runs shortly after startup, since a deploy empties every cache.
# HSF_DT_KEEP_WARM=0 (or HSF_WARM_DAY_TRADER=0) turns it off.
DT_KEEP_WARM_S = 240
DT_KEEP_WARM_FIRST_S = 20
DT_KEEP_WARM_STATES = ("premarket", "open")
DT_KEEP_WARM_SOURCES = ("movers", "movers_sp500", "movers_nasdaq", "movers_nyse", "scan_picks", "megacaps")


def _keep_warm_enabled() -> bool:
    import os

    return (os.environ.get("HSF_DT_KEEP_WARM", "1").strip() != "0"
            and os.environ.get("HSF_WARM_DAY_TRADER", "1").strip() != "0")


def keep_day_trader_warm_once(now: Optional[dt.datetime] = None) -> bool:
    """One keep-warm pass: rebuild every movers table when the market is in a warm state.
    Uses the clock-free time check, so a closed-market pass makes no network call."""
    import logging

    from ui import day_trader as dtm

    if not _keep_warm_enabled() or dtm.market_state(now) not in DT_KEEP_WARM_STATES:
        return False
    for source in DT_KEEP_WARM_SOURCES:
        try:
            day_trader(source)
        except Exception as e:  # one list failing shouldn't leave the others cold
            logging.getLogger("hsf_api.market").warning("day trader keep-warm %s failed: %s", source,
                                                        type(e).__name__)
    try:  # spot stocks as moves start even while nobody has Day Trader open
        from api.moving_now import moving_now

        moving_now(now=now)
    except Exception as e:
        logging.getLogger("hsf_api.market").warning("moving now keep-warm failed: %s", type(e).__name__)
    return True


def start_day_trader_keep_warm() -> None:
    """Run keep_day_trader_warm_once soon after startup, then every DT_KEEP_WARM_S, on a
    daemon thread (Render only)."""
    import logging
    import os
    import threading
    import time

    if os.environ.get("RENDER", "").strip().lower() != "true" or not _keep_warm_enabled():
        return
    log = logging.getLogger("hsf_api.market")

    def run() -> None:
        delay = DT_KEEP_WARM_FIRST_S
        while True:
            time.sleep(delay)
            delay = DT_KEEP_WARM_S
            try:
                keep_day_trader_warm_once()
            except Exception as e:  # best effort; a visitor builds it instead
                log.warning("day trader keep-warm failed: %s", type(e).__name__)

    threading.Thread(target=run, name="day-trader-keep-warm", daemon=True).start()


PM_GAPPERS_TTL_S = 180      # the whole-market pre-market screen (~7,000 snapshots) reloads every 3 minutes
PM_GAPPERS_STALE_S = 600


def premarket_gappers(limit: int = 25) -> Dict[str, Any]:
    """Today's pre-market gappers over every U.S. common stock (S&P 500, NASDAQ, NYSE and
    the other exchanges; no ETFs): biggest % moves vs
    yesterday's close among names that traded today and clear the pre-market
    dollar-volume floor. Empty outside pre-market (4:00 ET to the open)."""
    from api.today import _cached
    from market_data import _get_alpaca_data_feed, build_premarket_gappers, premarket_session_date
    from ui import day_trader as dtm

    now = dt.datetime.now(dt.timezone.utc)
    day = premarket_session_date(now)
    rows: List[Dict[str, Any]] = []
    if day is not None:
        rows = _cached(("pm_gappers", day.isoformat()),
                       lambda: build_premarket_gappers(dtm._movers_universe(), limit=40),
                       ttl_s=PM_GAPPERS_TTL_S, stale_s=PM_GAPPERS_STALE_S) or []
    return {"active": day is not None, "as_of": now, "feed": _get_alpaca_data_feed(),
            "rows": [{k: v for k, v in r.items() if k != "market_data_feed"} for r in rows[:limit]]}

def day_trader_sparklines(symbols: Sequence[str]) -> Dict[str, Any]:
    """Latest-session 1-minute closes per symbol for the Day Trader row sparklines.
    Shares the stair-stepper check's minute-bar cache."""
    from analytics.day_trade_display import sparkline
    from api.today import _cached
    from ui.day_trader import _parse_symbols
    from ui.stair_stepper import MAX_CHECK, fetch_recent_minute_bars

    checked = _parse_symbols(",".join(symbols), MAX_CHECK)
    key = tuple(sorted(set(checked)))

    def load() -> Dict[str, Any]:
        bars = _cached(("dt_minute", key), lambda: fetch_recent_minute_bars(checked), ttl_s=DT_MOVERS_TTL_S)
        return {s: sparkline((bars or {}).get(s) or []) for s in checked}

    # Sparklines are a glance: past the TTL, show the last ones while one background reload
    # runs. Only the small series are kept stale; the raw minute bars (shared with the
    # stair-stepper check) stay fresh-only.
    series = _cached(("dt_sparklines", key), load, ttl_s=DT_MOVERS_TTL_S,
                     stale_s=DT_MOVERS_STALE_S) if checked else {}
    return {"checked": checked, "series": {s: (series or {}).get(s) or [] for s in checked}}


def stair_steppers(symbols: Sequence[str], *, window: int, direction: str, r2_min: float,
                   max_pullback_pct: float, min_trend_pct_per_hour: float) -> Dict[str, Any]:
    """The web's Stair-steppers check (P2-26): smooth 1-minute trends."""
    from analytics.stair_step import is_stair_stepper
    from api.today import _cached
    from ui.day_trader import _parse_symbols
    from ui.stair_stepper import MAX_CHECK, build_rows, fetch_recent_minute_bars

    checked = _parse_symbols(",".join(symbols), MAX_CHECK)
    bars = _cached(("dt_minute", tuple(sorted(set(checked)))), lambda: fetch_recent_minute_bars(checked),
                   ttl_s=DT_MOVERS_TTL_S) if checked else {}
    rows = build_rows(bars, checked, window)
    hits = [r for r in rows if is_stair_stepper(r, r2_min=r2_min, direction=direction,
                                                max_pullback_pct=max_pullback_pct,
                                                min_trend_pct_per_hour=min_trend_pct_per_hour)]
    return {"checked": checked, "matches": hits, "all": rows}
