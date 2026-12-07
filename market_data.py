"""
Centralized market data helpers for the AI Scanner.

This module is responsible for talking to Alpaca's Market Data API and returning
a simple, app-friendly structure for latest quotes that can be reused across:
  - price ticker strip
  - market snapshot (SPY / QQQ, etc.)
  - liquidity filters for large universes
  - extended-hours scans (premarket / after-hours)

It is intentionally written to be:
  - resilient (graceful failure and empty results on config/network issues)
  - cache-friendly (Streamlit @st.cache_data wrappers)
  - independent of the scan engine or UI details
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional

try:
    from utils.st_compat import st
except ImportError:  # pragma: no cover - exercised by lean CI/test environments
    class _StreamlitFallback:
        @staticmethod
        def cache_data(*_args, **_kwargs):
            def _decorator(fn):
                return fn

            return _decorator

    st = _StreamlitFallback()  # type: ignore[assignment]

try:
    import requests  # type: ignore
    from requests import exceptions as requests_exc
except ImportError:  # pragma: no cover - requests import failure handled at runtime
    requests = None  # type: ignore
    requests_exc = None  # type: ignore


# ------------------------- Internal config helpers -------------------------


def _get_alpaca_base_urls() -> Dict[str, str]:
    """Return Alpaca config (creds may be None). Resolution lives in
    data.alpaca_config (env-first, guarded secrets) so every reader agrees."""
    from data.alpaca_config import DEFAULT_BASE_URL, DEFAULT_DATA_URL, get_alpaca_config

    cfg = get_alpaca_config()
    if cfg is not None:
        return cfg
    # Preserve this module's historical shape: URLs always present, creds None.
    return {
        "api_key": None,
        "api_secret": None,
        "base_url": DEFAULT_BASE_URL,
        "data_url": DEFAULT_DATA_URL,
    }


def _get_alpaca_headers() -> Optional[Dict[str, str]]:
    """Return Alpaca auth headers if configured, otherwise None."""
    from data.alpaca_config import get_alpaca_headers

    return get_alpaca_headers()


def _get_alpaca_data_feed() -> str:
    from data.alpaca_config import get_alpaca_data_feed

    return get_alpaca_data_feed()


def _alpaca_source(feed: str) -> str:
    return f"alpaca_{str(feed or '').strip().lower() or 'unknown'}"


# ------------------------------- Snapshots ---------------------------------


# Snapshot chunks fetched at once. Four keeps a whole-market screen (~50 calls) well
# inside Alpaca's per-minute request limit while cutting its wait to ~2 s.
SNAPSHOT_WORKERS = 4


@st.cache_data(ttl=30, show_spinner=False)
def fetch_alpaca_snapshots(symbols: List[str], feed: Optional[str] = None) -> Dict[str, dict]:
    """
    Fetch snapshot data for a list of symbols from Alpaca.

    Returns a mapping:
      {
        "AAPL": { ...raw snapshot json... },
        "MSFT": { ... },
        ...
      }

    On any configuration or network error, returns an empty dict.
    """
    # Normalize and deduplicate symbols
    if not symbols:
        return {}

    symbols = [s.upper() for s in dict.fromkeys(symbols).keys()]

    headers = _get_alpaca_headers()
    if headers is None or requests is None:
        # Alpaca not configured or requests missing – caller should treat as "no data"
        return {}

    cfg = _get_alpaca_base_urls()
    url = f"{cfg['data_url']}/v2/stocks/snapshots"
    feed = str(feed or _get_alpaca_data_feed()).strip().lower()

    # Alpaca uses a dot for class shares (BRK.B) while our universe uses Yahoo's
    # dash form (BRK-B). Send the dot form and map responses back — otherwise a
    # single class-share symbol 400s the whole request and every ticker in that
    # chunk silently returns no quote.
    alpaca_syms: List[str] = []
    orig_by_alpaca: Dict[str, str] = {}
    for s in symbols:
        a = s.replace("-", ".")
        alpaca_syms.append(a)
        orig_by_alpaca[a] = s

    # Chunk the symbol list (~100 per call keeps URLs and responses sane) so
    # callers aren't capped by a single request's practical limit. Chunks run a few
    # at a time: one after another, a whole-market screen (~50 chunks) took ~8 s.
    def fetch_chunk(chunk: List[str]) -> Dict[str, dict]:
        try:
            resp = requests.get(
                url,
                headers=headers,
                params={"symbols": ",".join(chunk), "feed": feed},
                timeout=10,
            )
        except requests_exc.RequestException:  # type: ignore[union-attr]
            return {}
        if resp.status_code != 200:
            return {}
        try:
            data = resp.json()
        except ValueError:
            return {}
        return data if isinstance(data, dict) else {}

    chunks = [alpaca_syms[start : start + 100] for start in range(0, len(alpaca_syms), 100)]
    if len(chunks) == 1:
        answers = [fetch_chunk(chunks[0])]
    else:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=min(SNAPSHOT_WORKERS, len(chunks)),
                                thread_name_prefix="alpaca-snap") as pool:
            answers = list(pool.map(fetch_chunk, chunks))
    normalized: Dict[str, dict] = {}
    for data in answers:
        for k, v in data.items():
            if isinstance(v, dict):
                key = orig_by_alpaca.get(k.upper(), k.upper())  # map BRK.B -> BRK-B
                normalized[key] = v

    return normalized


# ------------------------------ Public API ---------------------------------


def _sf(value: object) -> Optional[float]:
    """Best-effort float coercion (None on failure)."""
    try:
        if value is None:
            return None
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def calculate_day_trader_row_audit(row: Dict[str, Any]) -> Dict[str, Any]:
    """Recalculate Day Trader display math from row primitives.

    This is a developer/debug helper. It does not change ranking or rendering;
    it exists so tests and diagnostics can prove displayed values match their
    claimed formulas.
    """
    ticker = str(row.get("ticker") or row.get("Ticker") or "").upper()
    open_px = _sf(row.get("open") if "open" in row else row.get("Open"))
    prev_close = _sf(
        row.get("previous_close")
        if "previous_close" in row
        else row.get("Previous Close")
    )
    last = _sf(row.get("last") if "last" in row else row.get("Last"))
    displayed_gap = _sf(row.get("gap_pct") if "gap_pct" in row else row.get("Gap %"))
    displayed_change = _sf(
        row.get("change_dollar")
        if "change_dollar" in row
        else row.get("Change $")
    )
    vwap = _sf(row.get("vwap") if "vwap" in row else row.get("VWAP"))

    expected_gap = (
        round((open_px - prev_close) / prev_close * 100.0, 2)
        if open_px is not None and prev_close
        else None
    )
    expected_change = (
        round(last - open_px, 2)
        if last is not None and open_px is not None
        else None
    )
    expected_vs_vwap_pct = (
        round((last - vwap) / vwap * 100.0, 2)
        if last is not None and vwap
        else None
    )
    if last is None or vwap is None:
        expected_vwap_state = None
    elif last > vwap:
        expected_vwap_state = "above"
    elif last < vwap:
        expected_vwap_state = "below"
    else:
        expected_vwap_state = "at VWAP"

    gap_difference = (
        round(abs(float(displayed_gap) - float(expected_gap)), 4)
        if displayed_gap is not None and expected_gap is not None
        else None
    )
    change_difference = (
        round(abs(float(displayed_change) - float(expected_change)), 4)
        if displayed_change is not None and expected_change is not None
        else None
    )

    return {
        "ticker": ticker,
        "open": open_px,
        "previous_close": prev_close,
        "last": last,
        "displayed_gap_pct": displayed_gap,
        "expected_gap_pct": expected_gap,
        "gap_difference": gap_difference,
        "gap_pass": bool(gap_difference is not None and gap_difference <= 0.02),
        "displayed_change_dollar": displayed_change,
        "expected_change_dollar": expected_change,
        "change_difference": change_difference,
        "change_pass": bool(change_difference is not None and change_difference <= 0.01),
        "vwap": vwap,
        "expected_vs_vwap_pct": expected_vs_vwap_pct,
        "expected_vwap_state": expected_vwap_state,
        "open_source": row.get("open_source"),
        "previous_close_source": row.get("previous_close_source")
        or row.get("prev_close_source"),
        "vwap_source": row.get("vwap_source"),
        "volume_source": row.get("volume_source"),
        "rvol_source": row.get("rvol_source"),
    }


def build_day_trader_validation_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return formula-validation rows for developer diagnostics/tests."""
    return [calculate_day_trader_row_audit(row) for row in rows or []]


def day_trader_metric_timeframes() -> List[Dict[str, str]]:
    """Document the current Day Trader metric timeframe/source semantics."""
    return [
        {"metric": "Open", "timeframe": "snapshot daily bar", "source": "Alpaca dailyBar.o"},
        {"metric": "Last", "timeframe": "latest snapshot", "source": "Alpaca latestTrade/minuteBar/dailyBar"},
        {"metric": "Change $", "timeframe": "session", "source": "Last - Open"},
        {"metric": "Gap %", "timeframe": "daily/session", "source": "Open vs prevDailyBar.c"},
        {"metric": "ADX", "timeframe": "1d", "source": "daily OHLC bars, ADX(14)"},
        {"metric": "VWAP", "timeframe": "snapshot daily bar", "source": "Alpaca dailyBar.vw"},
        {"metric": "vs VWAP", "timeframe": "latest vs daily VWAP", "source": "Last relative to VWAP"},
        {"metric": "RVOL", "timeframe": "session vs 20 daily bars", "source": "current volume / 20d avg volume"},
        {"metric": "Volume", "timeframe": "snapshot daily bar cumulative", "source": "Alpaca dailyBar.v"},
        {"metric": "SuperTrend", "timeframe": "1d", "source": "daily OHLC bars, SuperTrend(13,2)"},
        {"metric": "EWO", "timeframe": "1d", "source": "daily close bars, SMA(5)-SMA(35)"},
    ]


# ---- Per-symbol cache for the slow-moving daily lookups (Day Trader enrichments) ----
# Average volume, EMA crosses and ATR/Donchian/Bollinger come from daily bars, so they
# barely move during a session. They are cached per symbol for DAILY_ENRICH_TTL_S, so a
# change in the movers list only fetches the new names, and the table's 10-second quote
# refresh never re-downloads daily history. A symbol the provider returned nothing for
# is retried after DAILY_ENRICH_MISS_TTL_S.
DAILY_ENRICH_TTL_S = 1800.0
DAILY_ENRICH_MISS_TTL_S = 300.0
_DAILY_ENRICH_MAX_ENTRIES = 6000
_daily_enrich_cache: Dict[Any, Any] = {}  # (kind, params, SYMBOL) -> (expires at, value or None)
_daily_enrich_lock = threading.Lock()


def clear_daily_enrich_cache() -> None:
    with _daily_enrich_lock:
        _daily_enrich_cache.clear()


def _per_symbol_cached(kind: Any, symbols: List[str], fetch) -> Dict[str, Any]:
    """{SYMBOL: value} for `symbols`, calling fetch(missing) only for symbols not cached.
    fetch returns {SYMBOL: value or None}: None means "fetched, nothing to show" (cached
    like a value); a symbol absent from its answer wasn't fetched and is retried sooner.
    An empty answer (provider down) caches nothing."""
    syms = [str(s).upper() for s in dict.fromkeys(symbols) if str(s).strip()]
    now = time.monotonic()
    out: Dict[str, Any] = {}
    missing: List[str] = []
    with _daily_enrich_lock:
        for sym in syms:
            hit = _daily_enrich_cache.get((kind, sym))
            if hit and now < hit[0]:
                if hit[1] is not None:
                    out[sym] = hit[1]
            else:
                missing.append(sym)
    if not missing:
        return out
    fetched = fetch(missing) or {}
    now = time.monotonic()
    with _daily_enrich_lock:
        if len(_daily_enrich_cache) > _DAILY_ENRICH_MAX_ENTRIES:
            for k in [k for k, (exp, _) in _daily_enrich_cache.items() if now >= exp]:
                _daily_enrich_cache.pop(k, None)
            if len(_daily_enrich_cache) > _DAILY_ENRICH_MAX_ENTRIES:
                _daily_enrich_cache.clear()
        for sym in missing:
            if sym in fetched:
                _daily_enrich_cache[(kind, sym)] = (now + DAILY_ENRICH_TTL_S, fetched[sym])
            elif fetched:
                _daily_enrich_cache[(kind, sym)] = (now + DAILY_ENRICH_MISS_TTL_S, None)
    for sym in missing:
        if fetched.get(sym) is not None:
            out[sym] = fetched[sym]
    return out


def _daily_frames(symbols: List[str], period: str) -> Dict[str, Any]:
    from data.prices import fetch_price_data_parallel

    frames, _skipped = fetch_price_data_parallel(
        [s.upper() for s in symbols],
        period=period, interval="1d", max_workers=4, chunk_size=25,
        timeout_s=10.0, rescue_missing=False, use_cache=True,
    )
    return {str(k).upper(): v for k, v in (frames or {}).items()}


def fetch_avg_daily_volume(
    symbols: List[str],
    lookback: int = 20,
    feed: Optional[str] = None,
) -> Dict[str, float]:
    """Average daily share volume over `lookback` sessions (for RVOL).

    Cached per symbol for 30 minutes because the denominator moves slowly. Returns an
    empty dict when Alpaca isn't configured — callers should treat missing keys as
    "RVOL unavailable" rather than an error.
    """
    if not symbols:
        return {}
    try:
        from data.price_alpaca import download_multi_alpaca
    except Exception:
        return {}
    feed = feed or _get_alpaca_data_feed()

    def fetch(syms: List[str]) -> Dict[str, Optional[float]]:
        try:
            frames = download_multi_alpaca(
                syms,
                period=f"{max(lookback + 5, 25)}d",
                interval="1d",
                prepost=False,
                timeout_s=15.0,
                feed=feed,
            )
        except Exception:
            return {}
        got: Dict[str, Optional[float]] = {}
        for sym, frame in (frames or {}).items():
            avg: Optional[float] = None
            try:
                avg = float(frame["Volume"].tail(lookback).mean())
            except Exception:
                pass
            got[str(sym).upper()] = avg if (avg is not None and avg > 0) else None
        return got

    return _per_symbol_cached(("avg_volume", lookback, feed), symbols, fetch)


def ema_cross_label(frame: Any) -> Optional[str]:
    """Return a short EMA 9/21 cross label ('Golden'/'Death') from daily closes."""
    from scan.indicators import ema_cross_detail

    detail = ema_cross_detail(frame)
    if not detail:
        return None
    return "Golden" if detail["direction"] == "bullish" else "Death"


# Daily-bar enrichments run only for a display-sized symbol set (the Day Trader
# table caps at 150). Anything larger is a screening/universe call that must not
# trigger a universe-wide daily-bar fetch.
_DAILY_ENRICH_MAX = 200


def fetch_ema_crosses(symbols: List[str]) -> Dict[str, str]:
    """Detect fresh daily EMA 9/21 crosses for a symbol list.

    Cached per symbol for 30 minutes, separately from live snapshots, because this
    only needs daily bars and should not add repeated API pressure to the intraday
    monitor.
    """
    # Never fetch daily bars for more than a display-sized set — a hard stop
    # against any path accidentally requesting the whole universe.
    if not symbols or len(symbols) > _DAILY_ENRICH_MAX:
        return {}

    def fetch(syms: List[str]) -> Dict[str, Optional[str]]:
        try:
            frames = _daily_frames(syms, "90d")
        except Exception:
            return {}
        return {sym: ema_cross_label(frame) for sym, frame in frames.items()}

    return _per_symbol_cached(("ema_cross",), symbols, fetch)


def _is_today_bar(stamp) -> bool:
    """True when a daily bar's date is today in New York (an in-progress session)."""
    try:
        import pandas as pd

        ts = pd.Timestamp(stamp)
        ts = ts.tz_convert("America/New_York") if ts.tzinfo else ts
        return ts.date() >= pd.Timestamp.now(tz="America/New_York").date()
    except Exception:
        return False


def _range_metrics(frame) -> Optional[Dict[str, Any]]:
    """Daily technical enrichments for the display-sized Day Trader table."""
    try:
        import pandas as pd

        from scan.indicators import adx, atr, bollinger, donchian, ewo, ewo_pct, supertrend

        if frame is None or "Close" not in getattr(frame, "columns", []):
            return None
        close = pd.to_numeric(frame["Close"], errors="coerce").dropna()
        if len(close) < 25:
            return None
        last = float(close.iloc[-1])
        if last <= 0:
            return None
        indicator_source = str(getattr(frame, "attrs", {}).get("source") or "daily_bars")
        indicator_feed = getattr(frame, "attrs", {}).get("feed")

        try:
            atr_pct = float(atr(frame, 14).iloc[-1]) / last * 100.0
        except Exception:
            atr_pct = None

        # Donchian: position within the 20-day range + fresh-breakout flag
        # (today's high/low vs the *prior* 20-day channel).
        up, lo = donchian(frame, 20)
        u, low_b = float(up.iloc[-1]), float(lo.iloc[-1])
        donch_pos = ((last - low_b) / (u - low_b) * 100.0) if u > low_b else None
        prior_up = float(up.iloc[-2]) if len(up) >= 2 and up.iloc[-2] == up.iloc[-2] else u
        prior_lo = float(lo.iloc[-2]) if len(lo) >= 2 and lo.iloc[-2] == lo.iloc[-2] else low_b
        hi_t = float(pd.to_numeric(frame["High"], errors="coerce").iloc[-1])
        lo_t = float(pd.to_numeric(frame["Low"], errors="coerce").iloc[-1])
        breakout = "up" if hi_t >= prior_up else "down" if lo_t <= prior_lo else None

        # Bollinger %B + squeeze (band-width in its own recent low quantile).
        mid, bu, bl = bollinger(close, 20, 2.0)
        bu_l, bl_l = float(bu.iloc[-1]), float(bl.iloc[-1])
        pctb = ((last - bl_l) / (bu_l - bl_l) * 100.0) if bu_l > bl_l else None
        width = ((bu - bl) / mid * 100.0).dropna()
        squeeze = bool(len(width) >= 20 and float(width.iloc[-1]) <= float(width.tail(100).quantile(0.15)))

        def _finite_latest(series) -> Optional[float]:
            try:
                val = float(series.iloc[-1])
                return val if val == val else None
            except Exception:
                return None

        try:
            adx_val = _finite_latest(adx(frame, 14))
        except Exception:
            adx_val = None

        # ADR: 14-day average daily range in dollars, mean(High - Low) over the last 14
        # completed sessions (today's in-progress bar, if the frame has one, is left out).
        try:
            hi = pd.to_numeric(frame["High"], errors="coerce")
            lo = pd.to_numeric(frame["Low"], errors="coerce")
            day_range = (hi - lo).dropna()
            if len(day_range) and _is_today_bar(frame.index[-1]):
                day_range = day_range.iloc[:-1]
            day_range = day_range.tail(14)
            adr_val = float(day_range.mean()) if len(day_range) >= 10 else None
            if adr_val is not None and not adr_val == adr_val:
                adr_val = None
        except Exception:
            adr_val = None

        try:
            st_frame = supertrend(frame, 13, 2.0)
            st_val = _finite_latest(st_frame["supertrend"])
            st_dir = st_frame["direction"].iloc[-1]
            st_dir = str(st_dir).lower() if pd.notna(st_dir) else None
            if st_dir not in ("green", "red"):
                st_dir = None
        except Exception:
            st_val = None
            st_dir = None

        try:
            ewo_val = _finite_latest(ewo(frame, 5, 35))
        except Exception:
            ewo_val = None
        try:
            ewo_pct_val = _finite_latest(ewo_pct(frame, 5, 35))
        except Exception:
            ewo_pct_val = None

        return {
            "atr_pct": round(atr_pct, 2) if atr_pct is not None else None,
            "donchian_pos": round(donch_pos) if donch_pos is not None else None,
            "donchian_breakout": breakout,
            "bb_pctb": round(pctb) if pctb is not None else None,
            "bb_squeeze": squeeze,
            "adx": round(adx_val, 1) if adx_val is not None else None,
            "adr": round(adr_val, 2) if adr_val is not None else None,
            "adr_period": 14,
            "adx_period": 14,
            "adx_timeframe": "1d",
            "adx_source": indicator_source,
            "adx_feed": indicator_feed,
            "supertrend": round(st_val, 2) if st_val is not None else None,
            "supertrend_direction": st_dir,
            "supertrend_period": 13,
            "supertrend_multiplier": 2.0,
            "supertrend_timeframe": "1d",
            "supertrend_source": indicator_source,
            "supertrend_feed": indicator_feed,
            "ewo": round(ewo_val, 2) if ewo_val is not None else None,
            "ewo_pct": round(ewo_pct_val, 2) if ewo_pct_val is not None else None,
            "ewo_fast": 5,
            "ewo_slow": 35,
            "ewo_timeframe": "1d",
            "ewo_source": indicator_source,
            "ewo_feed": indicator_feed,
        }
    except Exception:
        return None


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_daily_range_metrics(symbols: List[str]) -> Dict[str, Dict[str, Any]]:
    """ATR/Donchian/Bollinger per symbol from daily bars. Cached per symbol like EMA crosses."""
    if not symbols or len(symbols) > _DAILY_ENRICH_MAX:
        return {}

    def fetch(syms: List[str]) -> Dict[str, Optional[Dict[str, Any]]]:
        try:
            frames = _daily_frames(syms, "150d")
        except Exception:
            return {}
        return {sym: _range_metrics(frame) for sym, frame in frames.items()}

    return _per_symbol_cached(("range",), symbols, fetch)


# ------------------------------ Pre-market ---------------------------------
# Before the open Alpaca's snapshot still describes the last regular session:
# dailyBar is yesterday and prevDailyBar the day before, so "today's move" from
# those bars is yesterday's move (the NVAX stale-alert bug, PR #89). Pre-market
# rows measure today's latest trade against yesterday's close instead.

PREMARKET_START_ET = 4 * 60          # 4:00 ET, when extended-hours trading starts
_PM_BARS_TTL_S = 60.0
_pm_bars_cache: Dict[Any, Any] = {}


def _et_date(ts: object):
    """ET calendar date of an ISO timestamp, or None when unknown/unparseable."""
    if not ts:
        return None
    import datetime as _dt
    import re
    from zoneinfo import ZoneInfo

    # Alpaca prints nanoseconds (…T19:59:34.804444297Z); fromisoformat wants at most 6 digits.
    txt = re.sub(r"(\.\d{6})\d+", r"\1", str(ts)).replace("Z", "+00:00")
    try:
        d = _dt.datetime.fromisoformat(txt)
    except ValueError:
        return None
    if d.tzinfo is None:
        return None
    return d.astimezone(ZoneInfo("America/New_York")).date()


def premarket_session_date(now=None):
    """Today's ET date during pre-market (4:00 ET to the open on a trading day), else None."""
    import datetime as _dt

    from analytics import market_calendar as mc

    now = now or _dt.datetime.now(_dt.timezone.utc)
    et = now.astimezone(mc.ET)
    day = et.date()
    if not mc.is_trading_day(day):
        return None
    if et.hour * 60 + et.minute < PREMARKET_START_ET or now >= mc.session_bounds_utc(day)[0]:
        return None
    return day


def _before(bar: object, day) -> bool:
    """True when a snapshot bar is dated (ET) before `day`. Undated bars are not."""
    d = _et_date(bar.get("t")) if isinstance(bar, dict) else None
    return d is not None and d < day


def premarket_quote(snapshot: object, day) -> Optional[Dict[str, Any]]:
    """{last, prev_close, trade_ts} from today's latest pre-market trade, or None.

    None until a trade prints today: a latest trade from an earlier day is last
    night's after-hours print. The previous close is the newest daily bar dated
    before today."""
    if not isinstance(snapshot, dict):
        return None
    trade = snapshot.get("latestTrade") or {}
    if not isinstance(trade, dict) or _et_date(trade.get("t")) != day:
        return None
    prev = None
    for key in ("dailyBar", "prevDailyBar"):
        bar = snapshot.get(key) or {}
        if _before(bar, day):
            prev = _sf(bar.get("c"))
            break
    last = _sf(trade.get("p"))
    if not last or not prev or last <= 0 or prev <= 0:
        return None
    return {"last": last, "prev_close": prev, "trade_ts": trade.get("t")}


def after_hours_move(snapshot: object, prev_close: Optional[float], day) -> Optional[float]:
    """Last night's after-hours move in % (latest trade vs the last close), or None.

    Pre-market before a name's first print today, its latest trade is last
    night's after-hours print. Only a trade dated after 16:00 ET on a day before
    `day` counts; a 15:59 print is the close, not an after-hours move."""
    if not isinstance(snapshot, dict) or not prev_close or prev_close <= 0:
        return None
    trade = snapshot.get("latestTrade") or {}
    if not isinstance(trade, dict):
        return None
    t_day = _et_date(trade.get("t"))
    if t_day is None or t_day >= day:
        return None
    import datetime as _dt
    import re
    from zoneinfo import ZoneInfo

    txt = re.sub(r"(\.\d{6})\d+", r"\1", str(trade.get("t"))).replace("Z", "+00:00")
    try:
        et = _dt.datetime.fromisoformat(txt).astimezone(ZoneInfo("America/New_York"))
    except ValueError:
        return None
    if et.hour < 16:
        return None
    # Only last night's prints: a print from days ago is stale, not an after-hours move.
    bar = snapshot.get("dailyBar") or {}
    if _et_date(bar.get("t") if isinstance(bar, dict) else None) != t_day:
        return None
    last = _sf(trade.get("p"))
    if not last or last <= 0:
        return None
    return round((last - prev_close) / prev_close * 100.0, 2)


def fetch_premarket_volume(symbols: List[str], day, now=None) -> Optional[Dict[str, Dict[str, float]]]:
    """Per symbol: pre-market volume, dollar volume, VWAP, high and low from today's
    1-minute bars since 4:00 ET. None when the bars can't be fetched (callers then
    skip volume filters rather than drop every name). Cached for a minute."""
    import datetime as _dt
    import time as _time

    from analytics import market_calendar as mc

    syms = sorted({str(s).strip().upper() for s in symbols or [] if str(s).strip()})
    if not syms:
        return {}
    key = (day, tuple(syms))
    hit = _pm_bars_cache.get(key)
    if hit and _time.monotonic() - hit[0] < _PM_BARS_TTL_S:
        return hit[1]
    start = _dt.datetime.combine(day, _dt.time(4, 0), tzinfo=mc.ET).astimezone(_dt.timezone.utc)
    try:
        from data.price_alpaca import fetch_minute_bars_multi

        bars = fetch_minute_bars_multi(syms, start.strftime("%Y-%m-%dT%H:%M:%SZ"), max_pages=20)
    except Exception:
        return None
    out: Dict[str, Dict[str, float]] = {}
    for sym, rows in (bars or {}).items():
        vol = dollars = 0.0
        hi: Optional[float] = None
        lo: Optional[float] = None
        for b in rows or []:
            v, c = _sf(b.get("v")) or 0.0, _sf(b.get("c"))
            if c is None:
                continue
            vol += v
            dollars += v * c
            h, l = _sf(b.get("h")) or c, _sf(b.get("l")) or c
            hi = h if hi is None else max(hi, h)
            lo = l if lo is None else min(lo, l)
        if vol > 0:
            out[str(sym).upper()] = {"volume": vol, "dollar_volume": dollars, "vwap": dollars / vol,
                                     "high": hi, "low": lo}
    if len(_pm_bars_cache) > 64:
        _pm_bars_cache.clear()
    _pm_bars_cache[key] = (_time.monotonic(), out)
    return out


# Pre-market dollar-volume floor. The free IEX feed carries a small slice of
# pre-market volume, so its floor is far lower than the consolidated (SIP) one.
PREMARKET_MIN_DOLLAR_VOL = {"iex": 50_000, "sip": 1_000_000}


def build_premarket_gappers(
    symbols: List[str],
    *,
    now=None,
    limit: int = 40,
    min_price: float = 2.0,
    min_abs_pct: float = 2.0,
    min_dollar_volume: Optional[float] = None,
    candidates: int = 150,
) -> List[Dict[str, Any]]:
    """Names gapping before the open, biggest % move vs yesterday's close first.

    Only names with a trade today count. The `candidates` biggest moves get a
    pre-market volume check (1-minute bars since 4:00 ET) and must clear the
    feed's dollar-volume floor. [] outside pre-market. Never raises."""
    day = premarket_session_date(now)
    if day is None or not symbols:
        return []
    feed = _get_alpaca_data_feed()
    snapshots = fetch_alpaca_snapshots(list(symbols), feed=feed)
    moves: List[Dict[str, Any]] = []
    for sym, snap in (snapshots or {}).items():
        q = premarket_quote(snap, day)
        if q is None or q["last"] < min_price:
            continue
        pct = (q["last"] / q["prev_close"] - 1.0) * 100.0
        if abs(pct) < min_abs_pct:
            continue
        moves.append({"ticker": str(sym).upper(), "last": round(q["last"], 2),
                      "previous_close": round(q["prev_close"], 2), "pct": round(pct, 2),
                      "trade_ts": q["trade_ts"]})
    moves.sort(key=lambda r: abs(r["pct"]), reverse=True)
    moves = moves[:candidates]
    vols = fetch_premarket_volume([m["ticker"] for m in moves], day) if moves else {}
    floor = min_dollar_volume if min_dollar_volume is not None else PREMARKET_MIN_DOLLAR_VOL.get(feed, 50_000)
    out: List[Dict[str, Any]] = []
    for m in moves:
        v = (vols or {}).get(m["ticker"])
        if vols is not None and (v is None or v["dollar_volume"] < floor):
            continue  # too thin to trade (skipped only when volume could be checked)
        out.append({**m,
                    "pm_volume": int(v["volume"]) if v else None,
                    "pm_dollar_volume": round(v["dollar_volume"]) if v else None,
                    "pm_vwap": round(v["vwap"], 2) if v else None,
                    "pm_high": round(v["high"], 2) if v and v.get("high") is not None else None,
                    "pm_low": round(v["low"], 2) if v and v.get("low") is not None else None,
                    "market_data_feed": feed})
        if len(out) >= limit:
            break
    return out


def _result_or_empty(future) -> Dict[str, Any]:
    """A side-by-side enrichment's answer; a failed one counts as "no data", like before."""
    try:
        return future.result() or {}
    except Exception:
        return {}


def build_day_trader_metrics(
    symbols: List[str],
    *,
    with_rvol: bool = True,
    now=None,
) -> List[Dict[str, Any]]:
    """Return per-symbol intraday day-trader metrics from Alpaca snapshots.

    One cached snapshot call yields today's move, gap, VWAP, and volume — no
    heavy bar downloads. RVOL layers on a slowly-changing cached average-volume
    lookup. Each row:
      { ticker, open, last, change_dollar, chg_pct, gap_pct, adx, vwap,
        vs_vwap_pct, rvol, volume, supertrend, supertrend_direction, ewo }
    Symbols with no usable price are dropped. Sorted by |chg_pct| descending.

    Pre-market (4:00 ET to the open) the snapshot still holds yesterday's
    session, so rows instead measure today's latest trade against yesterday's
    close, with pre-market volume/VWAP on the display path; names with no
    trade yet today keep a price but no change (row["traded_today"] is False).
    """
    if not symbols:
        return []
    syms = [s.upper() for s in dict.fromkeys(symbols).keys() if str(s).strip()]
    data_feed = _get_alpaca_data_feed()
    snapshots = fetch_alpaca_snapshots(syms, feed=data_feed)
    if not snapshots:
        return []

    # Daily-bar enrichments (RVOL average, EMA cross, ATR/Donchian/Bollinger, pre-market
    # volume) run on the DISPLAY path only. The universe-wide movers *screening* pass
    # (with_rvol=False) scores from snapshots alone and never uses these — fetching daily
    # bars for thousands of tickers there was pure waste and, when Alpaca is slow, a flood
    # of timeouts. They are independent, so they run side by side (a cold watchlist
    # waited ~7 s for them one after another).
    source = _alpaca_source(data_feed)
    pm_day = premarket_session_date(now)
    avg_vol: Dict[str, float] = {}
    ema_crosses: Dict[str, str] = {}
    range_metrics: Dict[str, Dict[str, Any]] = {}
    pm_vols: Dict[str, Any] = {}
    if with_rvol:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=4, thread_name_prefix="dt-enrich") as pool:
            f_avg = pool.submit(fetch_avg_daily_volume, syms, feed=data_feed)
            f_ema = pool.submit(fetch_ema_crosses, syms)
            f_range = pool.submit(fetch_daily_range_metrics, syms)
            f_pm = pool.submit(fetch_premarket_volume, syms, pm_day) if pm_day else None
            avg_vol = _result_or_empty(f_avg)
            ema_crosses = _result_or_empty(f_ema)
            range_metrics = _result_or_empty(f_range)
            pm_vols = _result_or_empty(f_pm) if f_pm is not None else {}

    rows: List[Dict[str, Optional[float]]] = []
    for sym in syms:
        snap = snapshots.get(sym)
        if not isinstance(snap, dict):
            continue
        latest_trade = snap.get("latestTrade") or {}
        minute_bar = snap.get("minuteBar") or {}
        daily_bar = snap.get("dailyBar") or {}
        prev_daily_bar = snap.get("prevDailyBar") or {}

        last = _sf(latest_trade.get("p")) or _sf(minute_bar.get("c")) or _sf(daily_bar.get("c"))
        if last is None:
            continue
        prev_close = _sf(prev_daily_bar.get("c"))
        today_open = _sf(daily_bar.get("o"))
        vwap = _sf(daily_bar.get("vw"))
        volume = _sf(daily_bar.get("v")) or _sf(minute_bar.get("v"))

        close_today = _sf(daily_bar.get("c"))
        chg_pct = ((last - prev_close) / prev_close * 100.0) if prev_close else None
        gap_pct = (
            (today_open - prev_close) / prev_close * 100.0
            if (today_open and prev_close)
            else None
        )
        change_dollar = (last - today_open) if today_open is not None else None
        vs_vwap_pct = ((last - vwap) / vwap * 100.0) if vwap else None
        avg = avg_vol.get(sym)
        rvol = (volume / avg) if (volume and avg) else None
        premarket = pm_day is not None and _before(daily_bar, pm_day)
        traded_today = None
        if premarket:
            # dailyBar is yesterday's session: its close is today's reference and
            # nothing from it (open, VWAP, volume, gap) describes today.
            q = premarket_quote(snap, pm_day)
            traded_today = q is not None
            prev_close = _sf(daily_bar.get("c"))
            pm = pm_vols.get(sym) or {}
            today_open = close_today = gap_pct = change_dollar = rvol = None
            vwap = _sf(pm.get("vwap"))
            volume = _sf(pm.get("volume"))
            chg_pct = ((q["last"] - prev_close) / prev_close * 100.0) if (q and prev_close) else None
            vs_vwap_pct = ((last - vwap) / vwap * 100.0) if (vwap and q) else None
            day_before = _sf(prev_daily_bar.get("c"))
            prior_chg_pct = (
                (prev_close - day_before) / day_before * 100.0 if (prev_close and day_before) else None
            )
            # Before the first print today (IEX has none until ~8:00 ET) show last
            # night's after-hours move instead of a blank row.
            prior_ah_chg_pct = None if q else after_hours_move(snap, prev_close, pm_day)

        row = {
                "ticker": sym,
                "open": round(today_open, 2) if today_open is not None else None,
                "last": round(last, 2),
                "previous_close": round(prev_close, 2) if prev_close is not None else None,
                "change_dollar": (
                    round(change_dollar, 2) if change_dollar is not None else None
                ),
                "chg_pct": round(chg_pct, 2) if chg_pct is not None else None,
                "gap_pct": round(gap_pct, 2) if gap_pct is not None else None,
                "vwap": round(vwap, 2) if vwap is not None else None,
                "vs_vwap_pct": round(vs_vwap_pct, 2) if vs_vwap_pct is not None else None,
                "volume": int(volume) if volume else None,
                "volume_source": source if volume else None,
                "rvol": round(rvol, 2) if rvol is not None else None,
                "rvol_source": (
                    f"{source}_current_vs_20d_{source}_avg" if rvol is not None else None
                ),
                "close_today": round(close_today, 2) if close_today is not None else None,
                "ema_cross": ema_crosses.get(sym),
                "open_source": source if today_open is not None else None,
                "open_feed": data_feed if today_open is not None else None,
                "open_timeframe": "snapshot_daily_bar",
                "last_source": source,
                "last_feed": data_feed,
                "last_timeframe": "latest_trade_or_minute_or_daily_snapshot",
                "prev_close_source": source if prev_close is not None else None,
                "previous_close_source": source if prev_close is not None else None,
                "previous_close_feed": data_feed if prev_close is not None else None,
                "previous_close_timeframe": "previous_completed_regular_session_daily_bar",
                "vwap_source": source if vwap is not None else None,
                "vwap_feed": data_feed if vwap is not None else None,
                "vwap_timeframe": "snapshot_daily_bar",
                "vwap_formula": "provider_supplied_daily_bar_vw",
                "volume_timeframe": "snapshot_daily_bar_session_cumulative",
                "rvol_period": 20,
                "rvol_formula": "current_session_volume / average_daily_volume_20",
                "market_data_feed": data_feed,
                # Latest activity timestamp — lets callers drop stale/delisted
                # names (a delisted ticker's last trade is days/weeks old).
                "trade_ts": latest_trade.get("t") or minute_bar.get("t") or daily_bar.get("t"),
                # ATR% / Donchian / Bollinger (daily). Empty dict when not fetched.
                **(range_metrics.get(sym) or {}),
            }
        if premarket:
            row.update({"session": "premarket", "traded_today": traded_today,
                        # Yesterday's full-session move (close vs the close before it).
                        "prior_session_chg_pct": round(prior_chg_pct, 2) if prior_chg_pct is not None else None,
                        # Last night's after-hours move (latest trade vs yesterday's close)
                        # while no trade has printed today.
                        "prior_ah_chg_pct": prior_ah_chg_pct,
                        "previous_close_timeframe": "last_regular_session_daily_bar",
                        "vwap_timeframe": "premarket_1min_bars", "vwap_formula": "sum(c*v)/sum(v) since 04:00 ET",
                        "volume_timeframe": "premarket_1min_bars_since_0400_et"})
        # DR: today's dollar range (High - Low) and how it compares with the 14-day ADR.
        # Pre-market the daily bar is yesterday's, so there is no range for today yet.
        dh, dl = _sf(daily_bar.get("h")), _sf(daily_bar.get("l"))
        day_range = (dh - dl) if (not premarket and dh is not None and dl is not None and dh >= dl) else None
        adr_now = row.get("adr")
        row["day_range"] = round(day_range, 2) if day_range is not None else None
        row["dr_vs_adr"] = round(day_range / adr_now, 2) if (day_range is not None and adr_now) else None
        row.update(calculate_day_trader_row_audit(row))
        rows.append(row)

    rows.sort(key=lambda r: abs(r["chg_pct"]) if r.get("chg_pct") is not None else -1.0, reverse=True)
    return rows


def get_latest_quotes(
    symbols: List[str],
    session_mode: str = "regular",
) -> Dict[str, Dict[str, Optional[float]]]:
    """
    Return the latest quotes for a list of symbols using Alpaca snapshots.

    Structure:
      {
        "AAPL": {
          "last": 178.23,
          "prev_close": 176.80,
          "volume": 12345678,
        },
        ...
      }

    Notes:
      - `session_mode` is accepted for future use (e.g., premkt/after-hours tuning)
        but currently we always take Alpaca's latestTrade price, which should
        already reflect extended-hours when available.
      - If Alpaca is not configured or returns no data, this function returns {}.
        Callers may layer their own yfinance fallback on top of this.
    """
    if not symbols:
        return {}

    snapshots = fetch_alpaca_snapshots(symbols)
    if not snapshots:
        return {}

    results: Dict[str, Dict[str, Optional[float]]] = {}

    for raw_symbol in symbols:
        sym = raw_symbol.upper()
        snap = snapshots.get(sym)
        if not isinstance(snap, dict):
            continue

        latest_trade = snap.get("latestTrade") or {}
        minute_bar = snap.get("minuteBar") or {}
        daily_bar = snap.get("dailyBar") or {}
        prev_daily_bar = snap.get("prevDailyBar") or {}

        # Determine "last" price preference:
        # - latestTrade.p (most real-time)
        # - else minuteBar.c
        # - else dailyBar.c
        last: Optional[float] = None
        for candidate in (
            latest_trade.get("p"),
            minute_bar.get("c"),
            daily_bar.get("c"),
        ):
            try:
                if candidate is not None:
                    last = float(candidate)
                    break
            except (TypeError, ValueError):
                continue

        # Previous close from prevDailyBar.c, if available
        prev_close: Optional[float] = None
        try:
            if prev_daily_bar.get("c") is not None:
                prev_close = float(prev_daily_bar["c"])
        except (TypeError, ValueError):
            prev_close = None

        # Volume preference: minuteBar.v, else dailyBar.v
        volume: Optional[float] = None
        for candidate in (minute_bar.get("v"), daily_bar.get("v")):
            try:
                if candidate is not None:
                    volume = float(candidate)
                    break
            except (TypeError, ValueError):
                continue

        if last is None:
            # No usable price – skip this symbol
            continue

        results[sym] = {
            "last": last,
            "prev_close": prev_close,
            "volume": volume,
        }

    return results
