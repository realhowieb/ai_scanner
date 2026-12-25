"""Per-setup track record for the named rules-based setups (scan.setups).

Pipeline (all best-effort, owned by the scheduled cron):
  1. record_latest_run(): after each research scan, tag every saved row with the setups it
     matches and store the first sighting per (ticker, setup, ET day) in setup_observations.
  2. score_pending(): once a sighting's 5-session window has closed, fill its outcome with the
     SAME scoring the Scanner track record uses (analytics.signal_outcomes.score_signal).
  3. summarize(): per setup, honest plain numbers: picks, hit rate (reached +4% within 5 days),
     average and median 5-day move, vs SPY, share up, and the worst 5% of picks. Setups with
     fewer than MIN_PICKS matured picks are marked too early. Ordered by number of picks,
     never by results.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from scan.setups import RULES_VERSION, SETUP_IDS, SETUPS, merge

log = logging.getLogger(__name__)

HIT_MFE = 0.04          # "reached +4%": best high within 5 sessions at least 4% above entry
MIN_PICKS = 30          # matured picks before a setup's numbers are shown as evidence
WORST_PCTL = 0.05
DIP_SMALL = 0.04        # "dipped 4%": lowest low within 5 sessions at least 4% under entry
DIP_BIG = 0.08


def _et_day(ts: Any) -> Optional[dt.date]:
    try:
        from analytics import market_calendar as mc

        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=dt.timezone.utc)
        return ts.astimezone(mc.ET).date()
    except Exception:  # noqa: BLE001
        return None


def _num(v: Any) -> Optional[float]:
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def sightings_from_rows(rows: Sequence[Dict[str, Any]], *, run_id: Any, created_at: Any,
                        recomputed: bool = False) -> List[Dict[str, Any]]:
    """One sighting per (ticker, matched setup) in one saved run's rows."""
    day = _et_day(created_at)
    if day is None:
        return []
    by_ticker: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows or []:
        if not isinstance(r, dict):
            continue
        t = str(r.get("Ticker") or r.get("ticker") or "").strip().upper()
        if t:
            by_ticker.setdefault(t, []).append(r)
    from ui.results_intelligence import _row_to_signal_fields

    out = []
    for t, trs in by_ticker.items():
        try:  # same rule as the Scanner ranking: a likely unadjusted split is not a setup
            if any(_row_to_signal_fields(r)["split_suspect"] for r in trs):
                continue
        except Exception:  # noqa: BLE001
            pass
        price = next((_num(r.get("Last")) for r in trs if _num(r.get("Last"))), None)
        for s in merge(trs):
            out.append({"ticker": t, "setup": s["id"], "entry_day": day, "first_seen_at": created_at,
                        "run_id": run_id, "scan_price": price, "rules_version": RULES_VERSION,
                        "recomputed": recomputed})
    return out


def _run_rows(run_id: int) -> List[Dict[str, Any]]:
    from ui.market_scans import _run_df_uncached

    df = _run_df_uncached(int(run_id))
    return [] if df is None or getattr(df, "empty", True) else df.to_dict(orient="records")


def record_run(run: Dict[str, Any], *, recomputed: bool = False) -> int:
    if run.get("id") is None or run.get("created_at") is None:
        return 0
    from db.setup_observations import insert_sightings

    rows = sightings_from_rows(_run_rows(int(run["id"])), run_id=int(run["id"]),
                               created_at=run["created_at"], recomputed=recomputed)
    return insert_sightings(rows)


def record_latest_run() -> int:
    """Tag the latest full-market run. Idempotent (first sighting per day wins). 0 on failure."""
    try:
        from analytics.opportunity_freeze import market_runs

        runs = market_runs(limit=5)
        return record_run(runs[0]) if runs else 0
    except Exception as exc:  # noqa: BLE001
        log.warning(json.dumps({"event": "setup_record_failed", "exception_type": type(exc).__name__}))
        return 0


def score_pending(max_rows: int = 1500) -> int:
    """Fill settled outcomes for setup sightings. Returns rows written."""
    from analytics.signal_outcomes import BENCHMARK, complete_session_bars, score_signal, should_write_empty
    from db.setup_observations import list_pending, save_outcome

    pending = list_pending(limit=max_rows)
    if not pending:
        return 0
    symbols = sorted({str(p["ticker"]).upper() for p in pending})
    try:
        from data.price_alpaca import download_multi_alpaca

        bars = download_multi_alpaca(sorted(set(symbols) | {BENCHMARK}), period="200d", interval="1d",
                                     prepost=False, timeout_s=25.0) or {}
    except Exception:  # noqa: BLE001
        return 0
    bars = {k: complete_session_bars(v) for k, v in bars.items()}
    bench = bars.get(BENCHMARK)
    saved = 0
    for p in pending:
        sym = str(p["ticker"]).upper()
        b = bars.get(sym)
        if b is None:
            b = bars.get(sym.replace("-", "."))
        day = p["entry_day"]
        outcome = score_signal(b, day) if b is not None else None
        if outcome is None:
            if not should_write_empty(b, dt.datetime.combine(day, dt.time(21), tzinfo=dt.timezone.utc)):
                continue
            outcome = {k: None for k in ("return_1d", "return_3d", "return_5d", "mfe_5d", "mae_5d")}
        b5 = None
        if outcome.get("return_5d") is not None and bench is not None:
            sb = score_signal(bench, day)
            b5 = sb.get("return_5d") if sb else None
        try:
            if save_outcome(int(p["id"]), outcome, b5):
                saved += 1
        except Exception:  # noqa: BLE001
            continue
    return saved


def _pctl(sorted_vals: List[float], q: float) -> Optional[float]:
    if not sorted_vals:
        return None
    pos = (len(sorted_vals) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def _metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    matured = [r for r in rows if _num(r.get("return_5d")) is not None]
    r5 = sorted(_num(r["return_5d"]) for r in matured)
    mfe = [_num(r.get("mfe_5d")) for r in matured if _num(r.get("mfe_5d")) is not None]
    mae = sorted(_num(r.get("mae_5d")) for r in matured if _num(r.get("mae_5d")) is not None)
    win_mae = sorted(_num(r.get("mae_5d")) for r in matured
                     if _num(r.get("mae_5d")) is not None and _num(r["return_5d"]) > 0)
    excess = [_num(r["return_5d"]) - _num(r["benchmark_return_5d"]) for r in matured
              if _num(r.get("benchmark_return_5d")) is not None]
    n = len(r5)

    def pct(v: Optional[float]) -> Optional[float]:
        return None if v is None else round(v * 100, 2)

    days = sorted({r["entry_day"] for r in rows if r.get("entry_day")})
    return {
        "picks": len(rows),
        "matured": n,
        "pending": len(rows) - n,
        "recomputed": sum(1 for r in rows if r.get("recomputed")),
        "enough_data": n >= MIN_PICKS,
        "hit_rate": pct(sum(1 for v in mfe if v >= HIT_MFE) / len(mfe)) if mfe else None,
        "avg_return_5d": pct(sum(r5) / n) if n else None,
        "median_return_5d": pct(_pctl(r5, 0.5)),
        "avg_vs_spy_5d": pct(sum(excess) / len(excess)) if excess else None,
        "up_rate": pct(sum(1 for v in r5 if v > 0) / n) if n else None,
        "worst_5pct": pct(_pctl(r5, WORST_PCTL)),
        "worst": pct(r5[0]) if r5 else None,
        "dip_median": pct(_pctl(mae, 0.5)),
        "dip_4_rate": pct(sum(1 for v in mae if v <= -DIP_SMALL) / len(mae)) if mae else None,
        "dip_8_rate": pct(sum(1 for v in mae if v <= -DIP_BIG) / len(mae)) if mae else None,
        "winner_dip_p80": pct(_pctl(win_mae, 0.2)),
        "first_day": days[0].isoformat() if days else None,
        "last_day": days[-1].isoformat() if days else None,
    }


_HIDDEN = ("hit_rate", "avg_return_5d", "median_return_5d", "avg_vs_spy_5d", "up_rate",
           "worst_5pct", "worst", "dip_median", "dip_4_rate", "dip_8_rate", "winner_dip_p80")
CONDITIONS = (("trending_up", "Trending up"), ("choppy", "Choppy"), ("risk_off", "Risk-off"))


def _hide_thin(m: Dict[str, Any]) -> Dict[str, Any]:
    if not m["enough_data"]:  # too few matured picks: show the count, not the numbers
        for k in _HIDDEN:
            m[k] = None
    return m


def _by_condition(rows: List[Dict[str, Any]], condition_of: Callable[[Any], Optional[str]]) -> List[Dict[str, Any]]:
    """The setup's record split by the market condition at the close before each pick."""
    groups: Dict[str, List[Dict[str, Any]]] = {k: [] for k, _ in CONDITIONS}
    for r in rows:
        try:
            c = condition_of(r.get("entry_day"))
        except Exception:  # noqa: BLE001
            c = None
        if c in groups:
            groups[c].append(r)
    out = []
    for key, label in CONDITIONS:
        m = _hide_thin(_metrics(groups[key]))
        out.append({"condition": key, "label": label,
                    **{k: m[k] for k in ("picks", "matured", "enough_data", "avg_return_5d", "avg_vs_spy_5d",
                                         "up_rate", "hit_rate")}})
    return out


def summarize(rows: Iterable[Dict[str, Any]],
              condition_of: Optional[Callable[[Any], Optional[str]]] = None) -> Dict[str, Any]:
    """Per-setup metrics over sightings rows (see module docstring). With ``condition_of``
    (day -> market condition key) each setup also gets ``by_condition``."""
    groups: Dict[str, List[Dict[str, Any]]] = {i: [] for i in SETUP_IDS}
    for r in rows or []:
        if r.get("setup") in groups:
            groups[r["setup"]].append(r)
    out = []
    for s in SETUPS:
        m = _hide_thin(_metrics(groups[s["id"]]))
        extra = {"by_condition": _by_condition(groups[s["id"]], condition_of)} if condition_of else {}
        out.append({"id": s["id"], "name": s["name"], "summary": s["summary"],
                    "rules": [label for label, _ in s["rules"]], **m, **extra})
    out.sort(key=lambda g: (-g["matured"], -g["picks"], SETUP_IDS.index(g["id"])))
    return {"rules_version": RULES_VERSION, "min_picks": MIN_PICKS, "hit_threshold_pct": HIT_MFE * 100,
            "horizon_days": 5, "setups": out}


_CACHE = None
CACHE_TTL_S = 1800


def public_setups() -> Dict[str, Any]:
    """Definitions + per-setup record, cached for every visitor (matured rows are at least
    a week old, so the record is delayed by construction)."""
    global _CACHE
    from api.today import TTLCache
    from db.setup_observations import fetch_all

    if _CACHE is None:
        _CACHE = TTLCache(2, name="setup_record")

    def load() -> Dict[str, Any]:
        condition_of = None
        try:
            from api.market_condition import condition_of as lookup
            from api.market_condition import labels_by_day

            labels = labels_by_day()
            condition_of = lookup(labels) if labels else None
        except Exception:  # noqa: BLE001 - the split is extra; the record still loads
            condition_of = None
        out = summarize(fetch_all(RULES_VERSION), condition_of)
        out["generated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
        return out

    return _CACHE.get("record", load, ttl_s=CACHE_TTL_S, stale_s=6 * 3600)
