"""Named, rules-based setups: plain rules any trader can read and check.

Each setup is a short list of rules over numbers the scan already saves on every
row (Last, PctChange, GapPct, BreakoutPos20D, VolRel20, Trend20D%, Spark10D,
EMACross, IndicatorEvidence). Nothing here is a model or a prediction: a row
matches a setup when every one of its rules passes, and each rule reports the
actual number so the user can see why.

Because the rules only read saved columns, the same code tags live scan rows and
rows of past saved runs (for the per-setup track record). A rule whose input is
missing (older runs, thin history) is "unknown" and the setup does not match.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

RULES_VERSION = "setups-v1"

# Thresholds (one place, named, so the rule text and the check always agree).
BREAKOUT_POS = 0.995        # close within 0.5% of (or at) the 20-day high
BREAKOUT_RVOL = 1.5
PULLBACK_NEAR_SMA10 = 2.0   # % from the 10-day average
PULLBACK_MAX_POS = 0.97     # has pulled back at least 3% from the 20-day high
GAP_MIN = 3.0               # % gap up
GAP_RVOL = 1.5
COIL_POS = 0.97             # within 3% of the 20-day high
COIL_RANGE = 6.0            # 10-day closing range, % of price
COIL_MAX_RVOL = 1.0
OVERSOLD_RSI = 30.0
BOUNCE_RSI_MAX = 50.0


def _num(v: Any) -> Optional[float]:
    try:
        if v is None or isinstance(v, bool):
            return None
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _evidence(row: Dict[str, Any]) -> Dict[str, Any]:
    ev = row.get("IndicatorEvidence")
    return ev if isinstance(ev, dict) else {}


def _spark(row: Dict[str, Any]) -> List[float]:
    s = row.get("Spark10D")
    if not isinstance(s, (list, tuple)):
        return []
    out = [_num(v) for v in s]
    return [v for v in out if v is not None and v > 0]


def _close(row: Dict[str, Any]) -> Optional[float]:
    v = _num(row.get("Last"))
    return v if v is not None and v > 0 else _num(_evidence(row).get("close"))


def _sma50(row: Dict[str, Any]) -> Optional[float]:
    return _num(_evidence(row).get("sma50"))


def _sma10(row: Dict[str, Any]) -> Optional[float]:
    s = _spark(row)
    return sum(s) / len(s) if len(s) >= 10 else None


def _pct(v: Optional[float], digits: int = 1, sign: bool = True) -> Optional[str]:
    if v is None:
        return None
    return f"{v:+.{digits}f}%" if sign else f"{v:.{digits}f}%"


def _x(v: Optional[float]) -> Optional[str]:
    return None if v is None else f"{v:.1f}×"


Rule = Tuple[str, Callable[[Dict[str, Any]], Tuple[Optional[bool], Optional[str]]]]


def _cmp(value: Optional[float], ok: Callable[[float], bool], shown: Optional[str]) -> Tuple[Optional[bool], Optional[str]]:
    return (None, None) if value is None else (bool(ok(value)), shown)


# ---- rules ---------------------------------------------------------------------------------------
def r_at_high(row):
    p = _num(row.get("BreakoutPos20D"))
    return _cmp(p, lambda v: v >= BREAKOUT_POS, None if p is None else f"{p * 100:.1f}% of high")


def r_near_high(row):
    p = _num(row.get("BreakoutPos20D"))
    return _cmp(p, lambda v: COIL_POS <= v, None if p is None else f"{p * 100:.1f}% of high")


def r_off_high(row):
    p = _num(row.get("BreakoutPos20D"))
    return _cmp(p, lambda v: v <= PULLBACK_MAX_POS, None if p is None else f"{(p - 1) * 100:+.1f}% vs high")


def r_rvol(minimum: float):
    def rule(row):
        v = _num(row.get("VolRel20"))
        return _cmp(v, lambda x: x >= minimum, _x(v))
    return rule


def r_quiet_volume(row):
    v = _num(row.get("VolRel20"))
    return _cmp(v, lambda x: x <= COIL_MAX_RVOL, _x(v))


def r_up_today(row):
    v = _num(row.get("PctChange"))
    return _cmp(v, lambda x: x > 0, _pct(v))


def r_above_sma50(row):
    c, s = _close(row), _sma50(row)
    if c is None or s is None:
        return None, None
    return c > s, _pct((c / s - 1) * 100) + " vs 50-day"


def r_trend20_up(row):
    v = _num(row.get("Trend20D%"))
    return _cmp(v, lambda x: x > 0, _pct(v) + " over 20 days" if v is not None else None)


def r_near_sma10(row):
    c, s = _close(row), _sma10(row)
    if c is None or s is None:
        return None, None
    d = (c / s - 1) * 100
    return abs(d) <= PULLBACK_NEAR_SMA10, _pct(d) + " vs 10-day"


def r_gap(row):
    v = _num(row.get("GapPct"))
    return _cmp(v, lambda x: x >= GAP_MIN, _pct(v))


def r_holds_open(row):
    g, c = _num(row.get("GapPct")), _num(row.get("PctChange"))
    if g is None or c is None:
        return None, None
    since_open = ((1 + c / 100) / (1 + g / 100) - 1) * 100
    return since_open >= 0, _pct(since_open) + " since open"


def r_tight_range(row):
    s = _spark(row)
    if len(s) < 10:
        return None, None
    rng = (max(s) - min(s)) / s[-1] * 100
    return rng <= COIL_RANGE, _pct(rng, sign=False) + " range"


def r_ema_cross(row):
    v = row.get("EMACross")
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return False, "No cross today"
    golden = str(v).strip().lower() == "golden"
    return golden, "Crossed today" if golden else "No cross today"


def r_rsi_dipped(row):
    v = _num(_evidence(row).get("prior_5_rsi_low"))
    return _cmp(v, lambda x: x <= OVERSOLD_RSI, None if v is None else f"Low {v:.0f}")


def r_rsi_recovering(row):
    v = _num(_evidence(row).get("rsi_14"))
    if v is None:
        v = _num(row.get("RSI14"))
    return _cmp(v, lambda x: OVERSOLD_RSI < x <= BOUNCE_RSI_MAX, None if v is None else f"RSI {v:.0f}")


def r_up_on_volume(row):
    c, v = _num(row.get("PctChange")), _num(row.get("VolRel20"))
    if c is None or v is None:
        return None, None
    return c > 0 and v >= 1.0, f"{_pct(c)} on {_x(v)}"


SETUPS: List[Dict[str, Any]] = [
    {"id": "breakout", "name": "Breakout", "summary": "Closes at the 20-day high on heavy volume.",
     "rules": [("At or within 0.5% of the 20-day high", r_at_high),
               (f"Volume at least {BREAKOUT_RVOL:g}× its 20-day average", r_rvol(BREAKOUT_RVOL)),
               ("Up on the day", r_up_today)]},
    {"id": "pullback", "name": "Pullback in uptrend", "summary": "An uptrend that has dipped back to its 10-day average.",
     "rules": [("Above the 50-day average", r_above_sma50),
               ("Up over the last 20 days", r_trend20_up),
               (f"Within {PULLBACK_NEAR_SMA10:g}% of the 10-day average", r_near_sma10),
               (f"At least {round((1 - PULLBACK_MAX_POS) * 100):g}% below the 20-day high", r_off_high)]},
    {"id": "gap_and_go", "name": "Gap and go", "summary": "Gaps up and keeps going on strong volume.",
     "rules": [(f"Gaps up {GAP_MIN:g}% or more", r_gap),
               ("Holding above the open", r_holds_open),
               (f"Volume at least {GAP_RVOL:g}× its 20-day average", r_rvol(GAP_RVOL))]},
    {"id": "coiled", "name": "Coiled near high", "summary": "Quiet, tight trading just under the 20-day high.",
     "rules": [(f"Within {round((1 - COIL_POS) * 100):g}% of the 20-day high", r_near_high),
               (f"10-day closing range {COIL_RANGE:g}% or less", r_tight_range),
               ("Volume at or below its 20-day average", r_quiet_volume)]},
    {"id": "golden_cross", "name": "Golden cross", "summary": "The 9-day EMA crosses above the 21-day while above the 50-day.",
     "rules": [("9-day EMA crossed above the 21-day today", r_ema_cross),
               ("Above the 50-day average", r_above_sma50)]},
    {"id": "oversold_bounce", "name": "Oversold bounce", "summary": "RSI was oversold and is now turning up.",
     "rules": [(f"RSI dipped to {OVERSOLD_RSI:g} or below in the last 5 days", r_rsi_dipped),
               (f"RSI now above {OVERSOLD_RSI:g} and at most {BOUNCE_RSI_MAX:g}", r_rsi_recovering),
               ("Up on the day on normal or better volume", r_up_on_volume)]},
]
SETUP_IDS: Tuple[str, ...] = tuple(s["id"] for s in SETUPS)
SETUP_NAMES: Dict[str, str] = {s["id"]: s["name"] for s in SETUPS}


def definitions() -> List[Dict[str, Any]]:
    """Public description of every setup: id, name, one-line summary and rule text."""
    return [{"id": s["id"], "name": s["name"], "summary": s["summary"],
             "rules": [label for label, _ in s["rules"]]} for s in SETUPS]


def check(row: Dict[str, Any], setup: Dict[str, Any]) -> Dict[str, Any]:
    """One setup checked against one scan row: every rule with pass/fail/unknown and its number."""
    rules = []
    for label, fn in setup["rules"]:
        try:
            passed, value = fn(row)
        except Exception:  # noqa: BLE001 - a malformed value is just unknown
            passed, value = None, None
        rules.append({"label": label, "passed": passed, "value": value})
    return {"id": setup["id"], "name": setup["name"], "summary": setup["summary"],
            "matched": all(r["passed"] is True for r in rules), "rules": rules}


def evaluate(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every setup checked against the row (matched or not), in the fixed setup order."""
    if not isinstance(row, dict):
        return []
    return [check(row, s) for s in SETUPS]


def matched(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Only the setups the row matches, with their rule checklists."""
    return [c for c in evaluate(row) if c["matched"]]


def merge(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Matched setups across a ticker's scanner rows (a scan can list a name more than once):
    the first row that matches a setup supplies its checklist; order is the fixed setup order."""
    found: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        for c in matched(r):
            found.setdefault(c["id"], c)
    return [found[i] for i in SETUP_IDS if i in found]
