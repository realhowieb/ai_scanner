"""Deterministic trade plan per result: entry, stop, targets, position size.

Turns a result row the scanner already produced into an actionable plan using
only fields on the row (no network calls): stop distance derives from observed
20-day volatility (clamped to sane bounds), targets are R-multiples, and share
size comes from the user's account size + risk-per-trade percent.

Pure math in build_trade_plan (Mapping in, dict out — unit-testable headless);
rendering is separate and never raises into the results view.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

try:
    from utils.st_compat import st
except Exception:  # pragma: no cover - headless envs; pure math still works
    st = None  # type: ignore[assignment]

MIN_STOP_PCT = 2.0
MAX_STOP_PCT = 8.0
TARGET_R = (1.5, 3.0)


def _num(row: Mapping[str, Any], *keys: str) -> Optional[float]:
    for key in keys:
        if key not in row:
            continue
        try:
            f = float(row[key])
        except (TypeError, ValueError):
            continue
        if f == f:  # not NaN
            return f
    return None


def score_components(row: Mapping[str, Any]) -> Optional[Dict[str, float]]:
    """Decompose a BreakoutScore into its scoring contributions.

    Mirrors scan/breakout's clipped formula; anything not reconstructable from
    the row lands in 'other' so the parts always sum to the printed score.
    """
    score = _num(row, "BreakoutScore")
    if score is None:
        return None

    def clip(v, lo, hi):
        return max(lo, min(hi, v))

    parts: Dict[str, float] = {}
    pct = _num(row, "PctChange")
    if pct is not None:
        parts["Day move"] = clip(pct, -30.0, 30.0)
    t20 = _num(row, "Trend20D%")
    if t20 is not None and t20 > 0:
        parts["Trend 20d"] = clip(t20, 0.0, 50.0) * 0.4
    t10 = _num(row, "Trend10D%")
    if t10 is not None and t10 > 0:
        parts["Trend 10d"] = clip(t10, 0.0, 50.0) * 0.6
    pos = _num(row, "BreakoutPos20D")
    if pos is not None:
        parts["Near 20d high"] = (pos - 0.9) * 50.0
    gap = _num(row, "GapPct")
    if gap is not None:
        parts["Gap"] = clip(gap, -30.0, 30.0) * 0.5
    rv = _num(row, "VolRel20", "RelVol")
    if rv is not None and rv > 0:
        parts["Rel volume"] = (clip(rv, 1.0, 5.0) - 1.0) * 10.0
    if row.get("IsBreakout"):
        parts["Breakout bonus"] = 5.0
    residual = score - sum(parts.values())
    if abs(residual) >= 0.5:
        parts["Other"] = residual
    return {k: round(v, 1) for k, v in parts.items()}


THIN_DOLLAR_VOLUME = 5_000_000.0   # avg daily $ volume below this: fills can be slow and gaps bigger
WIDE_SPREAD_PCT = 0.5              # live ask-bid above this % of price eats into a 2-8% stop
MAX_POSITION_PCT_OF_VOLUME = 1.0   # a position above 1% of a day's dollar volume can move the price
CHASE_R = 0.5                      # don't-chase line: scan price + half the planned risk per share
STOP_BUFFER = 0.003                # a setup stop sits 0.3% under its level ("just under")
TIGHT_ADR = 1.0                    # a stop closer than this many ADRs sits inside a normal day's swing

# Where each named setup is proven wrong (scan.setups ids), in the order they're tried.
SETUP_STOP_RULES = (
    ("breakout", "under the 20-day high it broke out from"),
    ("pullback", "under the 10-day average it's holding"),
    ("gap_and_go", "under today's open (the gap failing)"),
    ("coiled", "under the coil's 10-day low"),
)
VOL_RULE = "half the 20-day volatility"


def _bars(daily: Optional[Sequence[Mapping[str, Any]]]) -> List[Dict[str, float]]:
    """Completed daily bars [{high, low, close}] oldest first; bad rows dropped."""
    out = []
    for b in daily or []:
        try:
            h, lo, c = float(b["high"]), float(b["low"]), float(b["close"])
        except (TypeError, ValueError, KeyError):
            continue
        if h > 0 and lo > 0 and c > 0 and h >= lo:
            out.append({"high": h, "low": lo, "close": c})
    return out


def _spark(row: Mapping[str, Any]) -> List[float]:
    """The scan's last 10 closes (Spark10D), positive numbers only."""
    s = row.get("Spark10D")
    if not isinstance(s, (list, tuple)):
        return []
    vals = [_num({"v": v}, "v") for v in s]
    return [v for v in vals if v is not None and v > 0]


def adr(daily: Optional[Sequence[Mapping[str, Any]]], n: int = 14) -> Optional[float]:
    """Average daily range in dollars over the last n completed sessions (needs 10+)."""
    b = _bars(daily)[-n:]
    return sum(x["high"] - x["low"] for x in b) / len(b) if len(b) >= 10 else None


def setup_level(row: Mapping[str, Any], setup: str, daily: Optional[Sequence[Mapping[str, Any]]] = None) -> Optional[float]:
    """The price that proves a setup wrong, from completed daily bars, falling back to the
    scan row's own columns. None when it can't be worked out."""
    b = _bars(daily)
    if setup == "breakout":
        return max(x["high"] for x in b[-20:]) if len(b) >= 20 else None
    if setup == "pullback":
        closes = [x["close"] for x in b[-10:]]
        if len(closes) < 10:
            closes = _spark(row)
        return sum(closes) / len(closes) if len(closes) >= 10 else None
    if setup == "gap_and_go":
        last, chg, gap = _num(row, "Last", "Close"), _num(row, "PctChange"), _num(row, "GapPct")
        if last is None or chg is None or gap is None:
            return None
        return last / (1 + chg / 100.0) * (1 + gap / 100.0)
    if setup == "coiled":
        if len(b) >= 10:
            return min(x["low"] for x in b[-10:])
        vals = _spark(row)
        return min(vals) if len(vals) >= 10 else None
    return None


def _row_setups(row: Mapping[str, Any]) -> List[Dict[str, Any]]:
    named = row.get("named_setups")
    if isinstance(named, list):
        return [n for n in named if isinstance(n, dict) and n.get("id")]
    try:
        from scan.setups import matched

        return matched(dict(row))
    except Exception:
        return []


def setup_stop(row: Mapping[str, Any], entry: float, daily: Optional[Sequence[Mapping[str, Any]]] = None) -> Dict[str, Any]:
    """Stop placed where the row's named setup is proven wrong.

    Returns {source: "setup"|"volatility", setup, setup_name, level, rule, raw_stop_pct, note}.
    The first setup (in SETUP_STOP_RULES order) with a level under the entry wins; a matched
    setup whose level is at or above the entry means it isn't holding, which is reported."""
    names = {s["id"]: s.get("name") or s["id"] for s in _row_setups(row)}
    failed = None
    for sid, rule in SETUP_STOP_RULES:
        if sid not in names:
            continue
        level = setup_level(row, sid, daily)
        if level is None or level <= 0:
            continue
        if level >= entry:
            failed = failed or {"setup": sid, "setup_name": names[sid], "level": level}
            continue
        stop = level * (1 - STOP_BUFFER)
        return {"source": "setup", "setup": sid, "setup_name": names[sid], "level": level, "rule": rule,
                "raw_stop_pct": (entry - stop) / entry * 100.0, "failed": None}
    return {"source": "volatility", "setup": None, "setup_name": None, "level": None, "rule": VOL_RULE,
            "raw_stop_pct": None, "failed": failed}


def build_trade_plan(
    row: Mapping[str, Any],
    *,
    account_size: float = 10_000.0,
    risk_pct: float = 1.0,
    live_price: Optional[float] = None,
    bid: Optional[float] = None,
    ask: Optional[float] = None,
    live_at: Optional[str] = None,
    daily: Optional[Sequence[Mapping[str, Any]]] = None,
    max_position_pct: Optional[float] = None,
    use_setup_stop: bool = True,
) -> Optional[Dict[str, Any]]:
    """Plan dict for a result row, or None when there's no usable price.

    Stop: where the row's named setup is proven wrong (setup_stop) when it has one, else
    half the 20-day volatility below entry; either way clamped to 2-8%, with a warning when
    the setup's own stop is wider than 8% (extended) or closer than 1 ADR (normal-day noise).
    ``daily`` = completed daily bars [{high, low, close}] oldest first (for setup levels + ADR).
    Targets: 1.5R and 3R above entry. Size: risk budget / per-share risk, capped so one
    position is at most ``max_position_pct`` of the account when given.

    With a live price the plan is built from it (the scan price can be hours old) and
    reports how far price has moved since the scan, with a don't-chase line at the
    scan price + CHASE_R x the scan's risk per share. Liquidity warnings come from the
    scan's 20-day dollar volume and, with a live quote, the bid-ask spread.
    """
    scan_price = _num(row, "Last", "Close")
    if scan_price is None or scan_price <= 0:
        return None
    live = float(live_price) if live_price is not None and float(live_price) > 0 else None
    entry = live if live is not None else scan_price
    vol = _num(row, "Volatility20D%")
    vol_stop_pct = min(MAX_STOP_PCT, max(MIN_STOP_PCT, (vol or 6.0) * 0.5))
    rule = setup_stop(row, entry, daily) if use_setup_stop else {
        "source": "volatility", "setup": None, "setup_name": None, "level": None, "rule": VOL_RULE,
        "raw_stop_pct": None, "failed": None}
    raw = rule["raw_stop_pct"]
    stop_pct = vol_stop_pct if raw is None else min(MAX_STOP_PCT, max(MIN_STOP_PCT, raw))
    stop = entry * (1 - stop_pct / 100.0)
    risk_per_share = entry - stop
    if risk_per_share <= 0:
        return None
    account = max(0.0, float(account_size))
    risk_budget = account * max(0.0, float(risk_pct)) / 100.0
    shares_by_risk = int(math.floor(risk_budget / risk_per_share)) if risk_budget > 0 else 0
    shares = shares_by_risk
    capped = False
    if max_position_pct is not None and float(max_position_pct) > 0 and account > 0:
        cap = int(math.floor(account * float(max_position_pct) / 100.0 / entry))
        if cap < shares:
            shares, capped = cap, True
    day_range = adr(daily)
    stop_adr = risk_per_share / day_range if day_range else None

    chase_limit = scan_price * (1 + CHASE_R * stop_pct / 100.0)
    pos = _num(row, "BreakoutPos20D")
    trigger = scan_price / pos if pos is not None and 0 < pos <= 1.0001 else None
    moved = (live / scan_price - 1.0) * 100.0 if live is not None else None

    warnings = []
    if raw is not None and raw > MAX_STOP_PCT:
        warnings.append(f"The {rule['setup_name']} stop ({rule['level'] * (1 - STOP_BUFFER):,.2f}) is {raw:.1f}% away, "
                        f"more than the {MAX_STOP_PCT:g}% cap: the stock is extended from its setup and hard to size "
                        f"well. This plan caps the stop at {MAX_STOP_PCT:g}%, above the setup's level.")
    elif raw is not None and raw < MIN_STOP_PCT:
        warnings.append(f"The {rule['setup_name']} level is only {raw:.1f}% under the entry, so the stop is widened "
                        f"to the {MIN_STOP_PCT:g}% minimum.")
    if rule.get("failed"):
        f = rule["failed"]
        warnings.append(f"Price is at or under the {f['setup_name']} level ({f['level']:,.2f}): the setup isn't "
                        f"holding, so the stop falls back to {VOL_RULE}.")
    if stop_adr is not None and stop_adr < TIGHT_ADR:
        warnings.append(f"This stop is {stop_adr:.1f}x the average daily range (${day_range:,.2f}): an ordinary "
                        "day's swing could stop you out. A wider stop means fewer shares.")
    if live is not None and live > chase_limit:
        warnings.append(f"Price is {moved:.1f}% above the scan price, past the don't-chase line "
                        f"({chase_limit:,.2f}). The best entry may have passed; the stop and size are "
                        "recalculated from the live price.")
    scan_stop = scan_price * (1 - stop_pct / 100.0)
    if live is not None and live <= scan_stop:
        warnings.append(f"Price is below the scan's stop level ({scan_stop:,.2f}): the setup has already failed "
                        "by this plan's rule.")
    dv = _num(row, "DollarVol20")
    position_value = shares * entry
    spread_pct = None
    if bid and ask and bid > 0 and ask >= bid:
        spread_pct = (ask - bid) / ((ask + bid) / 2.0) * 100.0
    if dv is not None and dv < THIN_DOLLAR_VOLUME:
        warnings.append(f"Thinly traded: about ${dv / 1e6:,.1f}M a day changes hands. Fills can be slow and "
                        "prices can gap past your stop.")
    pct_of_volume = position_value / dv * 100.0 if dv and dv > 0 else None
    if pct_of_volume is not None and pct_of_volume > MAX_POSITION_PCT_OF_VOLUME:
        warnings.append(f"This position would be {pct_of_volume:.1f}% of a normal day's dollar volume; "
                        "a size this large can move the price against you.")
    if spread_pct is not None and spread_pct > WIDE_SPREAD_PCT:
        warnings.append(f"Wide spread: buyers and sellers are {spread_pct:.2f}% apart right now. Use a limit "
                        "order; a market order can cost more than you expect.")
    return {
        "entry": round(entry, 2),
        "entry_source": "live" if live is not None else "scan",
        "scan_price": round(scan_price, 2),
        "live_price": round(live, 2) if live is not None else None,
        "live_at": live_at if live is not None else None,
        "stop": round(stop, 2),
        "stop_pct": round(stop_pct, 1),
        "targets": [round(entry + r * risk_per_share, 2) for r in TARGET_R],
        "target_r": list(TARGET_R),
        "risk_per_share": round(risk_per_share, 2),
        "shares": shares,
        "risk_budget": round(risk_budget, 2),
        "shares_by_risk": shares_by_risk,
        "capped_by_position": capped,
        "max_position_pct": float(max_position_pct) if max_position_pct else None,
        "position_pct_of_account": round(shares * entry / account * 100.0, 1) if account > 0 else None,
        "risk_if_stopped": round(shares * risk_per_share, 2),
        "stop_rule": {
            "source": rule["source"], "setup": rule["setup"], "setup_name": rule["setup_name"],
            "level": round(rule["level"], 2) if rule["level"] is not None else None, "rule": rule["rule"],
            "setup_stop_pct": round(raw, 1) if raw is not None else None,
        },
        "adr": round(day_range, 2) if day_range is not None else None,
        "stop_adr": round(stop_adr, 2) if stop_adr is not None else None,
        "trigger": round(trigger, 2) if trigger is not None else None,
        "chase_limit": round(chase_limit, 2),
        "moved_since_scan_pct": round(moved, 2) if moved is not None else None,
        "liquidity": {
            "dollar_volume_20d": round(dv, 0) if dv is not None else None,
            "spread_pct": round(spread_pct, 3) if spread_pct is not None else None,
            "position_value": round(position_value, 2),
            "position_pct_of_volume": round(pct_of_volume, 3) if pct_of_volume is not None else None,
        },
        "warnings": warnings,
    }


def render_trade_plan(row: Mapping[str, Any], *, locked: bool = False, key: str = "main") -> None:
    """Trade-plan block inside the ticker details expander. Never raises.

    ``key`` namespaces the account/risk inputs so the plan can render on more
    than one tab in a single script run (Latest results + Scan History) without
    a duplicate-widget-id collision.
    """
    if st is None:
        return
    try:
        st.markdown("**🎯 Trade plan**")
        if locked:
            st.caption(
                "🔒 Entry, stop, targets, and position sizing are a **Pro** "
                "feature — upgrade to see the full plan."
            )
            return
        c1, c2 = st.columns(2)
        account = c1.number_input(
            "Account size ($)", min_value=100.0, value=10_000.0, step=500.0,
            key=f"tp_account_{key}",
        )
        risk = c2.number_input(
            "Risk per trade (%)", min_value=0.1, max_value=10.0, value=1.0,
            step=0.25, key=f"tp_risk_{key}",
        )
        plan = build_trade_plan(row, account_size=account, risk_pct=risk)
        if not plan:
            st.caption("Not enough price data for a plan.")
            return
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Entry", f"{plan['entry']:,.2f}")
        m2.metric("Stop", f"{plan['stop']:,.2f}", f"-{plan['stop_pct']:g}%")
        m3.metric(f"Target {plan['target_r'][0]:g}R", f"{plan['targets'][0]:,.2f}")
        m4.metric(f"Target {plan['target_r'][1]:g}R", f"{plan['targets'][1]:,.2f}")
        st.caption(
            f"Size: **{plan['shares']} shares** risks ~${plan['risk_budget']:,.0f} "
            f"(${plan['risk_per_share']:,.2f}/share). Educational only — not "
            "financial advice; adjust for your own strategy."
        )
        _render_plan_chart(row, plan, key=key)
        _render_score_waterfall(row, key=key)
        try:
            from ui.journal import log_trade_button

            log_trade_button(row, shares=plan["shares"], key=f"tp_log_{key}_{row.get('Ticker')}")
        except Exception:
            pass
        try:
            from ui.paper_trade import render_paper_trade_button

            render_paper_trade_button(row, shares=plan["shares"], plan=plan, key=key)
        except Exception:
            pass
        _render_alert_quick_action(row, key=key)
    except Exception:
        pass


def _render_alert_quick_action(row: Mapping[str, Any], *, key: str = "main") -> None:
    """'Alert me on this' — pre-fill the price-alert form and jump to Alerts.

    Keeps in-context alert creation alive now that alert management lives on
    its own page: sets the form's session keys before that page renders its
    widgets (the established chip-prefill pattern), then switches pages.
    """
    try:
        ticker = str(row.get("Ticker") or "").upper() if hasattr(row, "get") else ""
        last = _num(row, "Last", "Close")
        if not ticker or last is None:
            return
        if st.button(f"🔔 Alert me on {ticker}", key=f"tp_alert_{key}_{ticker}"):
            st.session_state["alert_price_tk"] = ticker
            st.session_state["alert_price_val"] = round(float(last), 2)
            st.switch_page("pages/alerts.py")
    except Exception:
        pass


def _render_plan_chart(row: Mapping[str, Any], plan: Dict[str, Any], *, key: str = "main") -> None:
    """Draw the plan as risk geometry: 60d closes + entry/stop/target lines."""
    try:
        ticker = str(row.get("Ticker") or "").upper()
        if not ticker:
            return
        import plotly.graph_objects as go

        bars = _plan_bars(ticker)
        if bars is None or len(bars) < 10:
            return
        closes = bars["Close"].dropna()
        fig = go.Figure(
            go.Scatter(
                x=list(closes.index), y=closes.tolist(), mode="lines",
                line=dict(color="#94a3b8", width=2), name=ticker,
                hovertemplate="%{x|%b %d}: %{y:,.2f}<extra></extra>",
            )
        )
        for label, y, color in (
            ("entry", plan["entry"], "#60a5fa"),
            ("stop", plan["stop"], "#dc2626"),
            (f"{plan['target_r'][0]:g}R", plan["targets"][0], "#16a34a"),
            (f"{plan['target_r'][1]:g}R", plan["targets"][1], "#16a34a"),
        ):
            fig.add_hline(
                y=y, line_color=color, line_dash="dot", line_width=1,
                annotation_text=f"{label} {y:,.2f}", annotation_font_size=11,
                annotation_font_color=color,
            )
        fig.update_layout(
            height=220, margin=dict(l=0, r=0, t=8, b=0), showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(showgrid=False),
            yaxis=dict(gridcolor="rgba(128,128,128,0.12)"),
        )
        st.plotly_chart(fig, config={"displayModeBar": False}, width="stretch",
                        key=f"tp_plan_chart_{key}_{row.get('Ticker')}")
    except Exception:
        pass


def _plan_bars(ticker: str):
    """60d daily bars for one symbol, cached (Alpaca)."""
    try:
        return _plan_bars_cached(ticker)
    except Exception:
        return None


if st is not None:

    @st.cache_data(ttl=300, show_spinner=False)
    def _plan_bars_cached(ticker: str):
        from data.price_alpaca import download_multi_alpaca

        frames = download_multi_alpaca([ticker], period="60d", interval="1d",
                                       prepost=False, timeout_s=10.0)
        return frames.get(ticker)

else:  # pragma: no cover
    def _plan_bars_cached(ticker: str):
        return None


def _render_score_waterfall(row: Mapping[str, Any], *, key: str = "main") -> None:
    """Where the BreakoutScore came from, as a waterfall."""
    try:
        parts = score_components(row)
        if not parts or len(parts) < 2:
            return
        import plotly.graph_objects as go

        labels = list(parts.keys()) + ["Score"]
        values = list(parts.values()) + [0]
        fig = go.Figure(
            go.Waterfall(
                x=labels,
                y=values,
                measure=["relative"] * len(parts) + ["total"],
                increasing=dict(marker=dict(color="#16a34a")),
                decreasing=dict(marker=dict(color="#dc2626")),
                totals=dict(marker=dict(color="#60a5fa")),
                connector=dict(line=dict(color="rgba(128,128,128,0.3)", width=1)),
                text=[f"{v:+.1f}" for v in parts.values()] + [""],
                textposition="outside",
                hovertemplate="%{x}: %{y:+.1f}<extra></extra>",
            )
        )
        fig.update_layout(
            title=dict(text="Where the score comes from", font=dict(size=13)),
            height=220, margin=dict(l=0, r=0, t=28, b=0), showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(showgrid=False),
            yaxis=dict(gridcolor="rgba(128,128,128,0.12)"),
        )
        st.plotly_chart(fig, config={"displayModeBar": False}, width="stretch",
                        key=f"tp_waterfall_{key}_{row.get('Ticker')}")
    except Exception:
        pass
