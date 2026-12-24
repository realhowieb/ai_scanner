"""Read-only: simulate "setting up" lists with trigger-level alerts against what the scans picked.

Idea being tested (plan part B, "earlier pickup"): instead of finding a stock after it has run,
list the names that are set up the evening before, each with a price level that would confirm
the setup, and alert the first time that level breaks on volume during the next session.

Rules, fixed before the run (nothing is tuned to these results):

  Lists, built from daily bars up to and including the prior session (D-1):
    S  "From the Scanner": tickers in the last saved market scan of D-1 whose rows match the
       named setups coiled or pullback (scan.setups rules), or sit 0.5-3% under the 20-day high.
    U  "Whole market": every liquid name (price >= $1, 20-day avg dollar volume >= $5M), not counting
       S names, that is either a coil (within 3% of its 20-day high, last 10 closes span <= 6%) or a
       pullback (above its 50-day average, up over 20 sessions, within 2% of its 10-day average,
       at least 3% under its 20-day high), all from daily bars through D-1.
  Trigger level:
    coil / near-high names: the 20-day high (highest high of the 20 sessions through D-1).
    pullback names: D-1's high.
  Alert on D: the first completed 5-minute bar (from 9:35-9:40, so 9:40 ET earliest) whose close
  is above the trigger AND today's volume so far is >= 1.5x the 20-day average daily volume times
  the share of the session elapsed. Entry = that bar's close.

Compared with the Scanner's intraday pickups (new to the top 100 vs the scan before), same rule as
diag_early_watch_sim.py. 5-session outcomes use daily closes; "vs SPY" subtracts SPY from the same
5-minute bar to the same fifth close. Ticker-days that look like splits (>40% jumps) are dropped.
Prints tickers and public market numbers only.
"""
from __future__ import annotations

import datetime as dt
import statistics as stats
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SESSIONS = 45
OPEN = dt.time(9, 30)
CLOSE = dt.time(16, 0)
MIN_PRICE = 1.0
MIN_DOLLAR_VOL = 5_000_000.0
NEAR_HIGH = 0.97
AT_HIGH = 0.995
COIL_RANGE = 6.0
PACE = 1.5
HIT = 4.0


def med(xs):
    xs = [x for x in xs if x is not None]
    return f"{stats.median(xs):+.1f}%" if xs else "-"


def avg(xs):
    xs = [x for x in xs if x is not None]
    return f"{stats.mean(xs):+.2f}%" if xs else "-"


def share(xs, cond):
    xs = [x for x in xs if x is not None]
    return f"{sum(1 for x in xs if cond(x)) / len(xs) * 100:.0f}%" if xs else "-"


def worst5(xs):
    xs = sorted(x for x in xs if x is not None)
    return f"{xs[max(0, int(len(xs) * 0.05) - 1)]:+.1f}%" if len(xs) >= 20 else "-"


def pct(a, b):
    try:
        return (float(a) / float(b) - 1.0) * 100.0 if a and b else None
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def ts(s):
    return dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))


def main() -> int:
    from analytics.market_calendar import ET
    from data.price_alpaca import fetch_minute_bars_multi, get_alpaca_data_feed
    from db.runs import list_runs
    from scan.setups import matched
    from ui.market_scans import MARKET_USER, _run_df_uncached, market_runs, tickers_of

    print(f"alpaca feed={get_alpaca_data_feed()}")

    # ---- saved market scans ----
    runs = market_runs(list_runs(limit=1500, include_snapshots=True, username=MARKET_USER) or [])
    days = []
    for r in runs:
        d = r["created_at"].astimezone(ET).date()
        if d not in days:
            days.append(d)
    keep = sorted(days[:SESSIONS + 1])
    runs = sorted([r for r in runs if r["created_at"].astimezone(ET).date() in set(keep)], key=lambda r: r["created_at"])
    scans = []
    for r in runs:
        try:
            df = _run_df_uncached(int(r["id"]))
        except Exception:  # noqa: BLE001
            continue
        if df is None or df.empty:
            continue
        col = "Ticker" if "Ticker" in df.columns else "Symbol"
        rows = defaultdict(list)
        for rec in df.to_dict("records"):
            rows[str(rec.get(col) or "").upper()].append(rec)
        px = {}
        for t, rs in rows.items():
            v = rs[0].get("Last")
            px[t] = float(v) if v is not None and v == v else None
        scans.append((r["created_at"], tickers_of(df), px, rows))
    pickups = []
    for i in range(1, len(scans)):
        at, ticks, px, _ = scans[i]
        prev = set(scans[i - 1][1])
        et = at.astimezone(ET)
        if not (OPEN <= et.time() < CLOSE):
            continue
        for t in ticks:
            if t not in prev and px.get(t):
                pickups.append({"t": t, "at": at, "price": px[t], "day": et.date()})
    last_scan_of = {}
    for s in scans:
        last_scan_of[s[0].astimezone(ET).date()] = s
    print(f"scans={len(scans)} sessions={len(keep)} ({keep[0]}..{keep[-1]}) intraday pickups={len(pickups)}")

    # ---- universe + daily bars ----
    syms = []
    try:
        from data.us_market_universe import build_us_market_universe

        res = build_us_market_universe()
        syms = [str(s).upper() for s in res.get("symbols") or []]
        print(f"universe source={res.get('source')} symbols={len(syms)}")
    except Exception as e:  # noqa: BLE001
        print(f"universe failed {type(e).__name__}")
    if not syms:
        root = Path(__file__).resolve().parents[1]
        for f in ("nasdaq.txt", "other_listed.txt"):
            syms += [ln.strip().upper() for ln in (root / f).read_text().splitlines() if ln.strip()]
        print(f"universe fallback symbols={len(syms)}")
    scan_syms = {t for s in scans for t in s[1]}
    syms = sorted(set(syms) | scan_syms | {"SPY"})

    start = (keep[0] - dt.timedelta(days=45)).isoformat()
    daily = {}
    for i in range(0, len(syms), 500):
        try:
            got = fetch_minute_bars_multi(syms[i:i + 500], start, timeframe="1Day")
        except Exception as e:  # noqa: BLE001
            print(f"daily chunk {i} failed {type(e).__name__}")
            continue
        for s, bars in got.items():
            daily[s] = [(ts(b["t"]).astimezone(ET).date(), float(b["o"]), float(b["h"]), float(b["l"]), float(b["c"]), float(b["v"])) for b in bars]
    print(f"daily bars for {len(daily)} symbols")

    def ctx(sym, day):
        bars = daily.get(sym) or []
        idx = next((j for j, b in enumerate(bars) if b[0] == day), None)
        if idx is None or idx < 21:
            return None
        hist = bars[idx - 20:idx]
        prev = bars[idx - 1]
        today = bars[idx]
        chain = bars[idx - 10:idx + 6]
        for a, b in zip(chain, chain[1:]):
            if abs(b[1] / a[4] - 1) > 0.4:
                return None
        closes10 = [b[4] for b in bars[idx - 10:idx]]
        sma50 = stats.mean(b[4] for b in bars[max(0, idx - 50):idx]) if idx >= 50 else None
        return {"sma50": sma50, "sma10": stats.mean(closes10), "c20": bars[idx - 21][4],"pc": prev[4], "ph": prev[2], "hi20": max(b[2] for b in hist),
                "range10": (max(closes10) / min(closes10) - 1) * 100,
                "av": stats.mean(b[5] for b in hist), "adv": stats.mean(b[4] * b[5] for b in hist),
                "close": today[4], "fwd": bars[idx + 1: idx + 6]}

    # ---- lists + intraday sim ----
    alerts = []   # dicts: day, t, list, kind, at, price
    listed = defaultdict(int)
    lists = {}  # (day, sym) -> (list, kind, trigger)
    intra_px = {}  # (day, sym) -> [(end, close, high)]
    pickup_by_day = defaultdict(list)
    for p in pickups:
        pickup_by_day[p["day"]].append(p)
    for k in range(1, len(keep)):
        day, prior = keep[k], keep[k - 1]
        cand = {}  # sym -> (list, kind, trigger)
        last = last_scan_of.get(prior)
        if last:
            for t, rs in last[3].items():
                c = ctx(t, day)
                if not c:
                    continue
                ids = {m["id"] for r in rs for m in matched(r)}
                pos = c["pc"] / c["hi20"] if c["hi20"] else 0
                if "pullback" in ids and "coiled" not in ids:
                    cand[t] = ("S", "pullback", c["ph"])
                elif "coiled" in ids or NEAR_HIGH <= pos < AT_HIGH:
                    cand[t] = ("S", "coiled" if "coiled" in ids else "near_high", c["hi20"])
        for s in syms:
            if s in cand or s == "SPY":
                continue
            c = ctx(s, day)
            if not c or c["pc"] < MIN_PRICE or c["adv"] < MIN_DOLLAR_VOL:
                continue
            if c["pc"] / c["hi20"] >= NEAR_HIGH and c["range10"] <= COIL_RANGE:
                cand[s] = ("U", "coil", c["hi20"])
            elif (c["sma50"] and c["pc"] > c["sma50"] and c["pc"] > c["c20"]
                  and abs(c["pc"] / c["sma10"] - 1) * 100 <= 2.0 and c["pc"] / c["hi20"] <= 0.97):
                cand[s] = ("U", "pullback", c["ph"])
        need = sorted(set(cand) | {p["t"] for p in pickup_by_day.get(day, [])} | {"SPY"})
        s0 = dt.datetime.combine(day, OPEN, ET).astimezone(dt.timezone.utc).isoformat().replace("+00:00", "Z")
        s1 = dt.datetime.combine(day, CLOSE, ET).astimezone(dt.timezone.utc).isoformat().replace("+00:00", "Z")
        intra = {}
        for i in range(0, len(need), 200):
            try:
                intra.update(fetch_minute_bars_multi(need[i:i + 200], s0, s1, timeframe="5Min"))
            except Exception as e:  # noqa: BLE001
                print(f"  {day} intraday chunk failed {type(e).__name__}")
        n = defaultdict(int)
        for s in need:
            bars = intra.get(s) or []
            seq = []
            cum = 0.0
            c = ctx(s, day)
            hit = None
            for b in bars:
                t0 = ts(b["t"])
                end = t0 + dt.timedelta(minutes=5)
                cum += float(b["v"] or 0)
                seq.append((end, float(b["c"]), float(b["h"])))
                if s not in cand or hit or not c or t0.astimezone(ET).time() < dt.time(9, 35):
                    continue
                elapsed = (end - dt.datetime.combine(day, OPEN, ET)).total_seconds() / 60.0
                pace = cum / max(1.0, c["av"] * elapsed / 390.0)
                if float(b["c"]) > cand[s][2] and pace >= PACE:
                    hit = (end, float(b["c"]))
            intra_px[(day, s)] = seq
            if s in cand:
                lists[(day, s)] = cand[s]
                listed[(day, cand[s][0])] += 1
                if hit:
                    n[cand[s][0]] += 1
                    alerts.append({"day": day, "t": s, "list": cand[s][0], "kind": cand[s][1], "at": hit[0], "price": hit[1],
                                   "trigger": cand[s][2]})
        print(f"  {day}: list S={listed[(day, 'S')]} U={listed[(day, 'U')]} alerts S={n['S']} U={n['U']} pickups={len(pickup_by_day.get(day, []))}")

    def spy_at(day, at):
        seq = intra_px.get((day, "SPY")) or []
        prior = [c for (end, c, _) in seq if end <= at]
        return prior[-1] if prior else None

    def outcome(day, sym, at, price):
        c = ctx(sym, day)
        seq = intra_px.get((day, sym))
        if not c or seq is None:
            return None
        after = [h for (end, _, h) in seq if end > at]
        o = {"day_close": pct(c["close"], price)}
        if len(c["fwd"]) >= 5:
            o["c5"] = pct(c["fwd"][-1][4], price)
            o["best5"] = pct(max([b[2] for b in c["fwd"]] + after), price)
            o["low5"] = pct(min(b[3] for b in c["fwd"]), price)
            sc = ctx("SPY", day)
            sp = spy_at(day, at)
            if sc and sp and len(sc["fwd"]) >= 5:
                o["vs_spy"] = o["c5"] - pct(sc["fwd"][-1][4], sp)
        return o

    def line(name, outs, ndays):
        o = [x for x in outs if x]
        m = [x for x in o if "c5" in x]
        c5 = [x["c5"] for x in m]
        print(f"  {name:<26} {len(o):>5} {len(o) / max(1, ndays):>6.1f}/day | same-day {med([x['day_close'] for x in o]):>6}"
              f" | 5d n={len(m):>4} avg {avg(c5):>7} med {med(c5):>6} vsSPY {avg([x.get('vs_spy') for x in m]):>7}"
              f" up {share(c5, lambda v: v > 0):>4} hit+4% {share([x['best5'] for x in m], lambda v: v >= HIT):>4} worst5% {worst5(c5):>6}")

    nd = len(keep) - 1
    print("\nB1. Outcomes from entry (5-session close; hit = best high in 5 sessions >= +4%)")
    line("scan pickups (all)", [outcome(p["day"], p["t"], p["at"], p["price"]) for p in pickups if p["day"] in keep[1:]], nd)
    for lst in ("S", "U"):
        for kind in sorted({a["kind"] for a in alerts if a["list"] == lst}):
            line(f"alert {lst} {kind}", [outcome(a["day"], a["t"], a["at"], a["price"]) for a in alerts if a["list"] == lst and a["kind"] == kind], nd)
        line(f"alert {lst} all", [outcome(a["day"], a["t"], a["at"], a["price"]) for a in alerts if a["list"] == lst], nd)
        early = [a for a in alerts if a["list"] == lst and a["at"].astimezone(ET).time() <= dt.time(10, 30)]
        late = [a for a in alerts if a["list"] == lst and a["at"].astimezone(ET).time() > dt.time(10, 30)]
        line(f"alert {lst} by 10:30", [outcome(a["day"], a["t"], a["at"], a["price"]) for a in early], nd)
        line(f"alert {lst} after 10:30", [outcome(a["day"], a["t"], a["at"], a["price"]) for a in late], nd)

    print("\nB2. Baseline: every listed name bought at the 9:40 ET bar close, triggered or not")
    for lst in ("S", "U"):
        base = []
        for (day, sym), (l2, _kind, _trig) in lists.items():
            if l2 != lst:
                continue
            seq = intra_px.get((day, sym)) or []
            first = next(((end, c) for (end, c, _) in seq if end.astimezone(ET).time() >= dt.time(9, 40)), None)
            if first:
                base.append(outcome(day, sym, first[0], first[1]))
        line(f"listed {lst}, 9:40 entry", base, nd)

    print("\nA. Head-to-head: alerted names the Scanner also picked up the same day")
    pick_first = {}
    for p in pickups:
        key = (p["day"], p["t"])
        if key not in pick_first or p["at"] < pick_first[key]["at"]:
            pick_first[key] = p
    for lst in ("S", "U"):
        both = [(a, pick_first[(a["day"], a["t"])]) for a in alerts if a["list"] == lst and (a["day"], a["t"]) in pick_first]
        tot = len([a for a in alerts if a["list"] == lst])
        before = [(a, p) for a, p in both if a["at"] < p["at"]]
        mins = [(p["at"] - a["at"]).total_seconds() / 60 for a, p in before]
        cheaper = [pct(a["price"], p["price"]) for a, p in before]
        print(f"  list {lst}: {len(both)}/{tot} alerts were also Scanner pickups; alert came first on {len(before)}"
              f" (median {stats.median(mins) if mins else 0:.0f} min earlier, alert price vs pickup price {med(cheaper)})")
        oa = [outcome(a["day"], a["t"], a["at"], a["price"]) for a, _ in before]
        op = [outcome(p["day"], p["t"], p["at"], p["price"]) for _, p in before]
        print(f"     those, 5d close from alert {med([o.get('c5') for o in oa if o])} vs from pickup {med([o.get('c5') for o in op if o])};"
              f" same-day close {med([o['day_close'] for o in oa if o])} vs {med([o['day_close'] for o in op if o])}")
    covered = sum(1 for k in pick_first if any(a["day"] == k[0] and a["t"] == k[1] for a in alerts))
    print(f"  Scanner pickups with an alert the same day: {covered}/{len(pick_first)}")

    print("\nalert time of day (ET hour): S / U")
    for h in range(9, 16):
        a = sum(1 for x in alerts if x["list"] == "S" and x["at"].astimezone(ET).hour == h)
        b = sum(1 for x in alerts if x["list"] == "U" and x["at"].astimezone(ET).hour == h)
        print(f"  {h:02d}:xx {a:>5} / {b:>5}")

    print("\nexamples (list S, newest first)")
    for a in sorted([a for a in alerts if a["list"] == "S"], key=lambda x: x["at"], reverse=True)[:15]:
        o = outcome(a["day"], a["t"], a["at"], a["price"]) or {}
        c5 = o.get("c5")
        print(f"  {a['day']} {a['t']:<6} {a['kind']:<9} trigger ${a['trigger']:.2f} alert {a['at'].astimezone(ET):%H:%M} ${a['price']:.2f}"
              f" day close {o.get('day_close') or 0:+.1f}% 5d {('%+.1f%%' % c5) if c5 is not None else 'n/a'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
