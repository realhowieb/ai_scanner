"""Read-only: does market condition or sector strength change how the named setups did?

For every matured setup_observations row (rules setups-v1):
  condition  = market condition (analytics.market_condition, SPY rule) at the close BEFORE the
               entry day, the same point-in-time rule the Track record uses.
  sector     = sectors.csv sector -> its SPDR sector ETF; strength = the ETF's 20-session return
               minus SPY's, both through the close before the entry day. Strong = top 3 of the
               11 sectors that day, weak = bottom 3, middle = the rest. ETFs and unmapped
               sectors are counted as "no sector".
Prints 5-session average move, vs SPY, % up and hit rate (+4% best high) per group.
Fixed before the run; nothing is tuned. Prints public market numbers only.
"""
from __future__ import annotations

import bisect
import datetime as dt
import statistics as stats
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SECTOR_ETF = {
    "Technology": "XLK", "Finance": "XLF", "Energy": "XLE", "Health Care": "XLV",
    "Consumer Discretionary": "XLY", "Consumer Staples": "XLP", "Industrials": "XLI",
    "Utilities": "XLU", "Basic Materials": "XLB", "Real Estate": "XLRE", "Telecommunications": "XLC",
}
LOOKBACK = 20


def f(v):
    try:
        x = float(v)
        return x if x == x else None
    except (TypeError, ValueError):
        return None


def line(name, rows):
    m = [r for r in rows if f(r.get("return_5d")) is not None]
    if not m:
        print(f"  {name:<34} n=   0")
        return
    r5 = [f(r["return_5d"]) * 100 for r in m]
    ex = [(f(r["return_5d"]) - f(r["benchmark_return_5d"])) * 100 for r in m if f(r.get("benchmark_return_5d")) is not None]
    hit = [1 for r in m if (f(r.get("mfe_5d")) or 0) >= 0.04]
    flag = "" if len(m) >= 30 else "  (under 30: not evidence)"
    print(f"  {name:<34} n={len(m):>4} avg {stats.mean(r5):+6.2f}% med {stats.median(r5):+6.2f}%"
          f" vsSPY {stats.mean(ex) if ex else 0:+6.2f} up {sum(1 for v in r5 if v > 0) / len(r5) * 100:4.0f}%"
          f" hit {len(hit) / len(m) * 100:4.0f}%{flag}")


def main() -> int:
    from analytics.market_condition import LABELS, by_day, condition_on
    from analytics.setup_record import RULES_VERSION
    from api.sectors import sector_for
    from data.price_alpaca import fetch_minute_bars_multi
    from db.setup_observations import fetch_all

    rows = [r for r in fetch_all(RULES_VERSION) if f(r.get("return_5d")) is not None]
    print(f"matured setup rows={len(rows)}")
    if not rows:
        return 0
    first = min(r["entry_day"] for r in rows)
    start = (first - dt.timedelta(days=140)).isoformat()
    syms = ["SPY"] + sorted(set(SECTOR_ETF.values()))
    got = fetch_minute_bars_multi(syms, start, timeframe="1Day")
    closes = {}
    for s, bars in got.items():
        closes[s] = [(str(b["t"])[:10], float(b["c"])) for b in bars]
    print(f"bars: {', '.join(f'{s}={len(v)}' for s, v in closes.items())}")
    labels = by_day(closes.get("SPY", []))
    ldays = sorted(labels)

    def prior_close(sym, day):
        seq = closes.get(sym) or []
        ds = [d for d, _ in seq]
        i = bisect.bisect_left(ds, day)          # first bar on/after day -> prior is i-1
        if i - 1 - LOOKBACK < 0:
            return None
        return seq[i - 1][1] / seq[i - 1 - LOOKBACK][1] - 1

    rank_cache = {}

    def sector_rank(day):
        if day in rank_cache:
            return rank_cache[day]
        spy = prior_close("SPY", day)
        rel = {}
        for name, etf in SECTOR_ETF.items():
            r = prior_close(etf, day)
            if r is not None and spy is not None:
                rel[name] = r - spy
        order = sorted(rel, key=lambda k: -rel[k])
        out = {}
        for i, name in enumerate(order):
            out[name] = "strong (top 3)" if i < 3 else "weak (bottom 3)" if i >= len(order) - 3 else "middle"
        rank_cache[day] = out
        return out

    by_cond = defaultdict(list)
    by_sec = defaultdict(list)
    by_setup_cond = defaultdict(list)
    by_setup_sec = defaultdict(list)
    for r in rows:
        day = r["entry_day"].isoformat()
        c = condition_on(day, labels, ldays)
        cl = LABELS.get(c, "unknown")
        r["_cond"] = cl
        sec = sector_for(r["ticker"])
        grp = sector_rank(day).get(sec) if sec in SECTOR_ETF else None
        sg = grp or "no sector (ETF/other)"
        by_cond[cl].append(r)
        by_sec[sg].append(r)
        by_setup_cond[(r["setup"], cl)].append(r)
        by_setup_sec[(r["setup"], sg)].append(r)

    days_by = defaultdict(set)
    for r in rows:
        days_by[r["_cond"]].add(r["entry_day"])
    print("\nentry days per condition: " + ", ".join(f"{k} {len(v)}" for k, v in sorted(days_by.items())))

    print("\nA. All setups by market condition")
    for k in sorted(by_cond):
        line(k, by_cond[k])
    print("\nB. All setups by sector strength (sector ETF 20-day vs SPY, ranked that day)")
    for k in sorted(by_sec):
        line(k, by_sec[k])
    setups = sorted({r["setup"] for r in rows})
    print("\nC. Each setup by market condition")
    for s in setups:
        for k in sorted({c for (ss, c) in by_setup_cond if ss == s}):
            line(f"{s} / {k}", by_setup_cond[(s, k)])
    print("\nD. Each setup by sector strength")
    for s in setups:
        for k in sorted({c for (ss, c) in by_setup_sec if ss == s}):
            line(f"{s} / {k}", by_setup_sec[(s, k)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
