"""Sector strength: each S&P sector ETF's last 20 sessions vs SPY's, ranked.

Context only. In past scans setups in the three strongest sectors did worse than the rest
(scripts/diag_setup_context.py), so this never feeds the HSF Score or the order of results.
Daily closes come from the same cached provider batch as the market condition; with no
closes it reports available=false rather than guessing.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from api.today import TTLCache

LOOKBACK = 20
CACHE_TTL_S = 1800
BENCHMARK = "SPY"
# sectors.csv (Nasdaq screener) sector -> (SPDR sector ETF, short label)
SECTOR_ETF: Dict[str, Tuple[str, str]] = {
    "Technology": ("XLK", "Tech"), "Finance": ("XLF", "Financials"), "Energy": ("XLE", "Energy"),
    "Health Care": ("XLV", "Health"), "Consumer Discretionary": ("XLY", "Cons Disc"),
    "Consumer Staples": ("XLP", "Staples"), "Industrials": ("XLI", "Industrials"),
    "Utilities": ("XLU", "Utilities"), "Basic Materials": ("XLB", "Materials"),
    "Real Estate": ("XLRE", "Real Estate"), "Telecommunications": ("XLC", "Comm"),
}
_cache = TTLCache(2, name="sector_strength")


def _ret(series: List[Tuple[str, float]], n: int = LOOKBACK) -> Optional[float]:
    if len(series) <= n:
        return None
    a, b = series[-1 - n][1], series[-1][1]
    return (b / a - 1.0) * 100.0 if a else None


def compute(closes: Dict[str, List[Tuple[str, float]]]) -> Dict[str, Any]:
    """Pure: {available, as_of, lookback, sectors[...]} from {symbol: [(day, close)]} oldest first."""
    spy = closes.get(BENCHMARK) or []
    spy_r = _ret(spy)
    rows = []
    for sector, (etf, label) in SECTOR_ETF.items():
        r = _ret(closes.get(etf) or [])
        if r is None or spy_r is None:
            continue
        rows.append({"sector": sector, "etf": etf, "label": label, "return_20d": round(r, 2),
                     "vs_spy_20d": round(r - spy_r, 2)})
    rows.sort(key=lambda x: -x["vs_spy_20d"])
    for i, r in enumerate(rows):
        r["rank"] = i + 1
    return {"available": bool(rows), "as_of": spy[-1][0] if spy else None, "lookback": LOOKBACK,
            "spy_return_20d": round(spy_r, 2) if spy_r is not None else None, "count": len(rows),
            "sectors": rows}


def current() -> Dict[str, Any]:
    def load() -> Dict[str, Any]:
        from api.watchlist_perf import _closes

        return compute(_closes([BENCHMARK] + [etf for etf, _ in SECTOR_ETF.values()]))

    try:
        return _cache.get("now", load, ttl_s=CACHE_TTL_S, stale_s=6 * 3600)
    except Exception:
        return compute({})
