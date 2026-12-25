"use client";

// Sector strength (GET /v1/market/sectors): each S&P sector ETF's last 20 sessions vs SPY,
// ranked. Context only: it never changes the HSF Score or the order of results, because
// setups in the strongest sectors did not do better in past scans.
import { publicApi, unwrap } from "@/api/client";
import type { Schemas } from "@/api/client";
import { useApi } from "@/hooks/useApi";

export type SectorStrength = Schemas["SectorStrength"];

export function useSectorStrength(enabled = true) {
  return useApi<SectorStrength>(enabled ? "market-sectors" : null, (signal) => unwrap(publicApi.GET("/v1/market/sectors", { signal })));
}

const pts = (v: number) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v).toFixed(1)}`;
const tone = (v: number) => (v > 0 ? "up" : v < 0 ? "down" : "");
const ordinal = (n: number) => `${n}${n % 10 === 1 && n % 100 !== 11 ? "st" : n % 10 === 2 && n % 100 !== 12 ? "nd" : n % 10 === 3 && n % 100 !== 13 ? "rd" : "th"}`;

/** "XLK +3.1% vs SPY over 20 days · 2nd of 11 sectors" for a stock's sector, or nothing. */
export function SectorStrengthLine({ sector, data }: { sector?: string | null; data?: SectorStrength | null }) {
  const own = useSectorStrength(Boolean(sector) && data === undefined).data;
  const d = data ?? own;
  const row = sector ? d?.sectors?.find((s) => s.sector === sector) : undefined;
  if (!d?.available || !row) return null;
  return (
    <span className="sector-strength cap" data-testid="sector-strength"
      title="Context only: sector strength doesn't change the HSF Score or the order of results.">
      {row.etf} <b className={tone(row.vs_spy_20d)}>{pts(row.vs_spy_20d)}% vs SPY</b> over {d.lookback} days · {ordinal(row.rank)} of {d.count} sectors
    </span>
  );
}

/** The Brief's sector card: the 20-day ranking under today's heat map. */
export function SectorStrengthList() {
  const d = useSectorStrength().data;
  if (!d?.available || !d.sectors?.length) return null;
  return (
    <div className="stack-sm" data-testid="sector-strength-list">
      <p className="cap">Last {d.lookback} sessions vs SPY (context only; it doesn&apos;t change scores or rankings)</p>
      <ol className="sector-rank">
        {d.sectors.map((s) => (
          <li key={s.etf}><span>{s.label} <span className="cap">({s.etf})</span></span><span className={`mono ${tone(s.vs_spy_20d)}`}>{pts(s.vs_spy_20d)}</span></li>
        ))}
      </ol>
    </div>
  );
}
