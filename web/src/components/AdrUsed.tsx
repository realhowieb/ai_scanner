// "ADR used": today's range (High - Low) as a percent of the 14-day average daily range.
// Shared by the Day Trader table/cards and Moving now. Bands follow the common reading:
// under 80% = room to move, 80-100% = near a full day's range, over 100% = an unusual day.
export type AdrBand = "room" | "near" | "past";

export const ADR_BANDS: { id: AdrBand; label: string; help: string }[] = [
  { id: "room", label: "Under 80%", help: "Room to move: less than its usual daily range used so far" },
  { id: "near", label: "80–100%", help: "Near a full day's range: momentum often slows here" },
  { id: "past", label: "Over 100%", help: "Past its usual range: an unusually wide day (news, earnings, breakout)" },
];

export function adrBand(pct: number | null | undefined): AdrBand | null {
  if (pct == null || !Number.isFinite(pct)) return null;
  return pct < 80 ? "room" : pct <= 100 ? "near" : "past";
}

/** "75%" in the band's color, with a small fill bar unless `bare`. */
export function AdrUsed({ pct, bare = false, label }: { pct: number | null | undefined; bare?: boolean; label?: string }) {
  const band = adrBand(pct);
  if (band == null || pct == null) return <span className="adr-used">—</span>;
  const help = ADR_BANDS.find((b) => b.id === band)!.help;
  return (
    <span className={`adr-used adr-${band}`} title={`${label ? `${label}: ` : ""}${Math.round(pct)}% of the 14-day average daily range. ${help}.`}>
      <span className="mono">{Math.round(pct)}%</span>
      {!bare && <span className="adr-bar" aria-hidden="true"><i style={{ width: `${Math.min(100, Math.max(0, pct))}%` }} /></span>}
    </span>
  );
}
