"use client";

// Market Brief: the day's snapshot (indexes, breadth, sectors, top opportunities with
// movement since the previous snapshot, movers, golden crosses), the earnings calendar
// (Pro) and an AI narrative (Premium, on request). Everything comes from /v1/brief,
// /v1/earnings and /v1/ai/brief-narrative; sections the API leaves empty say so.
import Link from "@/components/Link";
import { Fragment, useState } from "react";

import { watchlists } from "@/api/userData";
import { useScannerWatchlists } from "@/features/WatchlistScanner";

import { MarketConditionBadge } from "@/features/MarketCondition";
import { DataFreshness } from "@/features/DataFreshness";
import { api, unwrap } from "@/api/client";
import type { Schemas } from "@/api/client";
import { AIText } from "@/components/AIText";
import { Card, Empty, ErrorLine, ErrorState, Locked, Pill, Skeleton, TickerLink } from "@/components/ui";
import { BriefGlance, MarketPulse, OpportunityRadar } from "@/features/BriefIntelligence";
import { useAction } from "@/hooks/useAction";
import { useApi } from "@/hooks/useApi";
import { etTime, pct, price, probPct, shortDate } from "@/lib/format";
import { useSession } from "@/session/SessionProvider";
import { LockedPreview } from "@/features/LockedPreview";
import { SectorStrengthList } from "@/features/SectorStrength";

type Brief = Schemas["Brief"];

const PHASE: Record<string, string> = { premarket: "Pre-market", regular: "Market open", afterhours: "After hours", closed: "Market closed" };

const tone = (v: number | null | undefined) => (v == null ? "" : v > 0 ? "up" : v < 0 ? "down" : "");

function MoverList({ rows, empty }: { rows: { ticker: string; chg_pct?: number | null; extra?: string }[]; empty: string }) {
  if (!rows.length) return <p className="cap">{empty}</p>;
  return (
    <ul className="rows">
      {rows.map((r) => (
        <li key={r.ticker} className="row">
          <TickerLink ticker={r.ticker} />
          <span className={`mono strong move ${tone(r.chg_pct)}`}>{pct(r.chg_pct)}</span>
          <span className="cap grow">{r.extra ?? ""}</span>
        </li>
      ))}
    </ul>
  );
}

/** Gainers and losers on one shared zero line, so a +9% and a -5% read at their true sizes. */
function MoverBars({ gainers, losers }: { gainers: { ticker: string; chg_pct?: number | null }[]; losers: { ticker: string; chg_pct?: number | null }[] }) {
  const rows = [...gainers, ...losers].filter((r) => typeof r.chg_pct === "number" && Number.isFinite(r.chg_pct));
  if (!rows.length) return <p className="cap">No movers in this snapshot.</p>;
  const lim = Math.max(0.01, ...rows.map((r) => Math.abs(r.chg_pct as number)));
  return (
    <ul className="mover-bars">
      {rows.map((r) => {
        const v = r.chg_pct as number;
        return (
          <li key={r.ticker}>
            <TickerLink ticker={r.ticker} />
            <span className="mb-track" aria-hidden="true"><span className={`mb-fill ${v >= 0 ? "up" : "down"}`} style={{ width: `${(Math.abs(v) / lim) * 50}%` }} /></span>
            <span className={`mono strong ${tone(v)}`}>{pct(v)}</span>
          </li>
        );
      })}
    </ul>
  );
}

/** Sector moves as tiles whose colour strength follows the move (shape and sign carry it too). */
function SectorHeat({ sectors }: { sectors: { sector?: unknown; chg_pct?: unknown }[] }) {
  const rows = sectors.filter((s) => typeof s.chg_pct === "number" && Number.isFinite(s.chg_pct)) as { sector?: unknown; chg_pct: number }[];
  if (!rows.length) return <p className="cap">No sector data.</p>;
  const lim = Math.max(0.5, ...rows.map((s) => Math.abs(s.chg_pct)));
  return (
    <ul className="sector-heat">
      {rows.map((s) => {
        const a = 0.1 + 0.35 * Math.min(1, Math.abs(s.chg_pct) / lim); // capped so the label keeps 4.5:1 contrast
        return (
          <li key={String(s.sector)} className={s.chg_pct >= 0 ? "up" : "down"} style={{ ["--heat" as string]: a.toFixed(2) }}>
            <span>{String(s.sector ?? "")}</span>
            <span className="mono strong">{pct(s.chg_pct)}</span>
          </li>
        );
      })}
    </ul>
  );
}

function Earnings() {
  const [expanded, setExpanded] = useState(false);
  const { can } = useSession();
  const allowed = can("can_earnings");
  const e = useApi(allowed ? "earnings:7" : null, (signal) => unwrap(api.GET("/v1/earnings", { params: { query: { days: 7 } }, signal })));
  return (
    <Card title="Earnings this week" id="earnings">
      {!allowed ? <Locked title="The 7-day earnings calendar is part of Pro" plan="pro" preview={<LockedPreview kind="earnings" />}>Who reports today stays free. Pro adds the next 7 days, before or after the bell.</Locked>
        : e.error && !e.data ? <ErrorState error={e.error} onRetry={e.reload} what="the earnings calendar" />
        : !e.data ? <Skeleton rows={4} label="Loading earnings" />
        : e.data.length === 0 ? <Empty title="No earnings on file for the next 7 days." />
        : (
          <ul className="rows">
            {(expanded ? e.data : e.data.slice(0, 5)).map((r, i, shown) => (
              <Fragment key={`${r.ticker}-${r.earnings_date}`}>
              {(i === 0 || shown[i - 1]?.earnings_date !== r.earnings_date) && <li className="cap strong earnings-date">{r.days_until === 0 ? "Today" : r.days_until === 1 ? "Tomorrow" : shortDate(r.earnings_date)}</li>}
              <li className="row">
                <TickerLink ticker={r.ticker} />
                <span className="grow" />
                {r.time && <Pill>{r.time === "bmo" ? "Before open" : r.time === "amc" ? "After close" : r.time.toUpperCase()}</Pill>}
              </li></Fragment>
            ))}
          </ul>
        )}
      {allowed && e.data && e.data.length > 5 && <button type="button" className="btn btn-sm" aria-expanded={expanded} onClick={() => setExpanded((v) => !v)}>{expanded ? "Show fewer earnings" : `View all ${e.data.length} earnings`}</button>}
    </Card>
  );
}

function Narrative() {
  const act = useAction();
  const [fresh, setText] = useState<Schemas["AIText"] | null>(null);
  // HSF writes the narrative after each market scan; show that one without a click.
  const saved = useApi("brief-narrative-saved", (signal) =>
    unwrap(api.GET("/v1/ai/brief-narrative", { params: { query: { saved: true } }, signal })));
  const text = fresh ?? (saved.data?.text ? saved.data : null);
  return (
    <Card title="AI market narrative" id="ai" source="ai">
      {!fresh && text?.auto && <p className="cap" data-testid="auto-written">Written automatically after the {text.snapshot_time ? etTime(text.snapshot_time) : "latest"} scan.</p>}
      {text?.text ? <AIText text={text.text} /> : text ? <p className="cap">Nothing to summarize yet today.</p>
        : <p className="cap">A short read of today&apos;s brief, written by Claude from the data on this page.</p>}
      <ErrorLine error={act.error} />
      <div className="row-actions">
        <button type="button" className="btn" disabled={act.busy}
          onClick={() => void act.run(async () => { setText(await unwrap(api.GET("/v1/ai/brief-narrative"))); return true; })}>
          {act.busy ? "Writing…" : text ? "Write it again" : "Write narrative"}
        </button>
      </div>
      <p className="cap">AI commentary can be wrong. Research only, not investment advice.</p>
    </Card>
  );
}

const REPORTING_SHOWN = 20;

/** Today's reporters, most relevant first: the user's watchlist, then stocks in today's
 * scan (opportunities, gappers, movers, breakouts), then the rest A to Z. A heavy day has
 * hundreds, so the card shows the first 20 and expands in place. */
export function rankReporters(tickers: string[], watch: Set<string>, inScan: Set<string>): string[] {
  const group = (t: string) => (watch.has(t) ? 0 : inScan.has(t) ? 1 : 2);
  return [...new Set(tickers.map((t) => t.toUpperCase()))]
    .sort((a, c) => group(a) - group(c) || a.localeCompare(c));
}

function ReportingToday({ b }: { b: Brief }) {
  const { can, me } = useSession();
  const [expanded, setExpanded] = useState(false);
  const { chosen } = useScannerWatchlists(0, Boolean(me));
  const detail = useApi(chosen ? `wl:${chosen.id}` : null, (signal) => watchlists.get(chosen!.id, signal));
  const watch = new Set((detail.data?.items ?? []).map((i) => i.ticker.toUpperCase()));
  const inScan = new Set<string>([
    ...(b.opportunities as { ticker?: unknown }[]).map((o) => String(o.ticker ?? "")),
    ...b.gappers.map((g) => g.ticker), ...b.gainers.map((g) => g.ticker), ...b.losers.map((g) => g.ticker),
    ...b.top_breakout_scores.map((t) => String(t.ticker ?? "")), ...b.golden_crosses,
  ].filter(Boolean).map((t) => t.toUpperCase()));
  const ranked = rankReporters(b.earnings_today, watch, inScan);
  const shown = expanded ? ranked : ranked.slice(0, REPORTING_SHOWN);
  return (
    <Card title="Reporting today" aside={`${ranked.length} ${ranked.length === 1 ? "company" : "companies"}`} id="et">
      <div className="chips" data-testid="reporting-today">
        {shown.map((t) => <span key={t} title={watch.has(t) ? "On your watchlist" : inScan.has(t) ? "In today's scan" : undefined}><TickerLink ticker={t} /></span>)}
      </div>
      {(watch.size > 0 || inScan.size > 0) && !expanded && <p className="cap">Your watchlist and today&apos;s scan picks first.</p>}
      <div className="row-actions">
        {ranked.length > REPORTING_SHOWN && (
          <button type="button" className="btn btn-sm" aria-expanded={expanded} onClick={() => setExpanded((v) => !v)}>
            {expanded ? "Show fewer" : `Show all ${ranked.length}`}
          </button>
        )}
        <Link className="btn btn-sm" href="/scanner?signal=earnings">Open in Scanner</Link>
      </div>
      {!can("can_earnings") && <p className="cap">Free on every plan. Pro adds the 7-day calendar with before or after the bell timing.</p>}
    </Card>
  );
}

function BriefBody({ b }: { b: Brief }) {
  const { can } = useSession();
  return (
    <>
      <BriefGlance b={b} />
      <div className="brief-dashboard">
        <div className="brief-center">
          <MarketPulse b={b} />
          <OpportunityRadar b={b} />
          {can("can_ai_notes") && <Narrative />}
        </div>
        <div className="brief-left">
            <Card title="Top movers" id="gainers" source="data"><MoverBars gainers={b.gainers} losers={b.losers} /></Card>
            <Card title="Gappers" id="gap" source="data">
              <MoverList rows={b.gappers.map((g) => ({ ticker: g.ticker, chg_pct: g.gap_pct, extra: `${price(g.last)}${g.earnings_days != null ? ` · earnings in ${g.earnings_days}d` : ""}` }))} empty="No gappers in this snapshot." />
            </Card>
            <Card title="Sectors" id="sectors" source="data">
              <SectorHeat sectors={b.sectors} />
              <SectorStrengthList />
            </Card>
        </div>
        <aside className="brief-right">
          <Earnings />
          <Card title="Golden crosses" id="gc">
            {b.golden_crosses.length ? <div className="chips">{b.golden_crosses.map((t) => <TickerLink key={t} ticker={t} />)}</div> : <p className="cap">None today.</p>}
          </Card>
          <details><summary>Model details</summary>
          <Card title="Breakout scores" id="bo" source="ranking">
            {b.top_breakout_scores.length ? (
              <ul className="rows">{b.top_breakout_scores.map((t) => <li key={String(t.ticker)} className="row"><TickerLink ticker={String(t.ticker)} /><span className="grow" /><span className="mono">{String(t.score ?? "—")}</span></li>)}</ul>
            ) : <p className="cap">None in this snapshot.</p>}
          </Card>
          <Card title="PreBreakout picks" id="pb" source="model">
            {b.prebreakout_locked ? <Locked title="PreBreakout is part of Premium" plan="premium">The model&apos;s top candidates before they break out.</Locked>
              : b.prebreakout_picks.length ? (
                <ul className="rows">{b.prebreakout_picks.map((p) => <li key={p.ticker} className="row"><TickerLink ticker={p.ticker} /><span className="grow" /><span className="mono">{probPct(p.prob)}</span></li>)}</ul>
              ) : <p className="cap">No PreBreakout picks in this snapshot.</p>}
          </Card>
          </details>
          {b.earnings_today.length > 0 && <ReportingToday b={b} />}
        </aside>
      </div>
    </>
  );
}

export function BriefView() {
  const brief = useApi("brief", (signal) => unwrap(api.GET("/v1/brief", { signal })));
  const b = brief.data;
  return (
    <div className="stack">
      <section className="page-head">
        <div>
          <h1 className="h1">Market Brief</h1>
          <p className="cap">
            {b?.available ? `${PHASE[b.phase ?? ""] ?? "Snapshot"} · snapshot ${etTime(b.snapshot_time)}` : "The day's market snapshot from HSF scans."}
          </p>
        </div>
      </section>
      <DataFreshness info={b?.freshness} />
      <MarketConditionBadge />
      {brief.error && b && <ErrorLine error={brief.error} />}
      {brief.error && !b ? <ErrorState error={brief.error} onRetry={brief.reload} what="the Market Brief" />
        : !b ? <div className="brief-center"><Card title="Market Pulse" id="pulse"><Skeleton rows={6} label="Loading Market Pulse" /></Card><Card title="HSF Opportunity Radar" id="opps"><Skeleton rows={6} label="Loading Opportunity Radar" brand={false} /></Card></div>
        : !b.available ? <Card><Empty title="Today's brief isn't ready yet.">It appears after the day&apos;s first scan snapshot.</Empty></Card>
        : <BriefBody b={b} />}
      <p className="cap">Snapshot data from HSF scans, not live quotes.</p>
    </div>
  );
}
