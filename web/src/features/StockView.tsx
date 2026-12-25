"use client";

import Link from "@/components/Link";
import { useState } from "react";
import type { FormEvent, MouseEvent } from "react";

import { api, unwrap } from "@/api/client";
import { alertRules } from "@/api/userData";
import type { Schemas } from "@/api/client";
import { backLabel, usePreviousPage } from "@/components/AppShell";
import { AIText } from "@/components/AIText";
import { SectionNav } from "@/components/SectionNav";
import { TickerLogo } from "@/components/TickerLogo";
import { Card, Empty, ErrorLine, ErrorState, Locked, Pill, Skeleton } from "@/components/ui";
import { useAction } from "@/hooks/useAction";
import { useApi } from "@/hooks/useApi";
import { useCompanyName } from "@/lib/companyNames";
import { compact, etTime, pct, price, probPct, setupLabel, shortDate } from "@/lib/format";

import { DEFAULT_PLAN_PREFS, loadPlanPrefs, savePlanPrefs, validPrefs } from "@/lib/planPrefs";
import type { PlanPrefs } from "@/lib/planPrefs";
import { stateHorizon } from "@/lib/researchTime";

import { StockIndicatorEvidence } from "./IndicatorEvidence";

import { SectorStrengthLine } from "./SectorStrength";
import { SnapshotTime } from "./SnapshotTime";
import { SimilarSetups, SymbolEvidence } from "./OutcomeEvidence";
import { describeAlert } from "./AlertForm";
import { MarketConditionBadge } from "./MarketCondition";
import { PriceAlertButton } from "./PriceAlert";
import { PickupLine } from "./Pickup";
import { PriceChart, type ChartEvent } from "./PriceChart";
import { ScoreHistory } from "./ScoreHistory";
import { SaveToWatchlistButton } from "./SaveToWatchlist";
import { OpenInWebull } from "./OpenInWebull";
import { ShareStockButton } from "./ShareStock";
import { SmartAlerts } from "./SmartAlerts";
import { StockFilings, StockNews } from "./StockNews";
import type { StockExtras } from "./StockNews";

type Stock = Schemas["StockDetail"];

const SIGNAL_NAMES: Record<string, string> = {
  golden_cross: "Golden Cross", breakout: "Breakout", prebreakout: "PreBreakout", gapper: "Gapper", gainer: "Gainer",
};
const etDay = (d: Date) => d.toLocaleDateString("en-CA", { timeZone: "America/New_York" });

/** The sessions where the scans saw a signal start, for the price chart. */
/** Sector, industry and market cap from Nasdaq's stock screener (refreshed weekly). */
export function CompanyFacts({ facts }: { facts?: Schemas["CompanyFacts"] | null }) {
  if (!facts || (!facts.sector && !facts.industry && facts.market_cap == null)) return null;
  return (
    <dl className="company-facts cap" aria-label="Company facts">
      {facts.market_cap != null && <div><dt>Market cap</dt><dd className="mono">${compact(facts.market_cap)}{facts.size ? ` · ${facts.size} cap` : ""}</dd></div>}
      {facts.sector && <div><dt>Sector</dt><dd>{facts.sector}<SectorStrengthLine sector={facts.sector} /></dd></div>}
      {facts.industry && <div><dt>Industry</dt><dd>{facts.industry}</dd></div>}
    </dl>
  );
}

export function signalEvents(s: Stock): ChartEvent[] {
  return s.lifecycle.flatMap((e) => (e.time && e.signals_added.length
    ? [{ date: etDay(new Date(e.time)), label: e.signals_added.map((k) => SIGNAL_NAMES[k] ?? k).join(", ") }]
    : []));
}

/** earnings_days counts from today (ET); the chart wants the date. */
export function earningsDate(days: number | null | undefined, nowMs = Date.now()): string | null {
  if (days == null || days < 0) return null;
  const d = new Date(`${etDay(new Date(nowMs))}T12:00:00Z`);
  d.setUTCDate(d.getUTCDate() + days);
  return d.toISOString().slice(0, 10);
}

const MOVEMENT: Record<string, string> = {
  RISING: "Rising since the previous scan", FALLING: "Falling since the previous scan", UNCHANGED: "Unchanged since the previous scan",
  NEW: "New to the ranked list", NO_BASELINE: "No earlier score to compare", VERSION_CHANGED: "Score model changed since the last reading",
};

function label(k: string): string {
  return k.replace(/_/g, " ").replace(/^\w/, (c) => c.toUpperCase());
}

function List({ items, empty }: { items: string[]; empty: string }) {
  return items.length ? <ul className="bullets">{items.map((r) => <li key={r}>{r}</li>)}</ul> : <p className="cap">{empty}</p>;
}

export function movementText(s: Stock): string {
  if (s.movement === "RISING" && s.score_change != null) return `Rising +${s.score_change} since the previous scan`;
  if (s.movement === "FALLING" && s.score_change != null) return `Falling ${s.score_change} since the previous scan`;
  if (s.movement) return MOVEMENT[s.movement] ?? s.movement;
  return "No earlier HSF reading to compare";
}

function decisionState(s: Stock): string {
  if (s.hsf_score === null || s.hsf_score === undefined) return "Not ranked";
  const status = s.status ? `${s.status[0]}${s.status.slice(1).toLowerCase()}` : "Ranked";
  const suffix = s.movement === "RISING" ? " and rising" : s.movement === "FALLING" ? " and fading" : "";
  return `${status} · HSF ${s.hsf_score}${suffix}`;
}

function DecisionSnapshot({ s }: { s: Stock }) {
  const empty = s.hsf_score === null || s.hsf_score === undefined;
  return (
    <Card title="Decision snapshot" id="snapshot" className="snapshot-card">
      <div className="tiles snapshot-tiles">
        <div className="tile"><span className="cap">HSF state</span><p className="tile-value small">{decisionState(s)}</p></div>
        <div className="tile"><span className="cap">Change</span><p className="tile-value small">{movementText(s)}</p></div>
        <div className="tile"><span className="cap">Main reason</span><p className="body-sm">{s.reasons[0] ?? (empty ? "Not ranked in the latest scan." : "No reason recorded.")}</p></div>
        <div className="tile"><span className="cap">Next check</span><p className="body-sm">{s.watch_next[0] ?? (s.risks[0] ? s.risks[0] : "Check after the next scheduled scan.")}</p></div>
      </div>
      {empty && <p className="cap">Useful next steps: watch {s.ticker}, set a price alert, or reopen this page after the next market scan.</p>}
    </Card>
  );
}

/** Price facts from the cached daily bars, for names the latest scan didn't rank. */
export function barFacts(bars: Stock["bars"]) {
  const last = bars.at(-1);
  const prev = bars.at(-2);
  if (!last) return null;
  const dayChange = prev && prev.close ? ((last.close - prev.close) / prev.close) * 100 : null;
  const sma50 = last.sma50 ?? (bars.length >= 50 ? bars.slice(-50).reduce((a, b) => a + b.close, 0) / 50 : null);
  const vs50 = sma50 ? ((last.close - sma50) / sma50) * 100 : null;
  const high = Math.max(...bars.map((b) => b.high ?? b.close));
  const fromHigh = Number.isFinite(high) && high > 0 ? ((last.close - high) / high) * 100 : null;
  return { dayChange, vs50, fromHigh, sessions: bars.length };
}

function earningsText(days: number | null | undefined): string {
  if (days === null || days === undefined || days < 0) return "None on the HSF calendar";
  if (days === 0) return "Today";
  if (days === 1) return "Tomorrow";
  return `In ${days} days`;
}

const signed = (v: number | null) => (v === null || !Number.isFinite(v) ? "—" : `${v > 0 ? "+" : ""}${v.toFixed(1)}%`);
const tone = (v: number | null) => (v === null ? "" : v > 0 ? "up" : v < 0 ? "down" : "");

/** One tap: a "New HSF setup" smart alert on this ticker, so the user hears when it gets ranked. */
function RankedAlertButton({ ticker, onAdded }: { ticker: string; onAdded: () => void }) {
  const rules = useApi("alert-rules", (signal) => alertRules.list(signal));
  const act = useAction();
  const [done, setDone] = useState(false);
  const sym = ticker.toUpperCase();
  const has = done || (rules.data?.rules ?? []).some((r) => r.rule_type === "SETUP_APPEARED" && r.ticker === sym);
  if (rules.error && !rules.data) {
    if (rules.error.status === 404) return null;
    return <ErrorState error={rules.error} onRetry={rules.reload} what="your alerts" />;
  }
  if (!rules.data) return null;
  if (has) return <p className="cap" role="status">You&apos;ll get an alert when {sym} becomes a ranked setup. Manage it on <Link href="/alerts">Alerts</Link>.</p>;
  if (rules.data.used >= rules.data.limit) return <p className="cap">All your alerts are in use. Free one on <Link href="/alerts">Alerts</Link> to get told when {sym} gets ranked.</p>;
  const add = () => void act.run(async () => {
    await alertRules.create({ rule_type: "SETUP_APPEARED", ticker: sym, enabled: true, delivery_channels: ["in_app"] });
    setDone(true);
    rules.reload();
    onAdded();
    return true;
  });
  return (
    <>
      <button type="button" className="btn" onClick={add} disabled={act.busy}>{act.busy ? "Adding…" : `Alert me if ${sym} gets ranked`}</button>
      <ErrorLine error={act.error} />
    </>
  );
}

/** For names the latest scan didn't rank: what we know from price, instead of empty HSF fields. */
function UnrankedSnapshot({ s, onAlert }: { s: Stock; onAlert: () => void }) {
  const f = barFacts(s.bars);
  const highLabel = f && f.sessions >= 100 ? "From 6-month high" : f ? `From ${f.sessions}-day high` : "";
  const why = s.in_latest_scan
    ? `${s.ticker} was scanned at ${s.scan_at ? etTime(s.scan_at) : "the latest scan"} but didn't qualify as an HSF setup.`
    : `${s.ticker} wasn't among the ranked setups in the latest market scan${s.scan_at ? ` (${etTime(s.scan_at)})` : ""}.`;
  const lastReading = s.from_history && s.hsf_score != null
    ? ` Its last recorded HSF reading was ${s.hsf_score}${s.status ? ` (${s.status[0]}${s.status.slice(1).toLowerCase()})` : ""}.`
    : s.hsf_score == null ? " HSF has no recorded score for it." : "";
  return (
    <Card title="Not in today's ranked setups" id="snapshot" className="snapshot-card unranked-card">
      <p className="body-sm">{why}{lastReading} HSF ranks a stock when a setup like a breakout, gap or golden cross shows up.</p>
      {f && (
        <div className="tiles snapshot-tiles">
          <div className="tile"><span className="cap">Last session</span><p className={`tile-value small mono ${tone(f.dayChange)}`}>{signed(f.dayChange)}</p></div>
          <div className="tile"><span className="cap">vs 50-day average</span><p className={`tile-value small mono ${tone(f.vs50)}`}>{signed(f.vs50)}</p></div>
          <div className="tile"><span className="cap">{highLabel}</span><p className="tile-value small mono">{signed(f.fromHigh)}</p></div>
          <div className="tile"><span className="cap">Next earnings</span><p className="tile-value small">{earningsText(s.earnings_days)}</p></div>
        </div>
      )}
      <div className="row-actions"><RankedAlertButton ticker={s.ticker} onAdded={onAlert} /></div>
    </Card>
  );
}

/** "3 saved scan observations · none matured yet" rather than "0 reached +4%" before any outcome exists. */
export function observationLine(ticker: string, sum: { observations?: number; matured?: number; positive?: number }): string {
  const head = `${ticker}: ${sum.observations} saved scan observation${sum.observations === 1 ? "" : "s"}`;
  if (sum.matured == null) return `${head} · outcome counts unavailable.`;
  if (sum.matured === 0) return `${head} · none matured yet, so there is no outcome to report.`;
  return `${head} · ${sum.matured} matured · ${sum.positive ?? "unavailable"} of ${sum.matured} reached +4% within 5 trading days.`;
}

/** Sample size in words, from the matured count (the same 10 / 30 / 100 cut-offs the API labels with).
 * It describes how many observations there are, never how reliable the result is. */
export function sampleCoverage(n: number | null | undefined): string {
  if (n == null || !Number.isFinite(n)) return "";
  const size = n < 10 ? "too few to read" : n < 30 ? "small" : n < 100 ? "moderate" : "large (100+)";
  return ` Sample size: ${size}; this describes how many observations there are, not how reliable the result is.`;
}

function Historical({ s, ranked }: { s: Stock; ranked: boolean }) {
  if (s.historical_locked) {
    return <Locked title="Historical research is part of Pro" plan="pro">How past HSF readings in this score range played out, how similar past setups moved over 1, 3 and 5 days, and this ticker&apos;s own record.</Locked>;
  }
  const ctx = s.historical_context as { bucket?: string; positive_rate?: number; n?: number; confidence?: string; sufficient?: boolean } | null | undefined;
  const sum = s.history_summary as { observations?: number; matured?: number; positive?: number } | null | undefined;
  const coh = s.outcome_cohort as { status?: string; score_band?: string; horizon?: string; comparable?: number; follow_through_rate?: number | null; evidence_strength?: string } | null | undefined;
  return (
    <div className="stack historical-evidence">
      <section aria-label="Ticker signal history" className="stack-sm">
        <h3 className="strong">Ticker signal history</h3>
        <SymbolEvidence ticker={s.ticker} />
        <p className="cap">Signals group saved readings into one record per ticker per entry day. They can differ from the individual observation counts below.</p>
      </section>
      {sum && sum.observations != null && <section aria-label="Saved ticker observations" className="stack-sm">
        <h3 className="strong">Saved ticker observations</h3>
        <p className="body-sm">{observationLine(s.ticker, sum)}</p>
        <p className="cap">Individual saved readings, including multiple readings on a day. Counts come from this ticker’s stored history, which can cover a different period from the grouped signal record. A pending reading is not a negative outcome.</p>
      </section>}
      {ctx && <section aria-label="Price outcomes by score range" className="stack-sm">
        <h3 className="strong">Price outcomes by score range</h3>
        {ctx.sufficient && ctx.positive_rate != null ? <p className="body-sm">HSF {ctx.bucket}: {Math.round(ctx.positive_rate * 100)}% reached +4% within 5 trading days · {ctx.n ?? "Unavailable"} matured observations across tickers.</p>
          : <p className="body-sm">HSF {ctx.bucket}: still building history · {ctx.n ?? "Unavailable"} matured observations.</p>}
        <p className="cap">Measures the largest price rise over 5 trading days; a 5-day return is used when that rise is unavailable. This is not a realized trading win rate.{sampleCoverage(ctx.n)}</p>
      </section>}
      {coh && coh.follow_through_rate != null && <section aria-label="Setup persistence" className="stack-sm">
        <h3 className="strong">Setup persistence</h3>
        <p className="body-sm">{Math.round(coh.follow_through_rate * 100)}% persisted or strengthened · {coh.comparable ?? "Unavailable"} comparable observations with {coh.status} status and HSF {coh.score_band}.</p>
        <p className="cap">Compared with {stateHorizon(coh.horizon)}. This measures HSF state, not price return. Elapsed hours include weekends and holidays.{coh.evidence_strength ? ` Sample coverage: ${String(coh.evidence_strength).toLowerCase()}; this describes sample size, not predictive reliability.` : ""}</p>
      </section>}
      <p className="cap">These records use different units, cohorts and horizons. They are descriptive research, not forecasts or evidence that this setup will work.</p>
      {ranked && s.hsf_score != null && Number.isFinite(s.hsf_score) && (
        <SimilarSetups score={s.hsf_score} setup={s.primary_setup} setupName={s.primary_setup ? setupLabel(s.primary_setup) : undefined} />
      )}
    </div>
  );
}

/** Back to the page the user came from (keeping its filters and scroll), else the Scanner. */
function BackLink() {
  const prev = usePreviousPage();
  const label = backLabel(prev);
  if (!prev || !label) return <Link href="/scanner" className="back">← Back to Scanner</Link>;
  const back = (e: MouseEvent) => {
    if (e.metaKey || e.ctrlKey || e.shiftKey || e.button !== 0) return;
    e.preventDefault();
    window.history.back();
  };
  return <Link href={prev} className="back" onClick={back}>← {label}</Link>;
}

const signedPct = (v: number) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v).toFixed(1)}%`;

/** Pro: the API's trade plan for a name in the latest scan, rebuilt from the live price when
 * there is one. The stop goes where the stock's named setup is proven wrong (else half the
 * 20-day volatility), with an ADR noise check, how past picks of that setup dipped, a size
 * capped by "max in one stock", the breakout trigger, a don't-chase line and plain warnings. */
function TradePlan({ s }: { s: Stock }) {
  const [saved] = useState<PlanPrefs>(() => (typeof window === "undefined" ? DEFAULT_PLAN_PREFS : loadPlanPrefs()));
  const [size, setSize] = useState(String(saved.size));
  const [risk, setRisk] = useState(String(saved.risk));
  const [maxPos, setMaxPos] = useState(String(saved.maxPos));
  const [q, setQ] = useState<PlanPrefs>(saved);
  const plan = useApi(`plan:${s.ticker}:${q.size}:${q.risk}:${q.maxPos}`, (signal) =>
    unwrap(api.GET("/v1/stocks/{ticker}/plan", { params: { path: { ticker: s.ticker }, query: { account_size: q.size, risk_pct: q.risk, max_position_pct: q.maxPos } }, signal })));
  const next = { size: Number(size), risk: Number(risk), maxPos: Number(maxPos) };
  const valid = validPrefs(next);
  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (valid) { setQ(next); savePlanPrefs(next); }
  };
  const p = plan.data;
  const liq = p?.liquidity;
  const rule = p?.stop_rule;
  const dips = p?.setup_dips;
  return (
    <div className="stack-sm">
      <MarketConditionBadge compact />
      <form className="inline-form" onSubmit={submit} aria-label="Trade plan settings">
        <label className="field"><span>Account size ($)</span><input inputMode="decimal" value={size} onChange={(e) => setSize(e.target.value)} /></label>
        <label className="field"><span>Risk per trade (%)</span><input inputMode="decimal" value={risk} onChange={(e) => setRisk(e.target.value)} /></label>
        <label className="field"><span>Max in one stock (%)</span><input inputMode="decimal" value={maxPos} onChange={(e) => setMaxPos(e.target.value)} /></label>
        <button type="submit" className="btn" disabled={!valid || plan.loading}>Update</button>
      </form>
      {!valid && <p className="form-error">Account size from $100, risk above 0% up to 10%, max in one stock above 0% up to 100%.</p>}
      {plan.error && !p ? (plan.error.status === 404 ? <p className="cap">{plan.error.message}</p> : <ErrorState error={plan.error} onRetry={plan.reload} what="the trade plan" />)
        : !p ? <Skeleton rows={3} label="Loading the trade plan" /> : (
          <>
            {rule && <p className="plan-rule" data-testid="plan-stop-rule">
              {rule.source === "setup" && rule.setup_name ? <span className="chip setup-chip">{rule.setup_name}</span> : <Pill>No setup stop</Pill>}{" "}
              <span className="cap">Stop goes {rule.source === "setup" ? rule.rule : `at ${rule.rule}`}{rule.level != null ? ` (${price(rule.level)})` : ""}.</span>
            </p>}
            {(p.warnings ?? []).length > 0 && (
              <ul className="plan-warnings" aria-label="Before you trade">
                {p.warnings!.map((w) => <li key={w}>{w}</li>)}
              </ul>
            )}
            <dl className="kv">
              <div><dt>{p.entry_source === "live" ? "Entry (live price)" : "Entry (scan price)"}</dt><dd className="mono">{price(p.entry)}
                {p.entry_source === "live" && p.scan_price != null && <span className="cap"> scan {price(p.scan_price)}{p.moved_since_scan_pct != null ? `, ${p.moved_since_scan_pct >= 0 ? "+" : ""}${p.moved_since_scan_pct.toFixed(1)}%` : ""}</span>}</dd></div>
              {p.trigger != null && <div><dt>Breakout trigger</dt><dd className="mono">{price(p.trigger)} <span className="cap">(20-day high)</span></dd></div>}
              {p.chase_limit != null && <div><dt>Don&apos;t chase above</dt><dd className="mono">{price(p.chase_limit)}</dd></div>}
              <div><dt>Stop</dt><dd className="mono">{price(p.stop)} <span className="cap">(−{p.stop_pct.toFixed(1)}%)</span></dd></div>
              {p.stop_adr != null && p.adr != null && <div><dt>Stop vs a normal day</dt><dd className="mono" data-testid="plan-stop-adr">{p.stop_adr.toFixed(1)}× ADR <span className="cap">(ADR {price(p.adr)})</span></dd></div>}
              {p.targets.map((t, i) => <div key={t}><dt>Target {i + 1}</dt><dd className="mono">{price(t)} <span className="cap">({p.target_r[i]}R)</span></dd></div>)}
              <div><dt>Shares</dt><dd className="mono" data-testid="plan-shares">{p.shares.toLocaleString()} <span className="cap">
                {p.position_pct_of_account != null ? `${p.position_pct_of_account.toFixed(0)}% of account · ` : ""}risks {price(p.risk_if_stopped ?? p.risk_budget)} if stopped</span></dd></div>
              {liq?.dollar_volume_20d != null && <div><dt>Avg daily $ volume</dt><dd className="mono">${(liq.dollar_volume_20d / 1e6).toFixed(1)}M
                {liq.position_pct_of_volume != null && <span className="cap"> · you&apos;d be {liq.position_pct_of_volume.toFixed(2)}%</span>}</dd></div>}
              {liq?.spread_pct != null && <div><dt>Bid-ask spread</dt><dd className="mono">{liq.spread_pct.toFixed(2)}%</dd></div>}
            </dl>
            {p.capped_by_position && p.shares_by_risk != null && <p className="cap" data-testid="plan-capped">
              Your risk budget alone would allow {p.shares_by_risk.toLocaleString()} shares; capped by max in one stock ({q.maxPos}%).</p>}
            {dips && dips.dip_median != null && <p className="cap" data-testid="plan-dips">
              Past {dips.name} picks ({dips.matured.toLocaleString()}) dipped a typical {signedPct(dips.dip_median)} below entry within 5 days
              {dips.dip_4_rate != null ? `; ${dips.dip_4_rate.toFixed(0)}% dipped 4% or more` : ""}
              {dips.dip_8_rate != null ? `, ${dips.dip_8_rate.toFixed(0)}% dipped 8% or more` : ""}
              {dips.winner_dip_p80 != null ? `. Most that ended up higher never dipped past ${signedPct(dips.winner_dip_p80)}` : ""}.</p>}
            <div className="row-actions">
              {p.trigger != null && <PriceAlertButton type="trigger" ticker={s.ticker} at={p.trigger} label="Alert me at the trigger"
                note="Fires within about a minute when price reaches the trigger on strong volume, during market hours." />}
              <PriceAlertButton ticker={s.ticker} at={p.stop} direction="below" label="Alert me at the stop" />
            </div>
          </>
        )}
      <p className="cap">Stop where the setup is proven wrong (breakout: under the 20-day high it cleared; pullback: under the 10-day average; gap and go: under today&apos;s open; coiled: under the 10-day low), otherwise half the 20-day volatility, kept between 2% and 8%. Targets at 1.5R and 3R. Don&apos;t chase above the scan price plus half the planned risk. Prices are from a single exchange feed and can lag the full market by a moment. Educational only, not advice.</p>
    </div>
  );
}

/** Premium: an AI note on this name's latest scan result, generated on request. */
function AINote({ s }: { s: Stock }) {
  const act = useAction();
  const [fresh, setNote] = useState<Schemas["AIText"] | null>(null);
  // A note HSF already wrote for this scan (newly ranked watchlist stocks get one automatically).
  const saved = useApi(`ai-note-saved:${s.ticker}`, (signal) =>
    unwrap(api.GET("/v1/ai/notes/{ticker}", { params: { path: { ticker: s.ticker } }, signal })));
  const note = fresh ?? (saved.data?.text ? saved.data : null);
  const run = () => void act.run(async () => {
    setNote(await unwrap(api.POST("/v1/ai/notes/{ticker}", { params: { path: { ticker: s.ticker } } })));
    return true;
  });
  return (
    <div className="stack-sm">
      {!fresh && note?.auto && <p className="cap" data-testid="auto-written">Already written for the latest scan{note.written_at ? ` (${etTime(note.written_at)})` : ""}.</p>}
      {note ? (note.text ? <AIText text={note.text} /> : <p className="cap">Nothing to explain: {s.ticker} isn&apos;t in the latest scan.</p>)
        : <p className="cap">A short research note on why {s.ticker} ranks where it does, written by Claude from the scan&apos;s data.</p>}
      <ErrorLine error={act.error} />
      <div className="row-actions">
        <button type="button" className="btn" onClick={run} disabled={act.busy}>{act.busy ? "Writing…" : note ? "Write it again" : "Write AI note"}</button>
      </div>
      <p className="cap">AI commentary can be wrong. Research only, not investment advice.</p>
    </div>
  );
}

const upDownClass = (v: number | null | undefined) => (v ?? 0) > 0 ? "up" : (v ?? 0) < 0 ? "down" : "";

export function StockView({ s, premium, pro = false, aiNotes = false, onChanged, extras }: {
  s: Stock; premium: boolean; pro?: boolean; aiNotes?: boolean; onChanged?: () => void; extras?: StockExtras;
}) {
  const comps = Object.entries(s.score_components || {}).filter(([, v]) => Number.isFinite(v));
  const compMax = Math.max(1, ...comps.map(([, v]) => Math.abs(v)));
  const noScore = s.hsf_score === null || s.hsf_score === undefined;
  const lastBar = s.bars.at(-1);
  const ranked = s.in_latest_scan && s.has_setup;
  const [rulesVersion, setRulesVersion] = useState(0);
  const alertAdded = () => { setRulesVersion((v) => v + 1); onChanged?.(); };
  const companyName = useCompanyName(s.ticker);

  return (
    <div className="stack">
      <BackLink />
      <section className="page-head">
        <div className="stack-sm">
          <div className="title-row">
            <TickerLogo ticker={s.ticker} size={36} />
            <h1 className="h1 mono">{s.ticker}</h1>
            {s.primary_setup && <Pill>{setupLabel(s.primary_setup)}</Pill>}
            {s.status && <Pill tone={s.status === "STRONG" ? "up" : s.status === "CAUTION" || s.status === "FADING" ? "warn" : undefined}>{s.status}</Pill>}
          </div>
          {companyName && <p className="cap stock-company">{companyName}</p>}
          <CompanyFacts facts={s.company} />
          {s.price !== null && s.price !== undefined ? (
            <div className="quote">
              <span className="mono big">{price(s.price)}</span>
              <span className={`mono ${(s.change_pct ?? 0) > 0 ? "up" : (s.change_pct ?? 0) < 0 ? "down" : "cap"}`}>{pct(s.change_pct)}</span>
              <span className="cap">{s.from_history ? "from the last recorded observation" : s.scan_at ? `at the ${etTime(s.scan_at)} scan` : ""}, not a live quote</span>
            </div>
          ) : lastBar ? <div className="quote"><span className="mono big">{price(lastBar.close)}</span><span className="cap">Daily close through {shortDate(s.bars_as_of ?? lastBar.date)} · not a live quote; no scan price available.</span></div> : <p className="cap">No price from the scans.</p>}
          <PickupLine pickup={s.pickup} last={s.price} />
        </div>
        <div className="row-actions">
          <SaveToWatchlistButton ticker={s.ticker} inLists={s.watchlists.map((w) => w.id)} onSaved={onChanged}
            label={s.watchlists.length ? `Watch ${s.ticker} elsewhere` : `Watch ${s.ticker}`} />
          <PriceAlertButton ticker={s.ticker} at={s.price} label={s.price != null ? `Alert near ${price(s.price)}` : "Set price alert"}
            note={s.price != null ? `Last scan price ${price(s.price)}${s.scan_at ? ` at ${etTime(s.scan_at)}` : ""}, not a live quote.` : undefined} onCreated={onChanged} />
          <ShareStockButton ticker={s.ticker} />
          <OpenInWebull ticker={s.ticker} />
        </div>
      </section>

      <SectionNav label={`${s.ticker} sections`} items={[["snapshot", "Overview"], ["price", "Chart"], ["indicators", "RSI / MACD"], ["score", "HSF Score"], ["signals", "Signals"],
        ["risks", "Risks"], ["hist", "History"], ["plan", "Trade plan"], ["ai", "AI note"], ["news", "News"], ["filings", "Filings"]]} />

      {ranked ? <DecisionSnapshot s={s} /> : <UnrankedSnapshot s={s} onAlert={alertAdded} />}
      <StockIndicatorEvidence s={s} />

      <div className="split stock-split">
        <div className="col-main">
          <Card title="Price" id="price" source="data" className="price-card" aside={s.bars_as_of ? `Daily bars through ${shortDate(s.bars_as_of)}` : undefined}>
            {s.bars.length >= 2 ? <PriceChart bars={s.bars} events={signalEvents(s)} earningsDate={earningsDate(s.earnings_days)} volumeFeed={s.volume_feed} /> : <Empty title="No price history cached for this ticker.">Charts appear once daily bars are available for this ticker.</Empty>}
          </Card>
          {/* The first reason is already the snapshot's "Main reason". */}
          {s.reasons.length > 1 && (
            <Card title="Other reasons it ranks" id="why" className="why-card">
              <List items={s.reasons.slice(1)} empty="" />
            </Card>
          )}
          {ranked && <div className="grid2">
            <Card title="Risks" id="risks" className="risks-card"><List items={s.risks} empty="No risk details returned by this scan. This is not an all-clear." /></Card>
            <Card title="What to watch" id="watch" className="watch-card"><List items={s.watch_next} empty="Nothing specific to watch yet." /></Card>
          </div>}
          <Card title="Historical context" id="hist"><Historical s={s} ranked={ranked} /></Card>
          {s.in_latest_scan && s.has_setup && (
            <Card title="Trade plan" id="plan">
              {pro ? <TradePlan s={s} /> : <Locked title="Trade plans are part of Pro" plan="pro">Entry, stop, targets and position size from your account size and risk.</Locked>}
            </Card>
          )}
          {aiNotes && s.in_latest_scan && <Card title="AI note" id="ai" source="ai"><AINote s={s} /></Card>}
          <StockNews ticker={s.ticker} state={extras?.news} />
          <StockFilings ticker={s.ticker} state={extras?.filings} />
        </div>

        <aside className="col-side">
          <Card title="HSF Score" id="score" source="ranking" className="score-card" aside={s.scan_at ? <SnapshotTime at={s.scan_at} archived={s.from_history} /> : undefined}>
            {noScore ? <Empty title="No HSF Score">{s.in_latest_scan || s.scan_at ? "Not ranked in the latest scan, so it has no current score." : "It needs to be ranked in a scan first."}</Empty> : (
              <>
                <div className="score-ring" style={{ ["--p" as string]: `${s.hsf_score}%` }}>
                  <span className="mono">{s.hsf_score}</span>
                </div>
                <p className="cap">
                  {s.movement ? MOVEMENT[s.movement] ?? s.movement : ""}
                  {s.score_change ? ` (${s.score_change > 0 ? "+" : ""}${s.score_change})` : ""}
                </p>
                <p className="cap">An opportunity ranking, not a probability of profit.</p>
              </>
            )}
          </Card>

          <ScoreHistory ticker={s.ticker} />

          {comps.length > 0 && (
            <Card title="Score components" id="comps" source="ranking">
              <ul className="comps">
                {comps.map(([k, v]) => (
                  <li key={k}><span className="cap">{label(k)}</span>
                    <div className="track" aria-hidden="true"><div className="fill" style={{ width: `${(Math.abs(v) / compMax) * 100}%` }} /></div>
                    <span className="mono">{v.toFixed(1)}</span></li>
                ))}
              </ul>
            </Card>
          )}

          {(ranked || s.signals.length > 0 || s.rs_20d != null) && <Card title="Signals" id="signals">
            {s.signals.length ? <div className="chips">{s.signals.map((g) => <Pill key={g}>{setupLabel(g)}</Pill>)}</div> : <p className="cap">No active signals.</p>}
            <dl className="kv">
              <div><dt>Breakout score</dt><dd className="mono">{s.breakout_score != null && Number.isFinite(s.breakout_score) ? s.breakout_score.toFixed(1) : "—"}</dd></div>
              <div><dt>PreBreakout <span className="cap">(model probability)</span></dt><dd className="mono">{premium ? probPct(s.prob) : <Pill tone="gold">Premium</Pill>}</dd></div>
              <div><dt>Next earnings</dt><dd>{earningsText(s.earnings_days)}</dd></div>
              {s.rs_20d != null && <div><dt>vs SPY <span className="cap">(10 / 20 sessions)</span></dt>
                <dd className="mono"><span className={upDownClass(s.rs_10d)}>{pct(s.rs_10d)}</span> / <span className={upDownClass(s.rs_20d)}>{pct(s.rs_20d)}</span></dd></div>}
              {s.rs_line_high != null && <div><dt>RS line <span className="cap">(stock vs SPY)</span></dt>
                <dd>{s.rs_line_high ? <Pill tone="up">At a 50-session high</Pill> : <span className="cap">Below its 50-session high</span>}</dd></div>}
            </dl>
            {s.rs_20d != null && <p className="cap">vs SPY is the stock&apos;s move minus SPY&apos;s over the same days, from the latest scan. Display only: the HSF Score doesn&apos;t use it yet.</p>}
          </Card>}

          <Card title="Your lists and alerts" id="mine">
            {s.watchlists.length ? <div className="chips">{s.watchlists.map((w) => <Link key={w.id} href={`/watchlists?id=${w.id}`} className="pill">{w.name}</Link>)}</div> : <p className="cap">Not on your watchlists.</p>}
            {s.alerts.length ? (
              <ul className="bullets">{s.alerts.map((a) => <li key={a.id}>{describeAlert(a)}{a.enabled ? "" : " (off)"}</li>)}</ul>
            ) : <p className="cap">No alerts on {s.ticker}.</p>}
            <Link href={`/stocks/compare?symbols=${encodeURIComponent(s.ticker)}`} className="cap">Compare {s.ticker} with other stocks →</Link>
          </Card>

          <SmartAlerts key={rulesVersion} ticker={s.ticker} onChanged={onChanged} folded />
        </aside>
      </div>
    </div>
  );
}

