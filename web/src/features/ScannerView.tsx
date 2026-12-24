"use client";

import Link from "@/components/Link";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { useState } from "react";

import { ScannerDataStatus } from "@/features/ScannerDataStatus";
import { MarketConditionBadge } from "@/features/MarketCondition";
import { api, unwrap } from "@/api/client";
import { Card, Empty, ErrorState, Locked, Skeleton, UpgradeButton } from "@/components/ui";
import { AIScanPanel } from "@/features/AIScanPanel";
import { useApi } from "@/hooks/useApi";
import { useAutoRefresh } from "@/hooks/useAutoRefresh";
import { useLiveQuotes, withLiveQuotes } from "@/hooks/useLiveQuotes";
import { etTime } from "@/lib/format";
import { useSession } from "@/session/SessionProvider";

import { EarningsControls, EarningsResults, EARNINGS_WHEN, earningsLocked, readEarningsFilters, useEarningsScan } from "./EarningsScanner";
import { useWorkspace } from "@/hooks/useWorkspace";
import { DEFAULT_COLUMNS, TablePreferences } from "./TablePreferences";

import { SavedResearchViews } from "./SavedResearchViews";
import { ScanAlertButton } from "./ScanAlert";
import { QuickView } from "./QuickView";
import { SetupTable } from "./SetupTable";
import { ScannerCsvButton } from "./ScannerCsv";
import { WatchlistControls, WatchlistResults, useScannerWatchlists } from "./WatchlistScanner";

export const SIGNALS = [
  { id: "", label: "All setups" },
  { id: "breakout", label: "Breakout" },
  { id: "gapper", label: "Gapper" },
  { id: "golden_cross", label: "Golden cross" },
  { id: "gainer", label: "Gainer" },
  { id: "prebreakout", label: "PreBreakout", feature: "can_early_breakout" },
  { id: "earnings", label: "Earnings" },
  { id: "watchlist", label: "Watchlist" },
] as const;
const MIN_SCORES = [0, 40, 60, 75];
/** Price bands for the inline filter, as [id, label, min, max]. */
export const PRICE_BANDS = [
  ["", "Any price", undefined, undefined],
  ["u5", "Under $5", undefined, 5],
  ["5-20", "$5 to $20", 5, 20],
  ["20-100", "$20 to $100", 20, 100],
  ["100", "$100+", 100, undefined],
] as const;
export const RVOLS = [0, 1.5, 2, 3];
const PAGE_SIZES = [25, 50, 100];
export const SORTS = [
  { id: "score", label: "HSF Score" },
  { id: "chg_pct", label: "Change %" },
  { id: "gap_pct", label: "Gap %" },
  { id: "rvol", label: "Relative volume" },
  { id: "rs_20d", label: "vs SPY (20 sessions)" },
  { id: "prob", label: "PreBreakout", feature: "can_early_breakout" },
] as const;
type Sort = (typeof SORTS)[number]["id"];

type Signal = "golden_cross" | "breakout" | "prebreakout" | "gapper" | "gainer" | "earnings" | "watchlist";

/** Company size by market cap (Nasdaq screener); the API's `cap` filter. */
export const CAP_SIZES = [["micro", "Micro (<$300M)"], ["small", "Small ($300M-2B)"], ["mid", "Mid ($2-10B)"],
  ["large", "Large ($10-200B)"], ["mega", "Mega ($200B+)"]] as const;

/** Named rules-based setups (GET /v1/scans/latest `named_setup`). */
export const NAMED_SETUPS = [["breakout", "Breakout"], ["pullback", "Pullback in uptrend"], ["gap_and_go", "Gap and go"],
  ["coiled", "Coiled near high"], ["golden_cross", "Golden cross"], ["oversold_bounce", "Oversold bounce"]] as const;
type NamedSetupId = (typeof NAMED_SETUPS)[number][0];

export function readFilters(sp: URLSearchParams) {
  const sig = sp.get("signal") || "";
  const signal = (SIGNALS.some((s) => s.id === sig) ? sig : "") as Signal | "";
  const min = Number(sp.get("min") || 0);
  const size = Number(sp.get("size") || 25);
  const requestedPage = Number(sp.get("page") || 1);
  const pageSize = PAGE_SIZES.includes(size) ? size : 25;
  const page = Number.isFinite(requestedPage)
    ? Math.min(Math.floor(10_000 / pageSize) + 1, Math.max(1, Math.floor(requestedPage))) : 1;
  const so = sp.get("sort") || "score";
  const pr = sp.get("price") || "";
  const rv = Number(sp.get("rvol") || 0);
  return {
    // Any sector name the API listed; an unknown one just matches nothing.
    sector: (sp.get("sector") || "").slice(0, 64),
    setup: (NAMED_SETUPS.some(([id]) => id === sp.get("setup")) ? sp.get("setup") : "") as NamedSetupId | "",
    cap: (CAP_SIZES.some(([id]) => id === sp.get("cap")) ? sp.get("cap") : "") as (typeof CAP_SIZES)[number][0] | "",
    /** Only setups up more than SPY over the last 20 sessions. */
    spy: sp.get("spy") === "beat" ? "beat" as const : "" as const,
    price: (PRICE_BANDS.some(([id]) => id === pr) ? pr : "") as (typeof PRICE_BANDS)[number][0],
    rvol: RVOLS.includes(rv) ? rv : 0,
    sort: (SORTS.some((x) => x.id === so) ? so : "score") as Sort,
    signal,
    minScore: MIN_SCORES.includes(min) ? min : 0,
    size: PAGE_SIZES.includes(size) ? size : 25,
    page,
  };
}

export function ScannerView() {
  const sp = useSearchParams();
  const router = useRouter();
  const path = usePathname();
  const { can } = useSession();
  const preferences = useWorkspace();
  const f = readFilters(new URLSearchParams(sp.toString()));
  const premium = can("can_early_breakout");
  const pro = can("can_earnings");
  const lockedSignal = f.signal === "prebreakout" && !premium;
  const earnings = f.signal === "earnings";
  const ef = readEarningsFilters(new URLSearchParams(sp.toString()));
  const earn = useEarningsScan(ef, earnings && !earningsLocked(ef, pro));
  const watchlist = f.signal === "watchlist";
  const wl = useScannerWatchlists(Number(sp.get("wl") || 0), watchlist);
  // Earnings and Watchlist tabs have their own rows; the market scan behind them stays unfiltered.
  const scanSignal = earnings || watchlist ? "" : f.signal;
  const ownRows = earnings || watchlist;
  const offset = (f.page - 1) * f.size;

  const sort: Sort = f.sort === "prob" && !premium ? "score" : f.sort;
  const band = PRICE_BANDS.find(([id]) => id === f.price)!;
  const [, , minPrice, maxPrice] = band;
  const key = lockedSignal ? null : `scan:${scanSignal}:${f.minScore}:${f.size}:${f.page}:${sort}:${f.price}:${f.rvol}:${f.sector}:${f.cap}:${f.spy}:${f.setup}`;
  const filterQuery = { min_score: f.minScore, ...(scanSignal ? { signal: scanSignal } : {}), ...(sort !== "score" ? { sort } : {}),
    ...(minPrice != null ? { min_price: minPrice } : {}), ...(maxPrice != null ? { max_price: maxPrice } : {}), ...(f.rvol ? { min_rvol: f.rvol } : {}),
    ...(f.sector ? { sector: f.sector } : {}), ...(f.cap ? { cap: f.cap } : {}), ...(f.spy ? { beating_spy: true } : {}),
    ...(f.setup ? { named_setup: f.setup } : {}) };
  const { data, error, loading, refreshing, updatedAt, reload } = useApi(key, (signal) =>
    unwrap(api.GET("/v1/scans/latest", { params: { query: { limit: f.size, offset, ...filterQuery } }, signal })));
  useAutoRefresh(reload, { enabled: key !== null });
  // Live Last / Chg % / Gap % for the rows on screen (market hours only); ranks and scores stay the scan's.
  const live = useLiveQuotes(!ownRows && data ? data.setups.map((r) => r.ticker) : [], key !== null && !ownRows);
  const rows = data ? withLiveQuotes(data.setups, live.quotes) : [];
  const [viewing, setViewing] = useState<(typeof rows)[number] | null>(null);
  // Ranks are compared with the scan before (New / ▲▼) only when there is one.
  const compared = Boolean(data?.previous_scan_at);
  const sectors = data?.sectors ?? [];

  const set = (patch: Record<string, string | number>) => {
    const next = new URLSearchParams(sp.toString());
    for (const [k, v] of Object.entries(patch)) {
      if (v === "" || v === 0 || (k === "page" && v === 1) || (k === "when" && v === "today") || (k === "size" && v === 25) || (k === "sort" && v === "score")) next.delete(k);
      else next.set(k, String(v));
    }
    if (!("page" in patch)) next.delete("page");
    const qs = next.toString();
    router.replace(qs ? `${path}?${qs}` : path, { scroll: false });
  };

  const visibleTotal = data ? Math.min(data.total, data.max_results) : 0;
  const pages = Math.max(1, Math.ceil(visibleTotal / f.size));
  const leader = f.page === 1 && sort === "score" ? data?.setups[0] : undefined;
  const plural = (n: number) => `${n} setup${n === 1 ? "" : "s"}`;
  // total counts what the filters left; the headline counts the whole scan and names the filter's share.
  const scanTotal = data ? (data.scan_total ?? data.total) : 0;
  const narrowing = Boolean(f.minScore || f.price || f.rvol || f.sector || f.cap || f.spy || f.setup);
  const filterName = f.signal ? SIGNALS.find((s) => s.id === f.signal)?.label : narrowing ? "match your filters" : "";
  const filtered = Boolean(data && filterName && scanTotal !== data.total);
  const earnWindow = ef.when === "week" ? "in the next 7 days" : EARNINGS_WHEN.find((w) => w.id === ef.when)!.label.toLowerCase();
  const countText = !data ? "" : earnings
    ? `${plural(scanTotal)} ranked${earn.data ? ` · ${earn.data.total} report ${earnWindow}` : ""}`
    : `${plural(scanTotal)} ranked${filtered ? ` · ${data.total} ${filterName}` : ""}`;
  const resetAll = { signal: "", min: 0, sort: "score", size: 25, page: 1, when: "", etime: "", all: 0, eview: "", price: "", rvol: 0, wl: "", sector: "", cap: "", spy: "", setup: "" };


  return (
    <div className="stack scanner-page">
      <section className="page-head">
        <div>
          <h1 className="h1">Scanner</h1>
          <p className="cap">
            {data ? countText : "Latest full-market scan"}
          </p>
        </div>
        <div className="row-actions scanner-actions">
          <button type="button" className="btn" onClick={() => { reload(); if (earnings) earn.reload(); }} disabled={lockedSignal || loading || refreshing}>Refresh<span className="hide-narrow">&nbsp;results</span></button>
          <Link href="/scanner/history" className="btn">Scan history</Link>
          <Link href="/scanner/custom" className="btn btn-primary">Custom scan</Link>
        </div>
      </section>
      {data && !lockedSignal && <ScannerDataStatus info={data.freshness} scanAt={data.scan_at} stale={data.stale}
        checkedAt={updatedAt} refreshing={refreshing} error={error} reload={reload} liveAt={ownRows ? null : live.updatedAt} />}
      {!lockedSignal && <MarketConditionBadge />}

      {leader && !ownRows && <p className="scanner-leader cap"><Link href={`/stocks/${encodeURIComponent(leader.ticker)}`}>Review {leader.ticker}</Link> · HSF {leader.score} · leads the current ranked view</p>}

      <div className="chips scanner-chips" role="group" aria-label="Setup type">
        {SIGNALS.map((s) => {
          const locked = "feature" in s && !can(s.feature);
          return (
            <button key={s.id || "all"} type="button" className="chip" aria-pressed={f.signal === s.id}
              onClick={() => set({ signal: s.id, ...(s.id === "watchlist" ? {} : { wl: "" }) })}>
              {s.label}{locked && <span className="chip-lock"> · Premium</span>}
            </button>
          );
        })}
      </div>

      {watchlist && wl.chosen && <WatchlistControls all={wl.all} chosenId={wl.chosen?.id ?? null} sort={sort}
        sorts={SORTS.filter((x) => !("feature" in x) || can(x.feature))} onPick={(id) => set({ wl: id })} onSort={(next) => set({ sort: next })} />}
      {!ownRows && <section aria-label="Filters" className="filters scanner-filters">
        <label className="inline-field">Setup rules
          <select value={f.setup} onChange={(e) => set({ setup: e.target.value })}>
            <option value="">Any</option>
            {NAMED_SETUPS.map(([id, label]) => {
              const n = data?.named_setup_counts?.find((x) => x.id === id)?.count;
              return <option key={id} value={id}>{label}{n != null ? ` (${n})` : ""}</option>;
            })}
          </select>
        </label>
        <label className="inline-field">Min HSF Score
          <select value={f.minScore} onChange={(e) => set({ min: Number(e.target.value) })}>
            {MIN_SCORES.map((m) => <option key={m} value={m}>{m === 0 ? "Any" : `${m}+`}</option>)}
          </select>
        </label>
        <label className="inline-field">Price
          <select value={f.price} onChange={(e) => set({ price: e.target.value })}>
            {PRICE_BANDS.map(([id, label]) => <option key={id || "any"} value={id}>{label}</option>)}
          </select>
        </label>
        <label className="inline-field">Rel. volume
          <select value={f.rvol} onChange={(e) => set({ rvol: Number(e.target.value) })}>
            {RVOLS.map((m) => <option key={m} value={m}>{m === 0 ? "Any" : `${m}x+`}</option>)}
          </select>
        </label>
        {data && (sectors.length > 0 || f.sector) && <label className="inline-field">Sector
          <select value={f.sector} onChange={(e) => set({ sector: e.target.value })}>
            <option value="">Any</option>
            {f.sector && !sectors.some((x) => x.sector === f.sector) && <option value={f.sector}>{f.sector}</option>}
            {sectors.map((x) => <option key={x.sector} value={x.sector}>{x.sector} ({x.count})</option>)}
          </select>
        </label>}
        {data && (f.cap || data.setups.some((r) => r.market_cap != null)) && <label className="inline-field">Size
          <select value={f.cap} onChange={(e) => set({ cap: e.target.value })}>
            <option value="">Any</option>
            {CAP_SIZES.map(([id, label]) => <option key={id} value={id}>{label}</option>)}
          </select>
        </label>}
        <label className="inline-field">vs SPY
          <select value={f.spy} onChange={(e) => set({ spy: e.target.value })}>
            <option value="">Any</option>
            <option value="beat">Beating SPY (20 sessions)</option>
          </select>
        </label>
        <label className="inline-field">Sort by
          <select value={sort} onChange={(e) => set({ sort: e.target.value })}>
            {SORTS.filter((x) => !("feature" in x) || can(x.feature)).map((x) => <option key={x.id} value={x.id}>{x.label}</option>)}
          </select>
        </label>
        <label className="inline-field">Rows
          <select value={f.size} onChange={(e) => set({ size: Number(e.target.value) })}>
            {PAGE_SIZES.map((m) => <option key={m} value={m}>{m}</option>)}
          </select>
        </label>
        {(f.signal || narrowing || f.sort !== "score" || f.size !== 25) && <button type="button" className="btn btn-sm" onClick={() => set(resetAll)}>Reset view</button>}
      </section>}
      {earnings && <EarningsControls f={ef} pro={pro} set={set} />}
      {f.signal === "prebreakout" && premium && <p className="cap">The PreBreakout model&apos;s 10 strongest names in this scan, in HSF order. Sort by PreBreakout to put the highest % first.</p>}

      {!(earnings && ef.calendar) && <div className="scanner-toolbar" role="group" aria-label="Scanner tools">
      {!watchlist && <SavedResearchViews kind="scanner_views" current={{ name: "", signal: f.signal === "watchlist" ? "" : f.signal, when: ef.when, min: f.minScore as 0 | 40 | 60 | 75, sort: f.sort, size: f.size as 25 | 50 | 100,
          price: f.price, rvol: f.rvol as 0 | 1.5 | 2 | 3 }}
        onApply={(v) => { if ("signal" in v) set({ ...resetAll, signal: v.signal ?? "", when: v.signal === "earnings" ? (v.when ?? "") : "", min: v.min ?? 0, sort: v.sort ?? "score", size: v.size ?? 25,
          price: v.price ?? "", rvol: v.rvol ?? 0 }); }} />}
      {!watchlist && <ScanAlertButton setup={scanSignal} minScore={f.minScore} earnings={earnings && !ef.calendar && !earningsLocked(ef, pro) ? ef.when : undefined}
        setupLabel={SIGNALS.find((s) => s.id === f.signal)?.label}
        initial={{ min_price: minPrice, max_price: maxPrice, min_rvol: f.rvol || undefined }} />}
      {data && data.setups.length > 0 && !ownRows && !lockedSignal && can("can_export_csv") && (
        <ScannerCsvButton query={filterQuery} total={visibleTotal} scanAt={data.scan_at} premium={premium} />
      )}
      {preferences.data && <TablePreferences key={JSON.stringify(preferences.data.table)} initial={preferences.data.table ?? { columns: [...DEFAULT_COLUMNS], compact: false }} premium={premium} />}
      </div>}

      {watchlist ? (
        <WatchlistResults state={wl} premium={premium} autoScore={can("can_watchlist_autoscore")} prefs={preferences} sort={sort} onSort={(next) => set({ sort: next })}
          onCreated={(id) => set({ wl: id })} />
      ) : earnings ? (
        <EarningsResults f={ef} pro={pro} autoScore={can("can_earnings_autoscore")} res={earn} onClear={() => set({ all: 1 })} />
      ) : lockedSignal ? (
        <Card><Locked title="PreBreakout is part of Premium" plan="premium">The PreBreakout model ranks names before they break out, with its probability.</Locked></Card>
      ) : error && !data ? (
        <ErrorState error={error} onRetry={reload} what="the Scanner" />
      ) : loading && !data ? (
        <Skeleton rows={10} label="Loading scan results" />
      ) : data && !data.scan_at ? (
        <Card><Empty title="No market scan yet.">Results appear after the first scheduled scan.</Empty></Card>
      ) : data && f.page > pages ? (
        <Card><Empty title="This page is no longer available.">The latest results have fewer pages.
          <button type="button" className="btn" onClick={() => set({ page: 1 })}>Back to first page</button>
        </Empty></Card>
      ) : data && data.setups.length === 0 ? (
        <Card><Empty title={f.signal || narrowing ? "No setups match these filters." : "The latest scan has no ranked setups."}>
          {(f.signal || narrowing) ? <button type="button" className="btn" onClick={() => set({ signal: "", min: 0, price: "", rvol: 0, sector: "", cap: "", spy: "", setup: "" })}>Clear filters</button> : null}
        </Empty></Card>
      ) : data ? (
        <section className={`card flush${loading || refreshing ? " dim" : ""}`} aria-busy={loading || refreshing}>
          <SetupTable rows={rows} offset={offset} premium={premium} numbered={sort === "score"} sparks displayControls={false} prefs={preferences}
            sort={sort} onSort={(next) => set({ sort: next })} compared={compared} onView={setViewing} />
          {compared && <p className="cap table-note">New and ▲▼ compare each rank with the {etTime(data.previous_scan_at)} scan.</p>}
        </section>
      ) : null}

      {!ownRows && <>
      {data && sort !== "score" && <p className="cap">Sorted by {sort === "rs_20d" ? "vs SPY (20 sessions)" : SORTS.find((x) => x.id === sort)!.label.toLowerCase()} within your plan&apos;s top {Math.min(data.total, data.max_results)} HSF-ranked setups{live.updatedAt && sort !== "rvol" && sort !== "prob" ? ", as of the scan" : ""}.</p>}
      {data && data.limited && (
        <div className="cap-note" role="note">
          <p>Your plan shows the top <b>{data.max_results}</b> of <b>{data.total}</b> setups in this scan.</p>
          <UpgradeButton plan={data.max_results < 100 ? "pro" : "premium"} />
        </div>
      )}

      {data && pages > 1 && (
        <nav className="pager" aria-label="Pages">
          <button type="button" className="btn" disabled={f.page <= 1} onClick={() => set({ page: f.page - 1 })}>Previous</button>
          <span className="cap">Page {f.page} of {pages}</span>
          <button type="button" className="btn" disabled={f.page >= pages} onClick={() => set({ page: f.page + 1 })}>Next</button>
        </nav>
      )}
      {data && data.setups.length > 0 && <AIScanPanel />}
      <QuickView row={viewing} onClose={() => setViewing(null)} pro={pro} compared={compared} />
      </>}
    </div>
  );
}
