"use client";

import Link from "@/components/Link";
import { ResearchGlossary } from "@/components/ResearchGlossary";
import { createContext, useContext, useState } from "react";
import type { ReactNode } from "react";
import { columnOrderingFeature, columnVisibilityFeature, createColumnHelper, rowSortingFeature, tableFeatures, useTable } from "@tanstack/react-table";
import type { SortingState } from "@tanstack/react-table";
import { useWorkspace } from "@/hooks/useWorkspace";
import { DEFAULT_COLUMNS, TablePreferences, columnOrder, shownColumns } from "./TablePreferences";

import type { Schemas } from "@/api/client";
import { Hint } from "@/components/Hint";
import { Pill, ScoreBadge, ScoreBar, TickerLink } from "@/components/ui";
import { num, pct, price, setupLabel } from "@/lib/format";

import { PickedCell } from "./Pickup";
import { SaveToWatchlistButton } from "./SaveToWatchlist";
import { OpenInWebull } from "./OpenInWebull";
import { DailySpark, PreBreakoutMeter, RvolMeter, useDailySparks, useNewsFlags } from "./Sparks";
import { SetupChips, useSetupRecord } from "./NamedSetups";
import type { SetupRecord } from "./NamedSetups";

/** `scan_last`: the scan's price when Last comes from a live trade (withLiveQuotes). */
type Row = Schemas["ScanSetup"] & { scan_last?: number | null };
/** Server sort ids (GET /v1/scans/latest `sort`). Every server sort is high-to-low. */
export type ServerSort = "score" | "chg_pct" | "gap_pct" | "rvol" | "prob" | "rs_20d";
/** Column id → the server sort it maps to. Other columns cannot be sorted. */
const SERVER_SORT: Partial<Record<string, ServerSort>> = { score: "score", change: "chg_pct", gap: "gap_pct", rvol: "rvol", vs_spy: "rs_20d", prob: "prob" };

// Headless table (TanStack Table): column visibility and order come from the saved
// Table display settings; sorting is manual because the API ranks and pages the rows.
const features = tableFeatures({ columnVisibilityFeature, columnOrderingFeature, rowSortingFeature });
const col = createColumnHelper<typeof features, Row>();
const upDown = (v: number | null | undefined) => (v ?? 0) > 0 ? "up" : (v ?? 0) < 0 ? "down" : "";

const HINTS: Record<string, [string, ReactNode]> = {
  setup: ["Setup", "Named setups are short lists of plain rules, such as \"at the 20-day high on 1.5x volume\". Tap one to see each rule checked and how that setup has done so far. Rows that match none show the scan's signal instead."],
  score: ["HSF Score", "An opportunity ranking from 0 to 100 that blends trend, momentum, volume and setup quality. It is not a probability of profit."],
  rvol: ["Relative volume", "Today's volume compared with the stock's recent average. 2.0 means twice as much trading as usual; the bar turns amber from 1.5."],
  vs_spy: ["vs SPY", "Relative strength: the stock's move over the last 20 sessions minus SPY's over the same days. +8% means it beat the market by 8 points. RS high means the stock-vs-SPY line is at its best level in 50 sessions, often a sign big buyers are in before the price breaks out."],
  picked: ["Picked up", "When HSF picked the stock up: the first scan of its current run in HSF's scans, with the price then and the move since. Exact to that scan (about hourly in market hours)."],
  prob: ["PreBreakout", "The model's calibrated chance of a breakout soon. The bar shows where the model ranks the name in this scan (full bar = top); names in the top 10% are labelled."],
};

/** What the cells need from the table's props. Cells read it from context so the column
 * definitions stay module constants: FlexRender renders cell functions as components, and a
 * new function each render would remount every cell (losing an open Save dialog, for one). */
type NewsFlag = Schemas["NewsFlag"];
/** `ranks`: each ticker's rank in the whole latest scan (null = not ranked), for rows that
 * aren't a slice of the ranked list (the Scanner's Watchlist tab). */
type Ranks = Record<string, number | null>;
type Ctx = { scanId?: string; numbered: boolean; offset: number; sparks: boolean; series: Record<string, number[]>; news: Record<string, NewsFlag>; choose: (ticker: string) => ReactNode; ranks?: Ranks; auto?: Set<string>;
  compared?: boolean; onView?: (row: Row) => void; record?: SetupRecord | null };
const TableCtx = createContext<Ctx>({ numbered: true, offset: 0, sparks: false, series: {}, news: {}, choose: () => null });
const NOT_RANKED = "Not ranked in the latest scan";
/** Unranked and not auto-scored: no score to show. */
const isUnranked = (ranks: Ranks | undefined, ticker: string, auto?: Set<string>) => Boolean(ranks && ranks[ticker] == null && !auto?.has(ticker));

/** Marks a score from the scheduled auto-score pass (Premium), not the market scan's ranking. */
export function AutoTag() {
  return <span className="pill earn-yours" title="Not ranked in the latest scan; scored automatically after the scan (Premium)">Auto</span>;
}

/** "News" marker: the ticker had a story in the last 24 hours. Links to the stock page's News card. */
function NewsMark({ ticker, flag }: { ticker: string; flag: NewsFlag | undefined }) {
  if (!flag) return null;
  return <Link href={`/stocks/${encodeURIComponent(ticker)}#news`} className="pill news-flag" title={flag.headline}
    aria-label={`${ticker} news: ${flag.count} ${flag.count === 1 ? "story" : "stories"} in 24 hours. Latest: ${flag.headline}`}>News</Link>;
}
const useCtx = () => useContext(TableCtx);

/** Rank moves smaller than this aren't marked, so the table doesn't flicker with ±1s. */
export const RANK_MOVE_MIN = 3;
/** Up at least this much (%) since the scan flagged it: marked "Ran". */
export const RAN_PCT = 4;

/** "New" when the name wasn't ranked in the previous scan; ▲/▼ places when its rank moved.
 * Nothing when there is no previous scan to compare (`compared` false). */
export function RankMove({ row, compared }: { row: Pick<Row, "rank" | "previous_rank">; compared?: boolean }) {
  if (!compared || row.rank == null) return null;
  if (row.previous_rank == null) return <span className="pill pill-up rank-move" title="Not ranked in the previous scan">New</span>;
  const d = row.previous_rank - row.rank;
  if (Math.abs(d) < RANK_MOVE_MIN) return null;
  const words = `${d > 0 ? "Up" : "Down"} ${Math.abs(d)} places since the previous scan (was #${row.previous_rank})`;
  return <span className={`rank-move ${d > 0 ? "up" : "down"}`} title={words} aria-label={words}>{d > 0 ? "▲" : "▼"}{Math.abs(d)}</span>;
}

/** Live price vs the scan's price, in %. Null without a live trade. */
export function sinceScan(row: Pick<Row, "last" | "scan_last">): number | null {
  if (row.scan_last == null || row.last == null || !(row.scan_last > 0)) return null;
  return (row.last / row.scan_last - 1) * 100;
}

function SinceScan({ row }: { row: Row }) {
  const move = sinceScan(row);
  if (move == null || Math.abs(move) < 0.05) return null;
  return <span className="since-scan">
    <span className={`cap mono ${upDown(move)}`} title={`Live price vs ${price(row.scan_last)} at the scan`}>{pct(move, 1)} since scan</span>
    {move >= RAN_PCT && <span className="pill pill-warn" title={`Up ${move.toFixed(1)}% since the scan flagged it. Much of the move may already be done.`}>Ran</span>}
  </span>;
}
function LastCell({ row }: { row: { original: Row } }) {
  return <span className="last-cell">{price(row.original.last)}<SinceScan row={row.original} /></span>;
}
function SectorCell({ row }: { row: { original: Row } }) { return row.original.sector ? <span className="cap">{row.original.sector}</span> : <span className="cap">—</span>; }
function ActionsCell({ row }: { row: { original: Row } }) {
  const c = useCtx(); const t = row.original.ticker;
  return <span className="row-tools">
    {c.onView && <button type="button" className="btn btn-sm quick-view-btn" aria-label={`Quick view ${t}`} onClick={() => c.onView?.(row.original)}>View</button>}
    <SaveToWatchlistButton ticker={t} compact />
    <OpenInWebull ticker={t} compact />
  </span>;
}

/** Phone cards: a labelled Compare toggle instead of a bare checkbox (iPhone Safari draws an unticked box as a black square). */
function CompareChip({ ticker, on, full, onToggle }: { ticker: string; on: boolean; full: boolean; onToggle: (ticker: string) => void }) {
  return <button type="button" className={on ? "pill compare-chip on" : "pill compare-chip"} aria-pressed={on} aria-label={`Compare ${ticker}`}
    disabled={full && !on} title={full && !on ? "Up to 4 stocks" : undefined} onClick={() => onToggle(ticker)}>{on ? "✓ Compare" : "Compare"}</button>;
}

function RankHead() { const c = useCtx(); return c.ranks ? <span title="Rank in the latest scan">Rank</span> : c.numbered ? "#" : <span className="sr-only">Row</span>; }
function RankCell({ row }: { row: { index: number; original: Row } }) {
  const c = useCtx();
  if (c.ranks) { const r = c.ranks[row.original.ticker]; return r == null ? "—" : `#${r}`; }
  return c.numbered ? c.offset + row.index + 1 : "";
}
/** Named rules-based setups when the row matches any (tap for the rules), else the scan's signal label. */
function SetupLabel({ r, record }: { r: Row; record?: SetupRecord | null }) {
  return r.named_setups?.length ? <SetupChips setups={r.named_setups} ticker={r.ticker} record={record} /> : <Pill>{setupLabel(r.primary_setup)}</Pill>;
}
function SetupCell({ row }: { row: { original: Row } }) {
  const c = useCtx();
  return isUnranked(c.ranks, row.original.ticker, c.auto) ? <span className="cap">—</span> : <SetupLabel r={row.original} record={c.record} />;
}
function ScoreCell({ row }: { row: { original: Row } }) {
  const c = useCtx(); const t = row.original.ticker;
  if (isUnranked(c.ranks, t, c.auto)) return <span className="cap" title={NOT_RANKED}>Not ranked</span>;
  return c.auto?.has(t) ? <span className="score-auto"><ScoreBar score={row.original.score} /> <AutoTag /></span> : <ScoreBar score={row.original.score} />;
}
function TickerCell({ row }: { row: { original: Row } }) {
  const c = useCtx(); const r = row.original;
  return <>{c.sparks && c.choose(r.ticker)} <TickerLink ticker={r.ticker} named scanId={c.scanId} />{!c.ranks && <RankMove row={r} compared={c.compared} />}{r.fading && <> <Pill tone="warn">Fading</Pill></>}<NewsMark ticker={r.ticker} flag={c.news[r.ticker]} /></>;
}
/** Relative strength vs SPY (20 sessions) and the RS-line high badge. */
export function VsSpy({ rs, high }: { rs?: number | null; high?: boolean | null }) {
  if (rs == null) return <span className="cap" title="Not in the latest scan, or too little history">—</span>;
  return <span className="vs-spy"><span className={`mono ${upDown(rs)}`}>{pct(rs)}</span>{high && <> <span title="Stock-vs-SPY line at a 50-session high"><Pill tone="up">RS high</Pill></span></>}</span>;
}
function SparkCell({ row }: { row: { original: Row } }) { const c = useCtx(); return <DailySpark points={c.series[row.original.ticker]} ticker={row.original.ticker} />; }

const COLUMNS = col.columns([
  col.display({ id: "rank", header: RankHead, cell: RankCell }),
  col.display({ id: "ticker", header: "Ticker", cell: TickerCell }),
  col.display({ id: "setup", header: "Setup", cell: SetupCell }),
  col.display({ id: "sector", header: "Sector", cell: SectorCell }),
  col.display({ id: "score", header: "HSF Score", cell: ScoreCell }),
  col.display({ id: "spark", header: "20 sessions", cell: SparkCell }),
  col.display({ id: "last", header: "Last", cell: LastCell }),
  col.display({ id: "picked", header: "Picked up", cell: (c) => <PickedCell pickup={c.row.original.pickup} last={c.row.original.last} /> }),
  col.display({ id: "change", header: "Chg %", cell: (c) => pct(c.row.original.chg_pct) }),
  col.display({ id: "gap", header: "Gap %", cell: (c) => pct(c.row.original.gap_pct) }),
  col.display({ id: "rsi", header: "RSI (14)", cell: (c) => num(c.row.original.rsi_14) }),
  col.display({ id: "rvol", header: "RVOL", cell: (c) => <RvolMeter rvol={c.row.original.rvol} /> }),
  col.display({ id: "vs_spy", header: "vs SPY", cell: (c) => <VsSpy rs={c.row.original.rs_20d} high={c.row.original.rs_line_high} /> }),
  col.display({ id: "prob", header: "PreBreakout", cell: (c) => <PreBreakoutMeter prob={c.row.original.prob} rank={c.row.original.prob_rank} /> }),
  col.display({ id: "save", header: () => <span className="sr-only">Actions</span>, cell: ActionsCell }),
]);
const TH_CLASS: Record<string, string> = { score: "w-score", last: "num", change: "num", gap: "num", vs_spy: "num" };

/** Ranked rows, as a table on wide screens and as cards on phones. Rows come ranked from the API. */
/** `numbered` = rows are in HSF rank order, so the position is the rank; off for other sort orders. */
/** The PreBreakout column shows only on Premium; other plans get one note under the rows instead of "Premium" per row. */
/** `sparks` adds each ticker's 20-session sparkline: for current scans only, not saved history. */
/** `sort` + `onSort` make the sortable headers buttons that ask the server for a new order. */
export function SetupTable({ rows, offset = 0, premium, numbered = true, sparks = false, displayControls = true, showRsi = false, scanId, sort, onSort, prefs: given, ranks, auto, compared, onView }: {
  scanId?: string;
  rows: Row[]; offset?: number; premium: boolean; numbered?: boolean; sparks?: boolean; displayControls?: boolean; showRsi?: boolean;
  /** Show each row's rank in the whole scan instead of its position; null marks a row that isn't ranked. */
  ranks?: Ranks;
  /** Tickers whose row comes from the Premium auto-score pass (shown with an Auto tag). */
  auto?: Set<string>;
  /** There is a previous scan to compare ranks with: rows show New / ▲▼ moves. */
  compared?: boolean;
  /** Opens the quick view for a row (a View button per row). */
  onView?: (row: Row) => void;
  sort?: ServerSort; onSort?: (sort: ServerSort) => void;
  /** The page's own research preferences, so the table doesn't ask for them again once results arrive. */
  prefs?: ReturnType<typeof useWorkspace>;
}) {
  const own = useWorkspace(!given);
  const prefs = given ?? own;
  const [selected, setSelected] = useState<string[]>([]);
  const table = prefs.data?.table;
  const shown = sparks ? shownColumns(table) : [...DEFAULT_COLUMNS];
  const visible = (c: string) => shown.some((x) => x === c);
  const toggle = (ticker: string) => setSelected((prev) => prev.includes(ticker) ? prev.filter((t) => t !== ticker) : prev.length < 4 ? [...prev, ticker] : prev);
  const choose = (ticker: string) => <input type="checkbox" aria-label={`Compare ${ticker}`} checked={selected.includes(ticker)}
    disabled={selected.length >= 4 && !selected.includes(ticker)} onChange={() => toggle(ticker)} />;
  const series = useDailySparks(sparks && visible("spark") ? rows.map((r) => r.ticker) : []);
  const news = useNewsFlags(sparks ? rows.map((r) => r.ticker) : []);

  // The setups' record for the chips' popovers, only when some row has a named setup.
  const record = useSetupRecord(rows.some((r) => r.named_setups?.length)).data;
  const ctx = { scanId, numbered, offset, sparks, series, news, choose, ranks, auto, compared, onView, record };
  // The Sector column shows once the rows carry sectors (current scans only).
  const showSector = sparks && !ranks && rows.some((r) => r.sector);
  // Picked up shows on the latest market scan's rows (they carry a pickup), not saved runs or watchlists.
  const showPicked = sparks && !ranks && rows.some((r) => r.pickup);
  const columnVisibility = { ...Object.fromEntries(DEFAULT_COLUMNS.map((c) => [c, visible(c) && (c !== "spark" || sparks) && (c !== "prob" || premium) && (c !== "sector" || showSector) && (c !== "picked" || showPicked)])), rsi: showRsi };
  const sorting: SortingState = sort ? [{ id: Object.keys(SERVER_SORT).find((k) => SERVER_SORT[k] === sort) ?? "score", desc: true }] : [];
  const t = useTable({
    features, columns: COLUMNS, data: rows,
    state: { columnVisibility, columnOrder: ["rank", "ticker", "setup", "score", ...columnOrder(shown), "rsi", "save"], sorting },
    manualSorting: true, enableSortingRemoval: false, enableMultiSort: false, sortDescFirst: true,
    enableSorting: Boolean(onSort),
    onSortingChange: (next) => {
      const resolved = typeof next === "function" ? next(sorting) : next;
      const id = resolved[0]?.id;
      if (onSort) onSort(id && SERVER_SORT[id] ? SERVER_SORT[id] : "score");
    },
  });

  const cellClass = (id: string, r: Row) => id === "rank" ? "mono cap"
    : id === "last" || id === "gap" ? "num mono" : id === "vs_spy" ? "num" : id === "change" ? `num mono ${upDown(r.chg_pct)}` : id === "save" ? "num" : undefined;

  return (
    <div className={sparks && table?.compact ? "scanner-results is-compact" : "scanner-results"}>
      {sparks && displayControls && prefs.data && <TablePreferences key={JSON.stringify(table)} initial={table ?? { columns: [...DEFAULT_COLUMNS], compact: false }} premium={premium} />}
      {sparks && selected.length > 0 && <div className="row-actions compare-actions">
        <span className="cap">Select 2–4 stocks to compare · {selected.length} selected</span>
        {selected.length >= 2 && <Link className="btn btn-sm" href={`/stocks/compare?symbols=${encodeURIComponent(selected.join(","))}`}>Compare selected</Link>}
        {selected.length > 0 && <button type="button" className="btn btn-sm" onClick={() => setSelected([])}>Clear selection</button>}
      </div>}
      <p className="table-scroll-hint cap">Scroll the table for more columns · tick boxes or Compare select 2–4 stocks to compare.</p>
      <TableCtx.Provider value={ctx}>
      <div className="table-wrap only-wide" tabIndex={0} role="region" aria-label="Ranked setups table; scroll for more columns">
        <table className="table">
          <thead>
            {t.getHeaderGroups().map((g) => (
              <tr key={g.id}>
                {g.headers.map((h) => {
                  const id = h.column.id;
                  const canSort = Boolean(onSort && SERVER_SORT[id]) && (id !== "prob" || premium);
                  const on = h.column.getIsSorted();
                  const hint = HINTS[id];
                  return (
                    <th key={h.id} scope="col" className={TH_CLASS[id]} aria-sort={canSort ? (on ? "descending" : "none") : undefined}>
                      {canSort
                        ? <button type="button" className="th-sort" onClick={() => h.column.toggleSorting(true)}>
                            <t.FlexRender header={h} />{on && <span aria-hidden="true"> ↓</span>}
                          </button>
                        : <t.FlexRender header={h} />}
                      {hint && <Hint label={hint[0]}>{hint[1]}</Hint>}
                    </th>
                  );
                })}
              </tr>
            ))}
          </thead>
          <tbody>
            {t.getRowModel().rows.map((row) => (
              <tr key={`${row.original.ticker}-${row.index}`}>
                {row.getVisibleCells().map((cell) => (
                  <td key={cell.id} className={cellClass(cell.column.id, row.original)}><t.FlexRender cell={cell} /></td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      </TableCtx.Provider>
      <ol className="cards only-narrow" start={offset + 1}>
        {rows.map((r, i) => (
          <li key={`${r.ticker}-${i}`} className="result-card setup-card scan-card">
            {/* Row 1: rank, ticker + name (gets the room), actions. Badges get their own row so they never crowd the ticker. */}
            <div className="sc-top">
              {ranks ? ranks[r.ticker] != null && <span className="mono cap sc-rank" title="Rank in the latest scan">#{ranks[r.ticker]}</span>
                : numbered && <span className="mono cap sc-rank">#{offset + i + 1}</span>}
              <TickerLink ticker={r.ticker} named scanId={scanId} />
              {onView && <button type="button" className="btn btn-sm quick-view-btn" aria-label={`Quick view ${r.ticker}`} onClick={() => onView(r)}>View</button>}
              <SaveToWatchlistButton ticker={r.ticker} compact />
              <OpenInWebull ticker={r.ticker} compact />
            </div>
            <div className="sc-tags">
              {visible("setup") && !isUnranked(ranks, r.ticker, auto) && <SetupLabel r={r} record={record} />}
              {!ranks && <RankMove row={r} compared={compared} />}
              {r.fading && <Pill tone="warn">Fading</Pill>}
              <NewsMark ticker={r.ticker} flag={news[r.ticker]} />
              {sparks && <CompareChip ticker={r.ticker} on={selected.includes(r.ticker)} full={selected.length >= 4} onToggle={toggle} />}
            </div>
            {/* Fixed grid: every card puts each fact in the same place. */}
            <dl className="sc-grid">
              <div><dt>HSF</dt><dd>{isUnranked(ranks, r.ticker, auto) ? <span className="cap" title={NOT_RANKED}>Not ranked</span> : <>{<ScoreBadge score={r.score} />}{auto?.has(r.ticker) && <> <AutoTag /></>}</>}</dd></div>
              <div hidden={!visible("last")}><dt>Last</dt><dd className="mono">{price(r.last)}<SinceScan row={r} /></dd></div>
              <div hidden={!visible("change")}><dt>Chg</dt><dd className={`mono ${upDown(r.chg_pct)}`}>{pct(r.chg_pct)}</dd></div>
              <div hidden={!visible("gap")}><dt>Gap</dt><dd className="mono">{pct(r.gap_pct)}</dd></div>
              <div hidden={!visible("rvol")}><dt>RVOL</dt><dd className="mono">{num(r.rvol)}</dd></div>
              <div hidden={!visible("vs_spy")}><dt>vs SPY</dt><dd><VsSpy rs={r.rs_20d} high={r.rs_line_high} /></dd></div>
              {showRsi && <div><dt>RSI (14)</dt><dd className="mono">{num(r.rsi_14)}</dd></div>}
              {showPicked && visible("picked") && <div className="sc-picked"><dt>Picked up</dt><dd><PickedCell pickup={r.pickup} last={r.last} /></dd></div>}
              {showSector && visible("sector") && <div className="sc-sector"><dt>Sector</dt><dd>{r.sector ?? "—"}</dd></div>}
            </dl>
            {((premium && visible("prob")) || (sparks && visible("spark"))) && <div className="sc-bottom">
              {premium && visible("prob") && <div className="sc-prob"><span className="sc-label">PreBreakout</span><PreBreakoutMeter prob={r.prob} rank={r.prob_rank} /></div>}
              {sparks && visible("spark") && <div className="sc-spark"><span className="sr-only">20 sessions</span><DailySpark points={series[r.ticker]} ticker={r.ticker} width={72} height={22} /></div>}
            </div>}
          </li>
        ))}
      </ol>
      <ResearchGlossary />
      {!premium && <p className="cap table-note">PreBreakout probability is part of <Link href="/pricing">Premium</Link>.</p>}
    </div>
  );
}

