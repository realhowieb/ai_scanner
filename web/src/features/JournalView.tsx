"use client";

// Trade journal: trades you log yourself (open ones marked to live quotes by the API),
// with closed-trade stats. Logging, closing and deleting are Pro, as in the classic app.
import { useState } from "react";
import type { FormEvent } from "react";

import { api, unwrap } from "@/api/client";
import type { Schemas } from "@/api/client";
import { TICKER_RE } from "@/components/AppShell";
import { ConfirmDialog, Dialog } from "@/components/Dialog";
import { Card, Empty, ErrorLine, ErrorState, Locked, Pill, RefreshStatus, Skeleton, TickerLink } from "@/components/ui";
import { useAction } from "@/hooks/useAction";
import { useApi } from "@/hooks/useApi";
import { etTime, pct, price } from "@/lib/format";
import { DEFAULT_PLAN_PREFS, loadPlanPrefs } from "@/lib/planPrefs";
import { captureUsage } from "@/lib/usageAnalytics";
import { useSession } from "@/session/SessionProvider";

import { JournalCoach } from "./JournalCoach";
import { JournalInsightsCard } from "./JournalInsights";
import { csvFile, ResearchCsvButton, round } from "./ResearchCsv";
import type { CsvTable } from "./ResearchCsv";

type Trade = Schemas["JournalTrade"];
const metric = (v: unknown, fallback = 0) => (typeof v === "number" ? v : fallback);
const tid = (id: number) => ({ params: { path: { trade_id: id } } });
const tone = (v: number | null | undefined) => (v == null ? "" : v > 0 ? "up" : v < 0 ? "down" : "");

/** Premium CSV of the whole journal (every page), oldest page last as the API returns it. */
export function journalCsv(trades: Trade[]): CsvTable {
  return {
    header: ["Ticker", "Status", "Source", "Shares", "Entry price", "Entered (UTC)", "Exit price", "Closed (UTC)", "Mark or exit", "Stop", "At risk $", "P&L $", "P&L %"],
    rows: trades.map((t) => [t.ticker, t.open ? "Open" : "Closed", t.source ?? "", t.shares ?? null, round(t.entry_price, 4), t.entered_at ?? "",
      round(t.exit_price, 4), t.closed_at ?? "", round(t.mark, 4), round(t.stop, 4), round(t.at_risk), round(t.pnl), round(t.pnl_pct)]),
  };
}

async function allTrades(): Promise<Trade[]> {
  const out: Trade[] = [];
  for (let offset = 0; offset < 10_000; offset += 200) {
    const page = await unwrap(api.GET("/v1/journal", { params: { query: { limit: 200, offset } } }));
    out.push(...page.trades);
    if (!page.has_more || page.trades.length === 0) break;
  }
  return out;
}

function LogTrade({ onDone }: { onDone: () => void }) {
  const [ticker, setTicker] = useState("");
  const [entry, setEntry] = useState("");
  const [shares, setShares] = useState("");
  const [stop, setStop] = useState("");
  const act = useAction();
  const t = ticker.trim().toUpperCase();
  const e = Number(entry);
  const n = Number(shares);
  const st = stop.trim() ? Number(stop) : null;
  const valid = TICKER_RE.test(t) && e > 0 && Number.isInteger(n) && n > 0 && (st === null || st > 0);
  const submit = async (ev: FormEvent) => {
    ev.preventDefault();
    if (!valid) return;
    const ok = await act.run(async () => { await unwrap(api.POST("/v1/journal", { body: { ticker: t, entry_price: e, shares: n, ...(st !== null ? { stop_price: st } : {}) } })); return true; });
    if (ok) { captureUsage("journal_trade_logged"); setTicker(""); setEntry(""); setShares(""); setStop(""); onDone(); }
  };
  return (
    <form className="inline-form" onSubmit={submit} aria-label="Log a trade">
      <label className="field"><span>Ticker</span><input value={ticker} maxLength={10} autoComplete="off" onChange={(x) => setTicker(x.target.value)} /></label>
      <label className="field"><span>Entry price ($)</span><input inputMode="decimal" value={entry} onChange={(x) => setEntry(x.target.value)} /></label>
      <label className="field"><span>Shares</span><input inputMode="numeric" value={shares} onChange={(x) => setShares(x.target.value)} /></label>
      <label className="field"><span>Stop ($, optional)</span><input inputMode="decimal" value={stop} onChange={(x) => setStop(x.target.value)} /></label>
      <button type="submit" className="btn btn-primary" disabled={!valid || act.busy}>{act.busy ? "Logging…" : "Log trade"}</button>
      <ErrorLine error={act.error} />
    </form>
  );
}

function Row({ t, pro, onChanged }: { t: Trade; pro: boolean; onChanged: () => void }) {
  const [closing, setClosing] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [exit, setExit] = useState("");
  const [editingStop, setEditingStop] = useState(false);
  const [stopIn, setStopIn] = useState("");
  const close = useAction();
  const del = useAction();
  const saveStop = useAction();
  const stopVal = stopIn.trim() ? Number(stopIn) : null;
  return (
    <tr>
      <td><TickerLink ticker={t.ticker} /> {t.open ? <Pill tone="up">Open</Pill> : <Pill>Closed</Pill>}
        {t.open && t.auto_alerts && <div className="cap" data-testid="trade-auto-alerts"
          title="Price alerts HSF added from the Trade plan. They're removed when the trade closes.">
          🔔 Alerts at {price(t.auto_alerts.stop)} and {price(t.auto_alerts.target)}</div>}</td>
      <td className="num mono">{t.shares ?? "—"}</td>
      <td className="num mono">{price(t.entry_price)}</td>
      <td className="num mono">{t.open ? price(t.mark) : price(t.exit_price)}</td>
      <td className="num mono" data-testid="trade-stop">{!t.open ? "—" : t.stop != null
        ? <>{price(t.stop)}{t.stop_source === "auto" && <span className="cap" title="HSF's auto stop alert (Premium)"> auto</span>}</>
        : <span className="tone-warn">no stop</span>}</td>
      <td className="num mono down">{t.open && t.at_risk != null ? price(t.at_risk) : t.open ? <span className="tone-warn">?</span> : "—"}</td>
      <td className={`num mono ${tone(t.pnl)}`}>{t.pnl != null ? `${t.pnl < 0 ? "-" : ""}${price(Math.abs(t.pnl))}` : "—"} <span className="cap">{pct(t.pnl_pct)}</span></td>
      <td className="cap hide-narrow">{etTime(t.open ? t.entered_at : t.closed_at)}</td>
      <td className="num">
        {pro && (
          <div className="row-actions end">
            {t.open && <button type="button" className="btn btn-sm" onClick={() => { saveStop.clear(); setStopIn(t.stop_price != null ? String(t.stop_price) : t.stop != null ? String(t.stop) : ""); setEditingStop(true); }}>{t.stop_price != null ? "Edit stop" : "Set stop"}</button>}
            {t.open && <button type="button" className="btn btn-sm" onClick={() => { close.clear(); setExit(t.mark ? String(Math.round(t.mark * 100) / 100) : ""); setClosing(true); }}>Close</button>}
            <button type="button" className="btn btn-sm btn-danger-outline" aria-label={`Delete the ${t.ticker} trade`} onClick={() => { del.clear(); setDeleting(true); }}>Delete</button>
          </div>
        )}
        <Dialog open={closing} title={`Close ${t.ticker}`} onClose={() => setClosing(false)}>
          <form className="stack-sm" onSubmit={(e) => { e.preventDefault(); if (Number(exit) > 0) void close.run(async () => { await unwrap(api.POST("/v1/journal/{trade_id}/close", { ...tid(t.id), body: { exit_price: Number(exit) } })); captureUsage("journal_trade_closed"); setClosing(false); onChanged(); return true; }); }}>
            <label className="field"><span>Exit price ($)</span><input inputMode="decimal" value={exit} onChange={(e) => setExit(e.target.value)} data-autofocus /></label>
            <ErrorLine error={close.error} />
            <div className="row-actions end"><button type="button" className="btn" onClick={() => setClosing(false)}>Cancel</button>
              <button type="submit" className="btn btn-primary" disabled={!(Number(exit) > 0) || close.busy}>{close.busy ? "Closing…" : "Close trade"}</button></div>
          </form>
        </Dialog>
        <Dialog open={editingStop} title={`Stop for ${t.ticker}`} onClose={() => setEditingStop(false)}>
          <form className="stack-sm" onSubmit={(e) => { e.preventDefault(); if (stopVal === null || stopVal > 0) void saveStop.run(async () => { await unwrap(api.PUT("/v1/journal/{trade_id}/stop", { ...tid(t.id), body: { stop_price: stopVal } })); setEditingStop(false); onChanged(); return true; }); }}>
            <label className="field"><span>Stop price ($)</span><input inputMode="decimal" value={stopIn} onChange={(e) => setStopIn(e.target.value)} data-autofocus /></label>
            <p className="cap">Used for open risk: what you&apos;d lose from the current price if the stop hits. Leave empty to clear it.</p>
            <ErrorLine error={saveStop.error} />
            <div className="row-actions end"><button type="button" className="btn" onClick={() => setEditingStop(false)}>Cancel</button>
              <button type="submit" className="btn btn-primary" disabled={(stopVal !== null && !(stopVal > 0)) || saveStop.busy}>{saveStop.busy ? "Saving…" : "Save stop"}</button></div>
          </form>
        </Dialog>
        <ConfirmDialog open={deleting} title={`Delete the ${t.ticker} trade?`} confirmLabel="Delete trade" busy={del.busy}
          body={<p>It disappears from your journal and its stats. This can&apos;t be undone.</p>} error={<ErrorLine error={del.error} />}
          onClose={() => setDeleting(false)}
          onConfirm={() => void del.run(async () => { await unwrap(api.DELETE("/v1/journal/{trade_id}", tid(t.id))); setDeleting(false); onChanged(); return true; })} />
      </td>
    </tr>
  );
}

/** Total dollars lost if every open trade's stop hits, as a share of the account size saved in
 * the trade plan settings, and how many open trades have no stop. */
export function OpenRisk({ summary, openCount }: { summary: Record<string, unknown> | undefined; openCount: number }) {
  const [prefs] = useState(() => (typeof window === "undefined" ? DEFAULT_PLAN_PREFS : loadPlanPrefs()));
  if (!openCount) return null;
  const risk = typeof summary?.open_risk === "number" ? summary.open_risk : null;
  const noStop = typeof summary?.open_without_stop === "number" ? summary.open_without_stop : 0;
  return (
    <p className="open-risk" data-testid="journal-open-risk">
      Total at risk {risk != null ? <strong className="down">{price(risk)}</strong> : <strong>—</strong>}
      {risk != null && <span className="cap"> = {(risk / prefs.size * 100).toFixed(1)}% of a {price(prefs.size)} account</span>}
      {noStop > 0 && <span className="tone-warn"> · {noStop} open trade{noStop === 1 ? " has" : "s have"} no stop</span>}
      <span className="cap"> (open trades on this page; account size from your trade plan settings)</span>
    </p>
  );
}

export function JournalView() {
  const { me } = useSession();
  const pro = me?.plan === "pro" || me?.plan === "premium" || me?.plan === "admin";
  const [page, setPage] = useState(0);
  const pageSize = 50;
  const j = useApi(`journal:${page}`, (signal) => unwrap(api.GET("/v1/journal", {
    params: { query: { limit: pageSize, offset: page * pageSize } }, signal,
  })));
  // Insights re-read only after a change or an explicit refresh, not when the journal first loads.
  const [changes, setChanges] = useState(0);
  const refresh = () => { j.reload(); setChanges((c) => c + 1); };
  const logged = () => { setChanges((c) => c + 1); if (page) setPage(0); else j.reload(); };
  const stats = j.data?.stats as { closed?: number; wins?: number; avg_return_pct?: number | null } | null | undefined;
  return (
    <div className="stack">
      <section className="page-head">
        <div>
          <h1 className="h1">Journal</h1>
          <p className="cap">Your logged trades and imported paper fills. Open trades are marked to available quotes. Last checked is the request time; quote times are not supplied by this response.</p>
        </div>
      </section>
      <div className="row-actions">{j.data && <RefreshStatus updatedAt={j.updatedAt} refreshing={j.refreshing} error={j.error} onRetry={refresh} />}<button type="button" className="btn" onClick={refresh} disabled={j.loading || j.refreshing}>Refresh journal</button></div>
      <Card title="Log a trade" id="log">
        {pro ? <LogTrade onDone={logged} /> : <Locked title="Logging trades is part of Pro" plan="pro">Keep a record of your entries and exits with live marks and win rate.</Locked>}
      </Card>
      {j.error && !j.data ? <ErrorState error={j.error} onRetry={j.reload} what="your journal" />
        : !j.data ? <Skeleton rows={5} label="Loading your journal" />
        : j.data.trades.length === 0 ? <Card><Empty title={page ? "No trades on this page." : "No trades logged yet."}>{page ? "Go back to an earlier page to see your trades." : "Log your first trade above, or paper trade from a stock page."}</Empty></Card>
        : (
          <Card title="Trades" id="trades" aside={stats?.closed ? `${stats.closed} closed · ${stats.wins ?? "—"} wins · avg ${pct(stats.avg_return_pct)}` : undefined}>
            <div className="row-actions end"><ResearchCsvButton what="your journal" filename={csvFile("journal")} build={async () => journalCsv(await allTrades())} /></div>
            <div className="metric-strip" aria-label="Journal summary">
              <span><strong>{metric(j.data.summary?.open, j.data.trades.filter((t) => t.open).length)}</strong> open on this page</span>
              <span><strong>{metric(j.data.summary?.closed, j.data.trades.filter((t) => !t.open).length)}</strong> closed on this page</span>
              <span><strong>{pct(stats?.closed ? (typeof j.data.summary?.avg_return_pct === "number" ? j.data.summary.avg_return_pct : stats.avg_return_pct) : null)}</strong> avg return (all closed trades)</span>
              <span><strong>{pct(stats?.closed ? metric(j.data.summary?.win_rate, (stats.wins ?? 0) / stats.closed * 100) : null)}</strong> win rate (all closed trades)</span>
            </div>
            <OpenRisk summary={j.data.summary} openCount={j.data.trades.filter((t) => t.open).length} />
            {!stats?.closed && <p className="cap">No closed trades yet; return and win-rate statistics are unavailable.</p>}
            <div className="table-wrap">
              <table className="table">
                <thead><tr><th scope="col">Ticker</th><th scope="col" className="num">Shares</th><th scope="col" className="num">Entry</th>
                  <th scope="col" className="num">Mark / exit</th><th scope="col" className="num">Stop</th><th scope="col" className="num">At risk</th><th scope="col" className="num">P&amp;L</th><th scope="col" className="hide-narrow">When</th><th scope="col"><span className="sr-only">Actions</span></th></tr></thead>
                <tbody>{j.data.trades.map((t) => <Row key={t.id} t={t} pro={pro} onChanged={refresh} />)}</tbody>
              </table>
            </div>
            <p className="cap">Your own records, not HSF results. Not financial advice.</p>
          </Card>
        )}
      <JournalInsightsCard pro={pro} version={changes} />
      <JournalCoach />
      {(page > 0 || j.data?.has_more) && <nav className="pager" aria-label="Journal pages">
        <button type="button" className="btn" disabled={page === 0 || j.loading || j.refreshing} onClick={() => setPage((p) => p - 1)}>Previous page</button>
        <span className="cap">Page {page + 1}</span>
        <button type="button" className="btn" disabled={!j.data?.has_more || j.loading || j.refreshing} onClick={() => setPage((p) => p + 1)}>Next page</button>
      </nav>}
    </div>
  );
}
