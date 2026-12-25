"use client";

// Named rules-based setups (scan.setups on the API): plain rules a trader can read and check.
// Chips on Scanner rows open the rule checklist with the numbers behind each rule and the
// setup's record so far; the record table is the same on /results and Track record.
import { Popover } from "radix-ui";
import { useState } from "react";

import { api, unwrap } from "@/api/client";
import type { Schemas } from "@/api/client";
import { useApi } from "@/hooks/useApi";

import { ConditionPill, useMarketCondition } from "./MarketCondition";

type Named = Schemas["NamedSetup"];
export type SetupRecord = Schemas["SetupRecord"];
type RecordRow = Schemas["SetupRecordRow"];

/** The per-setup record, fetched once and shared by every chip on the page. */
export function useSetupRecord(enabled = true) {
  return useApi(enabled ? "public:setups" : null, (signal) => unwrap(api.GET("/v1/public/setups", { signal })));
}

const fmt = (v: number | null | undefined, sign = true) =>
  v == null ? "—" : `${sign && v > 0 ? "+" : ""}${v.toFixed(1)}%`;
const tone = (v: number | null | undefined) => (v == null ? "" : v > 0 ? "up" : v < 0 ? "down" : "");

/** One line: how this setup has done so far, or how many picks it still needs. */
export function RecordLine({ row, minPicks }: { row?: RecordRow; minPicks?: number }) {
  if (!row) return null;
  if (!row.enough_data) {
    return <p className="cap setup-record-line">Too early to tell: {row.matured} of {minPicks ?? 30} finished picks so far.</p>;
  }
  return (
    <p className="body-sm setup-record-line">
      <b>{row.name} so far</b> (5 trading days after): reached +4% in <b>{fmt(row.hit_rate, false)}</b>,
      average <b className={tone(row.avg_return_5d)}>{fmt(row.avg_return_5d)}</b>,
      vs SPY <b className={tone(row.avg_vs_spy_5d)}>{fmt(row.avg_vs_spy_5d)}</b>,
      worst 5% <b className="down">{fmt(row.worst_5pct)}</b> · {row.matured.toLocaleString()} picks
    </p>
  );
}

const pts = (v: number | null | undefined) => (v == null ? "—" : `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v).toFixed(1)}`);

/** How this setup did in today's market condition and in the best other one (popover line). */
export function ConditionLine({ row }: { row?: RecordRow }) {
  const c = useMarketCondition().data;
  const split = row?.by_condition;
  if (!c?.available || !c.condition || !split?.length) return null;
  const now = split.find((x) => x.condition === c.condition);
  if (!now) return null;
  const others = split.filter((x) => x.condition !== c.condition && x.enough_data && x.avg_vs_spy_5d != null);
  return (
    <p className="body-sm setup-condition-line" data-testid="setup-condition-line">
      <ConditionPill condition={c.condition} label={`Market now: ${c.label}`} />{" "}
      {now.enough_data && now.avg_vs_spy_5d != null
        ? <>In {c.label} markets, past {row!.name} picks averaged <b className={tone(now.avg_vs_spy_5d)}>{pts(now.avg_vs_spy_5d)} vs SPY</b> over 5 days ({now.matured.toLocaleString()} picks).</>
        : <>Too few past {row!.name} picks in {c.label} markets to tell ({now.matured}).</>}
      {others.map((o) => <span key={o.condition}> {o.label}: <b className={tone(o.avg_vs_spy_5d)}>{pts(o.avg_vs_spy_5d)}</b> ({o.matured.toLocaleString()}).</span>)}
    </p>
  );
}

function Checklist({ s }: { s: Named }) {
  return (
    <ul className="setup-rules" aria-label={`${s.name} rules`}>
      {(s.rules ?? []).map((r) => (
        <li key={r.label}>
          <span className={r.passed ? "up" : r.passed === false ? "down" : "cap"} aria-hidden="true">{r.passed ? "✓" : r.passed === false ? "✗" : "?"}</span>
          <span className="setup-rule-label">{r.label}<span className="sr-only">{r.passed ? ": passes" : r.passed === false ? ": fails" : ": unknown"}</span></span>
          {r.value && <span className="mono cap">{r.value}</span>}
        </li>
      ))}
    </ul>
  );
}

/** A named setup chip; tapping it shows the rules, checked, and the setup's record. */
export function SetupChip({ s, ticker, record }: { s: Named; ticker: string; record?: SetupRecord | null }) {
  const row = record?.setups?.find((x) => x.id === s.id);
  return (
    <Popover.Root>
      <Popover.Trigger className="chip setup-chip" aria-label={`${s.name}: show the rules for ${ticker}`}>{s.name}</Popover.Trigger>
      <Popover.Portal>
        <Popover.Content className="hint-pop setup-pop" side="bottom" align="start" sideOffset={6} collisionPadding={12}>
          <p className="hint-title">{ticker} · {s.name}</p>
          <p className="cap">{s.summary}</p>
          <Checklist s={s} />
          <RecordLine row={row} minPicks={record?.min_picks} />
          <ConditionLine row={row} />
          <p className="cap">Plain rules, checked on the latest scan. Not a recommendation.</p>
          <Popover.Arrow className="hint-arrow" width={12} height={6} />
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  );
}

export function SetupChips({ setups, ticker, record }: { setups?: Named[] | null; ticker: string; record?: SetupRecord | null }) {
  if (!setups?.length) return null;
  return <span className="setup-chips">{setups.map((s) => <SetupChip key={s.id} s={s} ticker={ticker} record={record} />)}</span>;
}

/** Every setup's rule and record, ordered by number of picks (never by results). */
export function SetupRecordTable({ record, title = "How each setup has done", headingId = "setups-h" }: {
  record: SetupRecord; title?: string; headingId?: string;
}) {
  const rows = record.setups ?? [];
  const [view, setView] = useState<"all" | "condition">("all");
  const hasSplit = rows.some((r) => r.by_condition?.length);
  return (
    <section className="card stack-sm" aria-labelledby={headingId}>
      <h2 id={headingId} className="h3">{title}</h2>
      {hasSplit && <div className="chip-row" role="group" aria-label="Setup record view">
        <button type="button" className="chip" aria-pressed={view === "all"} onClick={() => setView("all")}>All markets</button>
        <button type="button" className="chip" aria-pressed={view === "condition"} onClick={() => setView("condition")}>By market condition</button>
      </div>}
      <p className="cap">
        Each setup is a short list of plain rules. A stock counts once per setup per day, from that day&apos;s close to the close {record.horizon_days} trading days later,
        losers included. &quot;Reached +{record.hit_threshold_pct}%&quot; means the best high in those days was at least {record.hit_threshold_pct}% above the entry.
        Setups with fewer than {record.min_picks} finished picks show the count only. Ordered by number of picks, not by results.
      </p>
      {view === "condition" && hasSplit ? <ConditionTable rows={rows} minPicks={record.min_picks} horizon={record.horizon_days} /> : (
      <div className="table-wrap" tabIndex={0} role="region" aria-label="Setup record table; scroll sideways for more columns">
        <table className="table setup-record">
          <thead>
            <tr>
              <th scope="col">Setup</th><th scope="col" className="hide-narrow">Rules</th><th scope="col" className="num">Picks</th>
              <th scope="col" className="num">Reached +{record.hit_threshold_pct}%</th><th scope="col" className="num">Avg {record.horizon_days}d</th>
              <th scope="col" className="num">vs SPY</th><th scope="col" className="num">Worst 5%</th><th scope="col">Evidence</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.id}>
                <th scope="row">{r.name}</th>
                <td className="hide-narrow cap">{(r.rules ?? []).join(" · ")}</td>
                <td className="num mono">{r.matured.toLocaleString()}{r.pending ? <span className="cap"> +{r.pending} open</span> : null}</td>
                <td className="num mono">{fmt(r.hit_rate, false)}</td>
                <td className={`num mono ${tone(r.avg_return_5d)}`}>{fmt(r.avg_return_5d)}</td>
                <td className={`num mono ${tone(r.avg_vs_spy_5d)}`}>{fmt(r.avg_vs_spy_5d)}</td>
                <td className={`num mono ${tone(r.worst_5pct)}`}>{fmt(r.worst_5pct)}</td>
                <td>{r.enough_data
                  ? <span className="pill pill-up">Enough data</span>
                  : <span className="pill pill-warn">Too early ({r.matured} of {record.min_picks})</span>}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>)}
      {rows.some((r) => r.recomputed > 0) && <p className="cap">Picks before the setups went live were rebuilt from saved scans with the same rules.</p>}
    </section>
  );
}

/** Each setup's 5-day move vs SPY in each market condition (the SPY rule on the badge, taken
 * at the close before each pick). Cells under min_picks say "too few yet". */
function ConditionTable({ rows, minPicks, horizon }: { rows: RecordRow[]; minPicks: number; horizon: number }) {
  const conds = rows.find((r) => r.by_condition?.length)?.by_condition ?? [];
  return (
    <>
      <div className="table-wrap" tabIndex={0} role="region" aria-label="Setup record by market condition">
        <table className="table setup-record" data-testid="setup-record-by-condition">
          <thead><tr><th scope="col">Setup</th>{conds.map((c) => <th key={c.condition} scope="col" className="num">{c.label}</th>)}</tr></thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.id}>
                <th scope="row">{r.name}</th>
                {conds.map((c) => {
                  const x = r.by_condition?.find((y) => y.condition === c.condition);
                  return <td key={c.condition} className={`num mono ${x?.enough_data ? tone(x.avg_vs_spy_5d) : "cap"}`}>
                    {x?.enough_data ? <>{pts(x.avg_vs_spy_5d)} <span className="cap">({x.matured.toLocaleString()})</span></> : `too few yet (${x?.matured ?? 0})`}
                  </td>;
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="cap">Average {horizon}-day move vs SPY in points, (finished picks). Market condition is the same SPY rule as the badge, taken at the close before each pick. Fewer than {minPicks} picks shows &quot;too few yet&quot;.</p>
    </>
  );
}

/** The Track record page's card: loads the record itself. */
export function SetupRecordCard() {
  const r = useSetupRecord();
  if (!r.data) return null;
  return <SetupRecordTable record={r.data} title="By named setup" headingId="named-setups-h" />;
}
