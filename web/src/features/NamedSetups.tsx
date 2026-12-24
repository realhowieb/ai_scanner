"use client";

// Named rules-based setups (scan.setups on the API): plain rules a trader can read and check.
// Chips on Scanner rows open the rule checklist with the numbers behind each rule and the
// setup's record so far; the record table is the same on /results and Track record.
import { Popover } from "radix-ui";

import { api, unwrap } from "@/api/client";
import type { Schemas } from "@/api/client";
import { useApi } from "@/hooks/useApi";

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
  return (
    <section className="card stack-sm" aria-labelledby={headingId}>
      <h2 id={headingId} className="h3">{title}</h2>
      <p className="cap">
        Each setup is a short list of plain rules. A stock counts once per setup per day, from that day&apos;s close to the close {record.horizon_days} trading days later,
        losers included. &quot;Reached +{record.hit_threshold_pct}%&quot; means the best high in those days was at least {record.hit_threshold_pct}% above the entry.
        Setups with fewer than {record.min_picks} finished picks show the count only. Ordered by number of picks, not by results.
      </p>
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
      </div>
      {rows.some((r) => r.recomputed > 0) && <p className="cap">Picks before the setups went live were rebuilt from saved scans with the same rules.</p>}
    </section>
  );
}

/** The Track record page's card: loads the record itself. */
export function SetupRecordCard() {
  const r = useSetupRecord();
  if (!r.data) return null;
  return <SetupRecordTable record={r.data} title="By named setup" headingId="named-setups-h" />;
}
