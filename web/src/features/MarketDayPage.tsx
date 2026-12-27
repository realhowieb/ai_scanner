"use client";

// Public daily market pages (/market/{YYYY-MM-DD}) and their index (/market). One page per
// finished trading day: every stock HSF's written setups flagged that day, grouped by setup,
// with each stock's next 5 trading days vs SPY, losers listed next to winners. Days before
// the setups went live say plainly that the rules were run over the saved scan later.
import { useState } from "react";

import type { Schemas } from "@/api/client";
import Link from "@/components/Link";
import { ResearchNotice } from "@/components/ui";
import { PublicFooter, PublicHeader, useLandingVisit } from "@/features/Landing";
import { longDay, pct, price } from "@/lib/format";
import { track } from "@/lib/funnel";

type Day = Schemas["PublicMarketDay"];
type Setup = Schemas["MarketDaySetup"];
type Index = Schemas["PublicMarketDayIndex"];

const SHOW_TOP = 3;
const SHOW_BOTTOM = 3;
const tone = (v: number | null | undefined) => (v == null ? "" : v > 0 ? "up" : v < 0 ? "down" : "");
const at = (iso: string) => new Date(`${iso}T12:00:00Z`);

/** "Mon Dec 15" */
function navDay(iso: string): string {
  return at(iso).toLocaleDateString("en-US", { timeZone: "UTC", weekday: "short", month: "short", day: "numeric" });
}

function PickRow({ p }: { p: Setup["picks"][number] }) {
  return (
    <tr>
      <td><Link href={`/ticker/${p.ticker}`} className="mono strong">{p.ticker}</Link></td>
      <td className="num mono">{price(p.price)}</td>
      <td className={`num mono ${tone(p.return_5d)}`}>{p.matured ? pct(p.return_5d, 1) : <span className="cap">pending</span>}</td>
      <td className={`num mono ${tone(p.vs_spy_5d)}`}>{p.matured ? pct(p.vs_spy_5d, 1) : "—"}</td>
      <td className="num mono">{p.matured ? pct(p.dip_5d, 1) : "—"}</td>
    </tr>
  );
}

function SetupCard({ s }: { s: Setup }) {
  const [all, setAll] = useState(false);
  const cut = !all && s.picks.length > SHOW_TOP + SHOW_BOTTOM + 1;
  const top = cut ? s.picks.slice(0, SHOW_TOP) : s.picks;
  const bottom = cut ? s.picks.slice(-SHOW_BOTTOM) : [];
  return (
    <section className="card stack-sm" aria-labelledby={`md-${s.id}`} data-testid="market-day-setup">
      <h2 id={`md-${s.id}`} className="h3">{s.name} <span className="chip">{s.count} stock{s.count === 1 ? "" : "s"}</span></h2>
      <p className="cap">{s.summary} <Link href="/results">Rules and full record</Link></p>
      {s.matured > 0 ? (
        <p className="cap market-day-sum">
          <span>Avg 5 days: <b className={`mono ${tone(s.avg_return_5d)}`}>{pct(s.avg_return_5d, 1)}</b></span>
          <span>vs SPY: <b className={`mono ${tone(s.avg_vs_spy_5d)}`}>{pct(s.avg_vs_spy_5d, 1)}</b></span>
          <span>Beat SPY: <b className="mono">{s.beat_spy} of {s.matured}</b></span>
        </p>
      ) : <p className="cap">5-day results fill in once these picks have had 5 trading days.</p>}
      <div className="table-wrap" tabIndex={0} role="region" aria-label={`${s.name} picks`}>
        <table className="table">
          <thead><tr>
            <th scope="col">Stock</th><th scope="col" className="num">Price</th><th scope="col" className="num">5 days</th>
            <th scope="col" className="num">vs SPY</th><th scope="col" className="num">Deepest dip</th>
          </tr></thead>
          <tbody>
            {top.map((p) => <PickRow key={p.ticker} p={p} />)}
            {cut && (
              <tr><td colSpan={5} className="cap">… {s.picks.length - SHOW_TOP - SHOW_BOTTOM} more, then the weakest:</td></tr>
            )}
            {bottom.map((p) => <PickRow key={p.ticker} p={p} />)}
          </tbody>
        </table>
      </div>
      {cut && <button type="button" className="btn btn-sm" onClick={() => setAll(true)}>Show all {s.count}</button>}
    </section>
  );
}

export function MarketDayView({ page: p }: { page: Day | null }) {
  useLandingVisit("market_day");
  return (
    <div className="pub">
      <PublicHeader />
      <main id="main" className="pub-main ticker-main">
        {!p ? (
          <section className="card stack">
            <h1 className="h1">Market day</h1>
            <p className="body-sm">HSF is busy right now. Try again in a moment.</p>
            <div className="row-actions"><Link href="/market" className="btn">All market days</Link></div>
          </section>
        ) : (
          <>
            <nav aria-label="Breadcrumb" className="cap"><Link href="/market">Market days</Link> › {longDay(p.day)}</nav>
            <header className="ticker-hero">
              <div>
                <h1 className="h1">Stock setups for {longDay(p.day)}</h1>
                <p className="cap">What HSF&apos;s written rules flagged that day and how each stock did over the next 5 trading days. Research, not investment advice.</p>
              </div>
              <nav className="row-actions" aria-label="Other days">
                {p.previous_day && <Link href={`/market/${p.previous_day}`} className="btn">‹ {navDay(p.previous_day)}</Link>}
                {p.next_day && <Link href={`/market/${p.next_day}`} className="btn">{navDay(p.next_day)} ›</Link>}
              </nav>
            </header>
            <div className="market-day-tiles" data-testid="market-day-summary">
              <div className="card tile">
                <p className="cap">Market condition going in</p>
                <p className="strong">{p.condition.available && p.condition.label ? <span className="chip">{p.condition.label}</span> : "—"}</p>
                <p className="cap">From SPY&apos;s trend and swings at the previous close.</p>
              </div>
              <div className="card tile">
                <p className="cap">Index close</p>
                {p.indexes.length ? (
                  <p className="mono">{p.indexes.map((x, i) => (
                    <span key={x.ticker}>{i ? " · " : ""}{x.ticker} <b className={tone(x.chg_pct)}>{pct(x.chg_pct, 1)}</b></span>
                  ))}</p>
                ) : <p className="cap">Not available right now.</p>}
              </div>
              <div className="card tile">
                <p className="cap">Setups flagged</p>
                <p className="mono strong">{p.stocks} stock{p.stocks === 1 ? "" : "s"} <span className="cap">across {p.setups.length} setup{p.setups.length === 1 ? "" : "s"}</span></p>
                <p className="cap">{p.matured
                  ? <>5-day results: <b className="up">{p.beat_spy} beat SPY</b> · <b className="down">{p.trailed_spy} trailed SPY</b></>
                  : "5-day results fill in as each pick finishes."}</p>
              </div>
            </div>
            {p.backfilled && (
              <p className="notice" role="note" data-testid="market-day-backfilled">
                {p.live_since
                  ? `Setups for days before ${longDay(p.live_since)} were found by running the same rules over that day's saved scan later. They weren't shown to members in real time.`
                  : "These setups were found by running the same rules over that day's saved scan later. They weren't shown to members in real time."}
              </p>
            )}
            <div className="market-day-grid">
              {p.setups.map((s) => <SetupCard key={s.id} s={s} />)}
            </div>
            <p className="notice" role="note">
              One day of results says nothing about an edge. The <Link href="/results">full public track record</Link> covers every day, losers included.
              {p.week && <> This week in one page: <Link href={`/weekly/${p.week}`}>weekly recap {p.week}</Link>.</>}
            </p>
            <section className="card ticker-lock" aria-label="With a free account">
              <p className="body-sm"><b>See today&apos;s setups as they appear.</b> A free account has the live Scanner, setup alerts and the HSF Score.</p>
              <div className="row-actions">
                <Link href="/signup?next=%2Fscanner" className="btn btn-primary" onClick={() => track("primary_cta_click", "market_day")}>Start free</Link>
                <Link href="/login?next=%2Fscanner" className="btn">Sign in</Link>
              </div>
            </section>
            <ResearchNotice compact />
            <p className="cap">Setups are mechanical rule checks on saved scan data, not recommendations. Past results don&apos;t promise future ones.</p>
          </>
        )}
      </main>
      <PublicFooter />
    </div>
  );
}

export function MarketDayIndexView({ index }: { index: Index | null }) {
  useLandingVisit("market_index");
  const days = index?.days ?? [];
  const months: Record<string, typeof days> = {};
  for (const d of days) (months[d.day.slice(0, 7)] ??= []).push(d);
  return (
    <div className="pub">
      <PublicHeader />
      <main id="main" className="pub-main ticker-main">
        <section className="stack-sm">
          <h1 className="h1">Daily stock setups and what happened next</h1>
          <p className="body-sm">One page per trading day: every stock HSF&apos;s 6 written setups flagged, and each stock&apos;s next 5 trading days vs SPY. Losers included. {index ? `${days.length} days.` : ""}</p>
          {index?.live_since && <p className="cap">Days before {longDay(index.live_since)} were found by running the same rules over each day&apos;s saved scan later.</p>}
        </section>
        {!index ? <section className="card"><p className="body-sm">The list isn&apos;t available right now. Try again in a moment.</p></section> : (
          Object.entries(months).map(([m, ds]) => (
            <section key={m} className="card stack-sm" aria-labelledby={`mi-${m}`} data-testid="market-index-month">
              <h2 id={`mi-${m}`} className="h3">{at(`${m}-15`).toLocaleDateString("en-US", { timeZone: "UTC", month: "long", year: "numeric" })}</h2>
              <div className="chip-row">
                {ds.map((d) => (
                  <Link key={d.day} href={`/market/${d.day}`} className="chip">{navDay(d.day)} <span className="cap">· {d.picks}</span></Link>
                ))}
              </div>
            </section>
          ))
        )}
        <p className="cap"><Link href="/ticker">Stocks and their setup history</Link> · <Link href="/weekly">Weekly recap</Link> · <Link href="/results">Track record</Link></p>
        <ResearchNotice compact />
      </main>
      <PublicFooter />
    </div>
  );
}
