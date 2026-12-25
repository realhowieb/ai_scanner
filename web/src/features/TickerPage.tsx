"use client";

// Public ticker pages (/ticker/{T}) and their index (/ticker). Built for search: each page shows
// what only HSF records about the stock (today's setup check with every rule, how that setup
// has done across all stocks, the stock's own past setups with losers), while the HSF Score,
// reasons, trade plan and alerts stay in the free account.
import type { Schemas } from "@/api/client";
import Link from "@/components/Link";
import { ResearchNotice } from "@/components/ui";
import { PublicFooter, PublicHeader, useLandingVisit } from "@/features/Landing";
import { etTime, pct, price, shortDate } from "@/lib/format";
import { track } from "@/lib/funnel";

type Page = Schemas["PublicTickerPage"];
type Check = Schemas["TickerSetupCheck"];
type Index = Schemas["PublicTickerIndex"];

export const SETUP_NAMES: Record<string, string> = {
  breakout: "Breakout", pullback: "Pullback in uptrend", gap_and_go: "Gap and go",
  coiled: "Coiled near high", golden_cross: "Golden cross", oversold_bounce: "Oversold bounce",
};

const tone = (v: number | null | undefined) => (v == null ? "" : v > 0 ? "up" : v < 0 ? "down" : "");
const share = (v: number | null | undefined) => (v == null ? "—" : `${Math.round(v)}%`);

function Rules({ c }: { c: Check }) {
  return (
    <ul className="setup-rules" aria-label={`${c.name} rules`}>
      {(c.rules ?? []).map((r) => (
        <li key={r.label}>
          <span className={r.passed ? "up" : r.passed === false ? "down" : "cap"} aria-hidden="true">{r.passed ? "✓" : r.passed === false ? "✗" : "?"}</span>
          <span className="setup-rule-label">{r.label}<span className="sr-only">{r.passed ? ": passes" : r.passed === false ? ": fails" : ": unknown"}</span></span>
          {r.value && <span className="mono cap">{r.value}</span>}
        </li>
      ))}
    </ul>
  );
}

function SetupCheck({ p }: { p: Page }) {
  const matched = p.checks.filter((c) => c.matched);
  const near = p.checks.filter((c) => !c.matched && c.passed > 0).slice(0, 2);
  return (
    <section className="card stack-sm" aria-labelledby="tk-check-h" data-testid="ticker-setup-check">
      <h2 id="tk-check-h" className="h3">Today&apos;s setup check</h2>
      {!p.in_latest_scan ? (
        <p className="body-sm">{p.ticker} wasn&apos;t in the latest scan&apos;s list, so there is no rule check for it today. HSF checks every stock in each scan against 6 written rule sets.</p>
      ) : (
        <>
          <p className="cap">HSF checks every stock in each scan against 6 written rule sets. This is how {p.ticker} did on the {etTime(p.scan_at)} scan.</p>
          <div className="chip-row">
            {matched.map((c) => <span key={c.id} className="chip setup-chip">✓ {c.name}</span>)}
            {near.map((c) => <span key={c.id} className="chip">{c.name}: {c.passed} of {c.total}</span>)}
            {!matched.length && !near.length && <span className="cap">No setup matched today.</span>}
          </div>
          {(matched.length ? matched : near.slice(0, 1)).map((c) => (
            <div key={c.id}>
              <p className="strong">{c.name}</p>
              <p className="cap">{c.summary}</p>
              <Rules c={c} />
            </div>
          ))}
        </>
      )}
      <p className="cap">
        {p.condition.available && p.condition.label ? <>Market condition: <b>{p.condition.label}</b></> : null}
        {p.sector_strength ? <> · Sector ({p.sector_strength.etf}) vs SPY, 20 days: <b className={tone(p.sector_strength.vs_spy_20d)}>{pct(p.sector_strength.vs_spy_20d, 1)}</b>, {p.sector_strength.rank} of {p.sector_strength.count ?? 11}</> : null}
      </p>
    </section>
  );
}

function Records({ p }: { p: Page }) {
  if (!p.records.length) return null;
  return (
    <>
      {p.records.map((r) => (
        <section key={r.id} className="card stack-sm" aria-labelledby={`tk-rec-${r.id}`} data-testid="ticker-setup-record">
          <h2 id={`tk-rec-${r.id}`} className="h3">How &quot;{r.name}&quot; has done</h2>
          <p className="cap">Every pick across all stocks{r.first_day ? ` since ${shortDate(r.first_day)}` : ""}, held 5 trading days. Losers included.</p>
          {r.enough_data ? (
            <>
              <div className="record-stats">
                <div className="tile"><p className="cap">Picks</p><p className="mono strong">{r.matured.toLocaleString()}</p></div>
                <div className="tile"><p className="cap">Avg vs SPY</p><p className={`mono strong ${tone(r.avg_vs_spy_5d)}`}>{pct(r.avg_vs_spy_5d, 1)}</p></div>
                <div className="tile"><p className="cap">Went up</p><p className="mono strong">{share(r.up_rate)}</p></div>
              </div>
              <p className="cap">Typical dip within the 5 days: {pct(r.dip_median, 1)}. Worst 5% of picks: {pct(r.worst_5pct, 1)}. <Link href="/results">Full setup record</Link></p>
            </>
          ) : (
            <p className="cap">Too early to tell: {r.matured} finished picks so far. <Link href="/results">Full setup record</Link></p>
          )}
        </section>
      ))}
    </>
  );
}

function Past({ p }: { p: Page }) {
  return (
    <section className="card stack-sm" aria-labelledby="tk-past-h" data-testid="ticker-past-setups">
      <h2 id="tk-past-h" className="h3">{p.ticker}&apos;s past setups</h2>
      {!p.past.length ? (
        <p className="body-sm">{p.ticker} hasn&apos;t matched one of HSF&apos;s setups since the record began. When it does, each one is listed here with what happened next.</p>
      ) : (
        <>
          <p className="cap">
            Each day {p.ticker} matched a setup, its price at that scan and the next 5 trading days.
            {p.own.matured > 0 && <> {p.own.up} of {p.own.matured} finished picks went up; average {pct(p.own.avg_return_5d, 1)}.</>}
          </p>
          <div className="table-wrap" tabIndex={0} role="region" aria-label={`${p.ticker} past setups`}>
            <table className="table">
              <thead><tr>
                <th scope="col">Date</th><th scope="col">Setup</th><th scope="col" className="num">Price</th>
                <th scope="col" className="num">5 days</th><th scope="col" className="num">vs SPY</th><th scope="col" className="num">Deepest dip</th>
              </tr></thead>
              <tbody>
                {p.past.map((r) => (
                  <tr key={`${r.day}-${r.setup}`}>
                    <td className="mono">{shortDate(r.day)}</td>
                    <td>{r.setup_name}</td>
                    <td className="num mono">{price(r.price)}</td>
                    <td className={`num mono ${tone(r.return_5d)}`}>{r.matured ? pct(r.return_5d, 1) : <span className="cap">pending</span>}</td>
                    <td className={`num mono ${tone(r.vs_spy_5d)}`}>{r.matured ? pct(r.vs_spy_5d, 1) : "—"}</td>
                    <td className="num mono">{r.matured ? pct(r.dip_5d, 1) : "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </section>
  );
}

function TickerLinks({ title, tickers, sub = false }: { title: string; tickers: string[]; sub?: boolean }) {
  if (!tickers.length) return null;
  return (
    <div className="stack-sm">
      {sub ? <h3 className="ticker-group">{title}</h3> : <h2 className="h3">{title}</h2>}
      <div className="chip-row">{tickers.map((t) => <Link key={t} href={`/ticker/${t}`} className="chip mono">{t}</Link>)}</div>
    </div>
  );
}

export function TickerPageView({ page: p, asked, missing }: { page: Page | null; asked: string; missing: boolean }) {
  useLandingVisit("ticker");
  const next = p ? `/stocks/${p.ticker}` : "/today";
  const signup = `/signup?next=${encodeURIComponent(next)}`;
  const firstSetup = p?.matched[0]?.name;
  return (
    <div className="pub">
      <PublicHeader />
      <main id="main" className="pub-main ticker-main">
        {!p ? (
          <section className="card stack">
            <h1 className="h1 mono">{asked || "Stock"}</h1>
            <p className="body-sm">{missing ? "We don't have that stock." : "HSF is busy right now. Try again in a moment."}</p>
            <div className="row-actions"><Link href="/ticker" className="btn">Browse stocks</Link><Link href="/" className="btn">What is HSF?</Link></div>
          </section>
        ) : (
          <>
            <nav aria-label="Breadcrumb" className="cap"><Link href="/ticker">Stocks</Link>{p.sector ? <> › {p.sector}</> : null} › {p.ticker}</nav>
            <header className="ticker-hero">
              <div>
                <h1 className="h1"><span className="mono">{p.ticker}</span>{p.name && <span className="ticker-name"> {p.name}</span>}</h1>
                <p className="cap">
                  {[p.sector, p.industry, p.size].filter(Boolean).join(" · ")}
                  {p.next_earnings ? ` · Next earnings ${shortDate(p.next_earnings)}` : ""}
                </p>
              </div>
              {p.price != null && (
                <div className="ticker-quote">
                  <p className="share-price mono"><span>{price(p.price)}</span>{" "}
                    <span className={tone(p.change_pct)}>{(p.change_pct ?? 0) >= 0 ? "▲" : "▼"} {pct(p.change_pct)}</span></p>
                  <p className="cap">{p.price_from_scan && p.scan_at ? `As of the ${etTime(p.scan_at)} scan` : "Latest trade"}</p>
                </div>
              )}
            </header>
            <div className="ticker-grid">
              <SetupCheck p={p} />
              <div className="stack">{p.records.length ? <Records p={p} /> : (
                <section className="card stack-sm">
                  <h2 className="h3">How HSF&apos;s setups have done</h2>
                  <p className="cap">Every pick of every setup across all stocks, held 5 trading days, losers included, is on the public record.</p>
                  <p><Link href="/results">See the setup record</Link></p>
                </section>
              )}</div>
            </div>
            <Past p={p} />
            <section className="card ticker-lock" aria-label="With a free account">
              <p className="body-sm">🔒 The HSF Score, every reason and risk, a trade plan with a stop based on the setup, and alerts for {p.ticker} are in the free account.</p>
              <div className="row-actions">
                <Link href={signup} className="btn btn-primary" onClick={() => track("primary_cta_click", "ticker")}>See the full {p.ticker} page, free</Link>
                <Link href={`/login?next=${encodeURIComponent(next)}`} className="btn">Sign in</Link>
              </div>
            </section>
            <section className="card stack-sm" aria-label="Related stocks">
              <TickerLinks title={firstSetup ? `Also matching ${firstSetup} today` : ""} tickers={firstSetup ? p.related.setup : []} />
              <TickerLinks title={p.sector ? `Other ${p.sector} stocks` : "Other stocks"} tickers={p.related.sector} />
              <p className="cap"><Link href="/ticker">All stocks with setup history</Link></p>
            </section>
            <ResearchNotice compact />
            <p className="cap">Setups are mechanical rule checks on saved scan data, not recommendations. Past results don&apos;t promise future ones; the record above includes every pick, good and bad.</p>
          </>
        )}
      </main>
      <PublicFooter />
    </div>
  );
}

export function TickerIndexView({ index }: { index: Index | null }) {
  useLandingVisit("ticker_index");
  const rows = index?.tickers ?? [];
  const today: Record<string, string[]> = {};
  for (const r of rows) for (const s of r.today ?? []) (today[s] ??= []).push(r.ticker);
  const bySector: Record<string, string[]> = {};
  for (const r of rows) (bySector[r.sector || "Other"] ??= []).push(r.ticker);
  const sectors = Object.keys(bySector).sort((a, b) => (a === "Other" ? 1 : b === "Other" ? -1 : a.localeCompare(b)));
  return (
    <div className="pub">
      <PublicHeader />
      <main id="main" className="pub-main ticker-main">
        <section className="stack-sm">
          <h1 className="h1">Stocks and their setup history</h1>
          <p className="body-sm">Every stock that has matched one of HSF&apos;s 6 written setups, with the rules checked and what happened next. {index ? `${rows.length.toLocaleString()} stocks.` : ""}</p>
        </section>
        {!index ? <section className="card"><p className="body-sm">The list isn&apos;t available right now. Try again in a moment.</p></section> : (
          <>
            {Object.keys(today).length > 0 && (
              <section className="card stack-sm" aria-labelledby="tk-today-h" data-testid="ticker-index-today">
                <h2 id="tk-today-h" className="h3">Matching a setup in the latest scan{index.scan_at ? ` (${etTime(index.scan_at)})` : ""}</h2>
                {Object.keys(SETUP_NAMES).filter((id) => today[id]?.length).map((id) => (
                  <TickerLinks key={id} sub title={SETUP_NAMES[id]!} tickers={today[id]!.slice(0, 40)} />
                ))}
              </section>
            )}
            <section className="card stack-sm" aria-labelledby="tk-sectors-h">
              <h2 id="tk-sectors-h" className="h3">By sector</h2>
              {sectors.map((s) => <TickerLinks key={s} sub title={s} tickers={bySector[s]!} />)}
            </section>
          </>
        )}
        <ResearchNotice compact />
      </main>
      <PublicFooter />
    </div>
  );
}
