"use client";

// hsfinest.com: the front door for the HS Finest family of apps (Stock Scanner, FirstKnock,
// Payday, Crew, TollGuard) and the shared HS Finest account. Stock Scanner's own landing page is at
// /stock-scanner; Payday's at /payday; Crew's at /crew; TollGuard's (with its waitlist) at /tollguard.
import Link from "@/components/Link";
import { useState } from "react";
import type { FormEvent, ReactNode } from "react";

import { publicApi, unwrap } from "@/api/client";
import { ErrorLine } from "@/components/ui";
import { LegalLinks } from "@/components/LegalLinks";
import { useAction } from "@/hooks/useAction";
import { MUSIC_ORIGIN } from "@/lib/siteHosts";

export const ACCOUNTS_ORIGIN = "https://accounts.hsfinest.com";
export const FIRSTKNOCK_ORIGIN = "https://firstknock.hsfinest.com";
export const PAYDAY_ORIGIN = "https://payday.hsfinest.com";
export const CREW_ORIGIN = "https://crew.hsfinest.com";
const SIGNUP_URL = `${ACCOUNTS_ORIGIN}/login/?signup=1`;

export const FAMILY_HEADLINE = "Practical tools for people who work for their money.";
export const FAMILY_SUB = "Five apps, one account. Find the trade, work the territory, track every commission, lead your team, and stop tolls and tickets from turning into penalties.";

type AppKey = "scanner" | "firstknock" | "payday" | "crew" | "tollguard";

export function AppIcon({ app, size = 26 }: { app: AppKey; size?: number }) {
  const path = {
    scanner: <><path d="M3 17l6-6 4 4 8-8" /><path d="M15 7h6v6" /></>,
    firstknock: <><path d="M3 21h18" /><path d="M6 21V4a1 1 0 0 1 1-1h10a1 1 0 0 1 1 1v17" /><path d="M14 12h.01" /></>,
    crew: <><path d="M8 21h8M12 17v4M7 4h10v4a5 5 0 0 1-10 0V4z" /><path d="M7 6H4a3 3 0 0 0 3 4M17 6h3a3 3 0 0 1-3 4" /></>,
    payday: <><rect x="2" y="6" width="20" height="12" rx="2" /><circle cx="12" cy="12" r="2.5" /><path d="M6 12h.01M18 12h.01" /></>,
    tollguard: <><path d="M12 3l8 3v6c0 4.5-3.4 8.3-8 9-4.6-.7-8-4.5-8-9V6l8-3z" /><path d="M9 12l2 2 4-4" /></>,
  }[app];
  return (
    <span className={`fam-icon ${app}`} aria-hidden="true">
      <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">{path}</svg>
    </span>
  );
}

export const FAMILY_APPS: { key: AppKey; name: string; who: string; pitch: string; points: string[]; href: string; cta: string; badge?: string }[] = [
  { key: "scanner", name: "Stock Scanner", who: "For traders",
    pitch: "Daily ranked market scans plus custom scans with your own filters, so you spend your time researching candidates instead of hunting for them.",
    points: ["Today's ranked stocks with market context", "Custom scans with RSI and MACD filters", "Watchlists, alerts and a trading journal"],
    href: "/stock-scanner", cta: "Learn more about Stock Scanner" },
  { key: "firstknock", name: "FirstKnock", who: "For door-to-door sales reps",
    pitch: "Be the first to knock on new businesses: FirstKnock finds the ones opening, moving or building out, and ranks them for what you sell.",
    points: ["Permits, liquor licenses, local news and the map", "Ranked for your trade, with a suggested opener", "Your own pipeline and a Monday email of new leads"],
    href: "/firstknock", cta: "Learn more about FirstKnock" },
  { key: "payday", name: "Payday", who: "For door-to-door sales reps", badge: "New",
    pitch: "Know exactly what you've earned and what you're still owed: Payday tracks every commission from close to check.",
    points: ["Every sale, payout and clawback in one place", "A monthly goal with how many closes get you there", "How much of each check to set aside for taxes"],
    href: "/payday", cta: "Learn more about Payday" },
  { key: "crew", name: "Crew", who: "For sales managers", badge: "New",
    pitch: "See who's knocking, who's closing and who needs a hand: one leaderboard for your whole door-to-door team.",
    points: ["Live leaderboard from FirstKnock and Payday", "Contests with prizes that run themselves", "Territories, and pay that stays private"],
    href: "/crew", cta: "Learn more about Crew" },
  { key: "tollguard", name: "TollGuard", who: "For drivers and small fleets", badge: "Early access",
    pitch: "Keeps toll violations, parking tickets and rental-car toll charges from turning into penalties, for one car or a whole fleet.",
    points: ["Files Bay Area FasTrak disputes automatically", "Tracks contest deadlines and writes the letters", "Shows penalties avoided and why a car keeps getting flagged"],
    href: "/tollguard", cta: "Learn more about TollGuard" },
];

export function FamilyHeader() {
  return (
    <header className="pub-head">
      <Link href="/" className="brand fam-brand"><span className="fam-mark" aria-hidden="true">HSF</span>HS Finest</Link>
      <nav aria-label="Site" className="pub-nav">
        <Link href="/#apps">Apps</Link>
        <a href={MUSIC_ORIGIN}>Music &amp; Shop</a>
        <a href={`${ACCOUNTS_ORIGIN}/`}>Sign in</a>
        <a href={SIGNUP_URL} className="btn btn-primary btn-sm">Create account</a>
      </nav>
    </header>
  );
}

export function FamilyFooter() {
  return (
    <footer className="pub-foot">
      <p className="cap"><b>HS Finest</b> · <Link href="/stock-scanner">Stock Scanner</Link> · <Link href="/firstknock">FirstKnock</Link> · <Link href="/payday">Payday</Link> · <Link href="/crew">Crew</Link> · <Link href="/tollguard">TollGuard</Link> · <a href={`${ACCOUNTS_ORIGIN}/`}>Your HS Finest account</a></p>
      <p className="cap">Also from HS Finest: <a href={MUSIC_ORIGIN}>High Society&apos;s Finest music &amp; community</a></p>
      <p className="cap"><LegalLinks /></p>
      <p className="cap">Stock Scanner is a market-research tool, not financial advice. TollGuard is independent and not affiliated with any toll agency, city or rental company.</p>
    </footer>
  );
}

function Shell({ children }: { children: ReactNode }) {
  return (
    <div className="pub fam">
      <FamilyHeader />
      <main id="main" className="pub-main stack">{children}</main>
      <FamilyFooter />
    </div>
  );
}

export function FamilyHome() {
  return (
    <Shell>
      <section className="hero fam-hero stack-sm">
        <p className="eyebrow">The HS Finest family of apps</p>
        <h1 className="hero-title">{FAMILY_HEADLINE}</h1>
        <p className="hero-text">{FAMILY_SUB}</p>
        <div className="row-actions">
          <a href="#apps" className="btn btn-primary">Explore the apps</a>
          <a href={SIGNUP_URL} className="btn">Create your HS Finest account</a>
        </div>
      </section>

      <section id="apps" aria-labelledby="apps-h" className="stack-sm">
        <div className="card-head">
          <h2 id="apps-h" className="h2">Our apps</h2>
          <p className="body-sm">Each one has its own page with features and how to get started.</p>
        </div>
        <ul className="fam-grid">
          {FAMILY_APPS.map((a) => (
            <li key={a.key} className={`card fam-card ${a.key}`}>
              <div className="fam-card-top">
                <AppIcon app={a.key} />
                {a.badge && <span className="fam-badge">{a.badge}</span>}
              </div>
              <div className="stack-xs">
                <p className="fam-who">{a.who}</p>
                <h3 className="h3">{a.name}</h3>
                <p className="body-sm">{a.pitch}</p>
              </div>
              <ul className="fam-points">
                {a.points.map((p) => <li key={p}>{p}</li>)}
              </ul>
              {a.href.startsWith("/")
                ? <Link href={a.href} className="fam-more">{a.cta} <span aria-hidden="true">→</span></Link>
                : <a href={a.href} className="fam-more">{a.cta} <span aria-hidden="true">→</span></a>}
            </li>
          ))}
        </ul>
      </section>

      <section className="card fam-account" aria-labelledby="acct-h">
        <div className="stack-xs">
          <h2 id="acct-h" className="h2">One HS Finest account for every app</h2>
          <p className="body-sm">Sign in once with HS Finest and use Stock Scanner, FirstKnock, Payday, Crew and TollGuard. See your apps, change your password and
            disconnect apps in one place.</p>
        </div>
        <div className="row-actions">
          <a href={SIGNUP_URL} className="btn btn-primary">Create your account</a>
          <a href={`${ACCOUNTS_ORIGIN}/`} className="btn">Manage your account</a>
        </div>
      </section>
    </Shell>
  );
}

// ---- FirstKnock -------------------------------------------------------------------------------
// The pitch, trades and plans follow FirstKnock's own site (realhowieb/sales-prospector:
// web/src/components/Landing.tsx, lib/tradeData.ts, lib/planData.ts). Keep them in step.

const FK_SIGNALS: [string, string][] = [
  ["Build-outs and move-ins", "Commercial permits for tenant improvements and new occupancy, filed weeks before a company moves in. Palo Alto, San Jose and San Francisco."],
  ["Liquor licenses", "Pending and brand-new licenses from the California ABC daily file: restaurants, bars, markets and hotels opening or changing owners."],
  ["Openings, leases and moves", "Local news about businesses opening, signing leases and relocating in your cities."],
  ["New on the map", "Offices, clinics, shops and gyms newly added to the map in your territory."],
];
const FK_TRADES: [string, string][] = [
  ["security", "Security and low-voltage"], ["solar", "Solar and energy"], ["hvac", "HVAC and mechanical"],
  ["cleaning", "Commercial cleaning"], ["it", "IT, telecom and internet"], ["pos", "POS and payments"],
  ["insurance", "Business insurance"], ["furniture", "Office furniture and interiors"],
];
const FK_PRICES = { month: 29, year: 290 };
const FK_FREE = { leads: 10, pipeline: 25 };
const FK_SIGNUP = `${FIRSTKNOCK_ORIGIN}/login/?signup=1`;

export function FirstKnockPage() {
  return (
    <Shell>
      <section className="hero fam-hero stack-sm">
        <div className="fam-card-top"><AppIcon app="firstknock" size={30} /></div>
        <p className="eyebrow">FirstKnock · For reps who sell to new businesses</p>
        <h1 className="hero-title">Be the first to knock on new businesses.</h1>
        <p className="hero-text">FirstKnock finds businesses that are opening, moving or building out, from permits, liquor licenses, local news and the
          map, and ranks them for what you sell. Sign in with your HS Finest account.</p>
        <div className="row-actions">
          <a href={FK_SIGNUP} className="btn btn-primary">Start free, no card</a>
          <a href={`${FIRSTKNOCK_ORIGIN}/login/`} className="btn">Sign in to FirstKnock</a>
        </div>
      </section>

      <section aria-labelledby="fk-signals" className="stack-sm">
        <h2 id="fk-signals" className="h2">Four signals, one list</h2>
        <div className="fam-four">
          {FK_SIGNALS.map(([t, d]) => <div key={t} className="card tile"><p className="strong">{t}</p><p className="body-sm">{d}</p></div>)}
        </div>
      </section>

      <section aria-labelledby="fk-how" className="stack-sm">
        <h2 id="fk-how" className="h2">How it works</h2>
        <ol className="steps">
          <li><b>Pick your territory and trade.</b> Leads are scored for what you sell.</li>
          <li><b>Find leads,</b> with the address, job value, contractor and a suggested opener.</li>
          <li><b>Save them to your pipeline</b> and get new ones by email every Monday.</li>
        </ol>
      </section>

      <section aria-labelledby="fk-trades" className="stack-sm">
        <h2 id="fk-trades" className="h2">Built for reps who sell to new businesses</h2>
        <ul className="fam-trades">
          {FK_TRADES.map(([id, label]) => (
            <li key={id}><a href={`${FIRSTKNOCK_ORIGIN}/for/${id}/`} className="card fam-trade">{label} <span aria-hidden="true">→</span></a></li>
          ))}
        </ul>
      </section>

      <section aria-labelledby="fk-pricing" className="stack-sm">
        <h2 id="fk-pricing" className="h2">Pricing</h2>
        <div className="fam-plans">
          <div className="card fam-plan">
            <p className="strong">Free</p>
            <p className="fam-price">$0</p>
            <ul className="fam-points">
              <li>Top {FK_FREE.leads} leads per search, every source</li>
              <li>Save up to {FK_FREE.pipeline} leads</li>
              <li>Ranked for your trade</li>
            </ul>
            <a href={FK_SIGNUP} className="btn">Start free</a>
          </div>
          <div className="card fam-plan featured">
            <p className="strong">Pro</p>
            <p className="fam-price">${FK_PRICES.month}<small>/month</small></p>
            <p className="cap">or ${FK_PRICES.year}/year, two months free</p>
            <ul className="fam-points">
              <li>Every lead, not just the top {FK_FREE.leads}</li>
              <li>Monday email of new leads</li>
              <li>Phone and email lookup</li>
              <li>Unlimited pipeline and CSV export</li>
            </ul>
            <a href={FK_SIGNUP} className="btn btn-primary">Start free, upgrade anytime</a>
          </div>
        </div>
      </section>
    </Shell>
  );
}

// ---- Payday ------------------------------------------------------------------------------------
// Follows Payday's own site (realhowieb/sales-prospector: payday/src/app/welcome/page.tsx). Keep them in step.

const PAYDAY_FEATURES: [string, string][] = [
  ["Every sale in one place", "Log a close in seconds: customer, what you sold, your commission and when it should pay."],
  ["Know what you're owed", "See every payout still coming and which ones are late, so nothing slips through."],
  ["Hit your number", "Set a monthly goal and Payday tells you how many more closes get you there, at your own average."],
  ["No surprise tax bill", "Paid as a 1099? Payday shows how much of each check to put aside."],
  ["Clawbacks counted", "Cancellations and chargebacks come off your totals, so your numbers stay real."],
  ["Works with FirstKnock", "Mark a lead Won in FirstKnock and it's waiting in Payday to log."],
];
const PAYDAY_SIGNUP = `${ACCOUNTS_ORIGIN}/login/?signup=1&app=payday&next=${encodeURIComponent(`${PAYDAY_ORIGIN}/`)}`;

export function PaydayPage() {
  return (
    <Shell>
      <section className="hero fam-hero stack-sm">
        <div className="fam-card-top">
          <AppIcon app="payday" size={30} />
          <span className="fam-badge">New</span>
        </div>
        <p className="eyebrow">Payday · For door-to-door sales reps</p>
        <h1 className="hero-title">Know exactly what you&apos;ve earned, and what you&apos;re still owed.</h1>
        <p className="hero-text">Payday tracks every commission from close to check, keeps you on pace for your monthly goal, and tells you what to
          save for taxes. Sign in with your HS Finest account.</p>
        <div className="row-actions">
          <a href={PAYDAY_SIGNUP} className="btn btn-primary">Start free</a>
          <a href={`${PAYDAY_ORIGIN}/`} className="btn">Open Payday</a>
        </div>
      </section>

      <section aria-labelledby="pd-what" className="stack-sm">
        <h2 id="pd-what" className="h2">What Payday does</h2>
        <div className="feature-grid">
          {PAYDAY_FEATURES.map(([t, d]) => <div key={t} className="card tile"><p className="strong">{t}</p><p className="body-sm">{d}</p></div>)}
        </div>
      </section>

      <section aria-labelledby="pd-how" className="stack-sm">
        <h2 id="pd-how" className="h2">How it works</h2>
        <ol className="steps">
          <li><b>Log each sale</b> with your commission and when it should pay, or pick it up from a lead you marked Won in FirstKnock.</li>
          <li><b>Mark payouts as they land,</b> and flag clawbacks and cancellations.</li>
          <li><b>Watch your month:</b> earned so far, what you&apos;re on pace for, what&apos;s still owed and what to keep for taxes.</li>
        </ol>
        <p className="cap">Payday is a record-keeping tool, not tax advice. Ask your tax preparer what to set aside.</p>
      </section>
    </Shell>
  );
}

// ---- Crew --------------------------------------------------------------------------------------
// Follows Crew's own site (realhowieb/sales-prospector: crew/src/app/welcome/page.tsx). Keep them in step.

const CREW_FEATURES: [string, string][] = [
  ["A live leaderboard", "Closes, leads worked and leads added for every rep, today, this week or this month."],
  ["Built from real work", "Numbers come straight from FirstKnock and Payday, so nobody types in their stats twice."],
  ["Contests that run themselves", "Pick a goal, dates and a prize. Standings update as reps log their work."],
  ["Territories", "Assign each rep an area so two people don't knock the same street."],
  ["Pay stays private", "Managers see commission totals. Reps see ranks and closes, not each other's pay."],
  ["Invite with one link", "Send your crew a join link. They sign in with their HS Finest account and they're on the board."],
];
const CREW_SIGNUP = `${ACCOUNTS_ORIGIN}/login/?signup=1&app=crew&next=${encodeURIComponent(`${CREW_ORIGIN}/`)}`;

export function CrewPage() {
  return (
    <Shell>
      <section className="hero fam-hero stack-sm">
        <div className="fam-card-top">
          <AppIcon app="crew" size={30} />
          <span className="fam-badge">New</span>
        </div>
        <p className="eyebrow">Crew · For door-to-door sales managers</p>
        <h1 className="hero-title">See who&apos;s knocking, who&apos;s closing, and who needs a hand.</h1>
        <p className="hero-text">Crew puts your whole team on one leaderboard, runs contests for you and keeps territories straight, using the work
          your reps already log in FirstKnock and Payday. Sign in with your HS Finest account.</p>
        <div className="row-actions">
          <a href={CREW_SIGNUP} className="btn btn-primary">Start your team free</a>
          <a href={`${CREW_ORIGIN}/`} className="btn">Open Crew</a>
        </div>
      </section>

      <section aria-labelledby="cw-what" className="stack-sm">
        <h2 id="cw-what" className="h2">What Crew does</h2>
        <div className="feature-grid">
          {CREW_FEATURES.map(([t, d]) => <div key={t} className="card tile"><p className="strong">{t}</p><p className="body-sm">{d}</p></div>)}
        </div>
      </section>

      <section aria-labelledby="cw-how" className="stack-sm">
        <h2 id="cw-how" className="h2">How it works</h2>
        <ol className="steps">
          <li><b>Start a team</b> and send your reps the join link.</li>
          <li><b>Reps keep working as usual</b> in FirstKnock and Payday; their leads, contacts and closes show up on the board.</li>
          <li><b>Run a contest</b> when the team needs a push, and assign territories so nobody doubles up.</li>
        </ol>
        <p className="cap">Joining a team shares a rep&apos;s activity counts with their teammates and commission totals with their manager only.</p>
      </section>
    </Shell>
  );
}

// ---- TollGuard ---------------------------------------------------------------------------------

const TOLLGUARD_FEATURES: [string, string][] = [
  ["Bay Area FasTrak disputes, automatically", "Finds open violations and files \"I'm an account holder\" disputes online for you."],
  ["Other California toll agencies", "The Toll Roads, LA Metro ExpressLanes and more: tracks the contest deadline and writes the contest letter."],
  ["Parking tickets", "San Francisco, Los Angeles and other cities: tracks the 21-day (SF) or posted deadline and writes the letter."],
  ["Rental-car toll charges", "Hertz, Dollar, Thrifty, Avis, Budget, Enterprise, National and Alamo: tracks the charge and writes the dispute."],
  ["Why it keeps happening", "Checks your toll account for the cause (a missing plate, no card on file, no toll tag) and tells you how to fix it."],
  ["One weekly summary", "Re-checks earlier disputes, totals the penalties you've avoided and emails one summary for all your vehicles."],
];

export function TollGuardPage() {
  return (
    <Shell>
      <section className="hero fam-hero stack-sm">
        <div className="fam-card-top">
          <AppIcon app="tollguard" size={30} />
          <span className="fam-badge">Early access</span>
        </div>
        <p className="eyebrow">TollGuard · For drivers and small fleets</p>
        <h1 className="hero-title">Stop tolls and tickets from turning into penalties.</h1>
        <p className="hero-text">TollGuard keeps toll violations, parking tickets and rental-car toll charges from turning into penalties, for one car or a
          whole fleet. It runs on your own computer (Mac, Windows or Linux), and signs in with your HS Finest account.</p>
        <Waitlist product="tollguard" />
      </section>

      <section aria-labelledby="tg-what" className="stack-sm">
        <h2 id="tg-what" className="h2">What TollGuard does</h2>
        <div className="feature-grid">
          {TOLLGUARD_FEATURES.map(([t, d]) => <div key={t} className="card tile"><p className="strong">{t}</p><p className="body-sm">{d}</p></div>)}
        </div>
      </section>

      <section aria-labelledby="tg-how" className="stack-sm">
        <h2 id="tg-how" className="h2">How it works</h2>
        <ol className="steps">
          <li><b>Add your vehicles.</b> Connect a Bay Area FasTrak account, or add notices yourself. Passwords stay in your computer&apos;s password store.</li>
          <li><b>Let it check every week.</b> It files online disputes where it can and writes the letters where an agency only takes mail.</li>
          <li><b>Fix the cause.</b> The weekly summary shows what was filed, what needs you, and why a car keeps getting violations.</li>
        </ol>
        <p className="cap">A dispute is a claim you make to the agency: only use it when it&apos;s true. TollGuard is independent and not affiliated with, endorsed by
          or connected to FasTrak, BATA, MTC, The Toll Roads, LA Metro, SFMTA, LADOT or any rental company.</p>
      </section>
    </Shell>
  );
}

function Waitlist({ product }: { product: "tollguard" }) {
  const [email, setEmail] = useState("");
  const [trap, setTrap] = useState("");
  const [done, setDone] = useState<string | null>(null);
  const act = useAction();
  const submit = (e: FormEvent) => {
    e.preventDefault();
    void act.run(async () => {
      const r = await unwrap(publicApi.POST("/v1/public/waitlist", {
        body: { email: email.trim(), product, surface: product, website: trap || null },
      }));
      setDone(r.message);
      return true;
    });
  };
  return (
    <div className="card stack-sm fam-waitlist">
      <p className="strong">Get TollGuard when it&apos;s available</p>
      {done ? <p className="notice" role="status">{done}</p> : (
        <form className="inline-form" onSubmit={submit}>
          <label className="field grow"><span className="sr-only">Email address</span>
            <input type="email" required autoComplete="email" inputMode="email" placeholder="you@example.com" maxLength={254}
              value={email} onChange={(e) => setEmail(e.target.value)} />
          </label>
          {/* People never see this field; bots fill it in. */}
          <input type="text" name="website" tabIndex={-1} autoComplete="off" aria-hidden="true" className="hp-field"
            value={trap} onChange={(e) => setTrap(e.target.value)} />
          <button type="submit" className="btn btn-primary" disabled={act.busy}>Join the waitlist</button>
        </form>
      )}
      <ErrorLine error={act.error} />
      <p className="cap">One email when it&apos;s ready. No newsletter.</p>
    </div>
  );
}
