"use client";

// hsfinest.com: the front door for the HS Finest family of apps (Stock Scanner, FirstKnock,
// TollGuard) and the shared HS Finest account. Stock Scanner's own landing page is at
// /stock-scanner; TollGuard's (with its waitlist) at /tollguard.
import Link from "@/components/Link";
import { useState } from "react";
import type { FormEvent, ReactNode } from "react";

import { publicApi, unwrap } from "@/api/client";
import { ErrorLine } from "@/components/ui";
import { LegalLinks } from "@/components/LegalLinks";
import { useAction } from "@/hooks/useAction";
import { MUSIC_ORIGIN } from "@/lib/siteHosts";

export const ACCOUNTS_ORIGIN = "https://accounts.hsfinest.com";
export const FIRSTKNOCK_URL = "https://firstknock.hsfinest.com/welcome/";
const SIGNUP_URL = `${ACCOUNTS_ORIGIN}/login/?signup=1`;

export const FAMILY_HEADLINE = "Practical tools for people who work for their money.";
export const FAMILY_SUB = "Three apps, one account. Find the trade, work the territory, and stop tolls and tickets from turning into penalties.";

type AppKey = "scanner" | "firstknock" | "tollguard";

export function AppIcon({ app, size = 26 }: { app: AppKey; size?: number }) {
  const path = {
    scanner: <><path d="M3 17l6-6 4 4 8-8" /><path d="M15 7h6v6" /></>,
    firstknock: <><path d="M3 21h18" /><path d="M6 21V4a1 1 0 0 1 1-1h10a1 1 0 0 1 1 1v17" /><path d="M14 12h.01" /></>,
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
    pitch: "Find new business customers in any area, scored for how winnable they are, and keep every prospect in your own pipeline.",
    points: ["Live business leads by area and category", "A private pipeline for your prospects", "A marketplace that matches reps with companies"],
    href: FIRSTKNOCK_URL, cta: "Learn more about FirstKnock" },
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
      <p className="cap"><b>HS Finest</b> · <Link href="/stock-scanner">Stock Scanner</Link> · <a href={FIRSTKNOCK_URL}>FirstKnock</a> · <Link href="/tollguard">TollGuard</Link> · <a href={`${ACCOUNTS_ORIGIN}/`}>Your HS Finest account</a></p>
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
          <p className="body-sm">Sign in once with HS Finest and use Stock Scanner, FirstKnock and TollGuard. See your apps, change your password and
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
