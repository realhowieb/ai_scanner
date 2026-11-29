import { AppIcon } from "@/components/AppIcon";
import Link from "@/components/Link";
import { ACCOUNTS_ORIGIN, APP_ORIGIN, CREW_ORIGIN, FIRSTKNOCK_ORIGIN, MUSIC_ORIGIN, PAYDAY_ORIGIN } from "@/lib/siteHosts";

import styles from "./AppHub.module.css";

const apps = [
  {
    id: "scanner",
    name: "Stock Scanner",
    category: "Market research",
    description: "Find ranked stock setups, review the signals behind them, and follow your picks with watchlists and alerts.",
    href: APP_ORIGIN,
    action: "Open Stock Scanner",
    details: "/stock-scanner",
  },
  {
    id: "firstknock",
    name: "FirstKnock",
    category: "Lead discovery",
    description: "Find businesses that are opening, moving or building out, and turn them into your next sales leads.",
    href: FIRSTKNOCK_ORIGIN,
    action: "Open FirstKnock",
    details: "/firstknock",
  },
  {
    id: "payday",
    name: "Payday",
    category: "Commission tracking",
    description: "See what you’ve earned, what’s still owed and when each commission should land.",
    href: PAYDAY_ORIGIN,
    action: "Open Payday",
    details: "/payday",
  },
  {
    id: "crew",
    name: "Crew",
    category: "Sales team management",
    description: "Manage territories, run contests and see how your team is doing on one live leaderboard.",
    href: CREW_ORIGIN,
    action: "Open Crew",
    details: "/crew",
  },
  {
    id: "tollguard",
    name: "TollGuard",
    category: "Desktop app",
    description: "Track toll notices, parking tickets and rental-car charges before deadlines turn them into penalties.",
    href: "/tollguard",
    action: "Join the waitlist",
    details: null,
  },
] as const;

export function AppHub() {
  return (
    <div className={styles.hub}>
      <a className="skip" href="#main">Skip to content</a>
      <header className={styles.header}>
        <div className={styles.wrap}>
          <Link className={styles.brand} href="/"><span aria-hidden="true">HSF</span> HS Finest</Link>
          <nav className={styles.nav} aria-label="Main navigation">
            <a href="#apps">Apps</a>
            <a className={styles.outlineButton} href={ACCOUNTS_ORIGIN}>Sign in</a>
          </nav>
        </div>
      </header>

      <main id="main" className={styles.wrap}>
        <section className={styles.hero} aria-labelledby="hub-title">
          <div className={styles.intro}>
            <h1 id="hub-title">Tools for the<br /> work you do<span>.</span></h1>
            <p>Research stock setups, find sales leads, track commissions, manage your team and stay ahead of toll deadlines.</p>
            <a className={styles.primaryButton} href="#apps">Explore the apps</a>
          </div>

          <div className={styles.diagram} aria-hidden="true">
            <div className={styles.diagramGrid}>
              {apps.map((app) => (
                <div className={styles.node} key={app.id}>
                  <AppIcon app={app.id} size={30} />
                </div>
              ))}
            </div>
            <div className={styles.diagramMark}>HSF</div>
          </div>
        </section>

        <section className={styles.directory} id="apps" aria-labelledby="apps-title">
          <h2 id="apps-title">Apps</h2>
          <ul className={styles.cards}>
            {apps.map((app) => (
              <li key={app.id} className={styles.card}>
                <div className={styles.cardTop}>
                  <AppIcon app={app.id} />
                  {app.id === "tollguard" && <span className={styles.status}>Early access</span>}
                </div>
                <p className={styles.category}>{app.category}</p>
                <h3>{app.name}</h3>
                <p className={styles.description}>{app.description}</p>
                <div className={styles.actions}>
                  {app.id === "tollguard"
                    ? <Link className={styles.outlineButton} href={app.href} aria-label="Join the TollGuard waitlist">{app.action}</Link>
                    : <a className={styles.outlineButton} href={app.href}>{app.action}</a>}
                  {app.details && <Link className={styles.details} href={app.details} aria-label={`About ${app.name}`}>Details</Link>}
                </div>
              </li>
            ))}
          </ul>
        </section>

        <section className={styles.account} aria-labelledby="account-title">
          <div>
            <h2 id="account-title">Your HS Finest account</h2>
            <p>Create an account to get started, or sign in to manage your connected apps.</p>
          </div>
          <a className={styles.outlineButton} href={`${ACCOUNTS_ORIGIN}/login/?signup=1`}>Create an account</a>
        </section>
      </main>

      <footer className={styles.footer}>
        <div className={styles.wrap}>
          <Link className={styles.brand} href="/"><span aria-hidden="true">HSF</span> HS Finest</Link>
          <nav aria-label="Other HS Finest sites and legal information">
            <a href={MUSIC_ORIGIN}>Music &amp; Shop</a>
            <Link href="/terms">Terms</Link>
            <Link href="/privacy">Privacy</Link>
          </nav>
        </div>
      </footer>
    </div>
  );
}
