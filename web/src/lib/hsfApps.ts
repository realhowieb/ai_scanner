/**
 * The HS Finest apps, for the "Apps" menu in Stock Scanner's top bar.
 *
 * To add a new app: add one entry below (key, name, a few words on what it's for, where it opens, a color, and
 * an icon from AppsMenu's ICONS or a new one there). Everything signs in with the same HS Finest account, so
 * the menu just links to it. The sales apps have the same list in their own AppSwitcher.tsx
 * (sales-prospector repo); add it there too so every app's menu matches.
 */
import { ACCOUNTS_ORIGIN, APP_ORIGIN, CLOSER_ORIGIN, CREW_ORIGIN, FIRSTKNOCK_ORIGIN, MILES_ORIGIN, PAYDAY_ORIGIN } from "@/lib/siteHosts";

export type HsfAppKey = "scanner" | "firstknock" | "closer" | "crew" | "payday" | "miles";

export type HsfApp = { key: HsfAppKey; name: string; what: string; href: string; color: string };

export const HSF_APPS: HsfApp[] = [
  { key: "scanner", name: "Stock Scanner", what: "Daily stock scans", href: `${APP_ORIGIN}/today`, color: "#0e7a5a" },
  { key: "firstknock", name: "FirstKnock", what: "Leads, bookings & referrals", href: `${FIRSTKNOCK_ORIGIN}/today/`, color: "#d4572a" },
  { key: "closer", name: "Closer", what: "Quotes signed on screen", href: `${CLOSER_ORIGIN}/`, color: "#0b7f8f" },
  { key: "crew", name: "Crew", what: "Team leaderboards", href: `${CREW_ORIGIN}/`, color: "#2f5bd3" },
  { key: "payday", name: "Payday", what: "Your commissions", href: `${PAYDAY_ORIGIN}/`, color: "#1f8a57" },
  { key: "miles", name: "Miles", what: "Miles, expenses & tolls", href: `${MILES_ORIGIN}/`, color: "#c27c0e" },
];

export const HSF_ACCOUNT_URL = `${ACCOUNTS_ORIGIN}/`;
