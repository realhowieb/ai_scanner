"use client";

import type { CaptureResult, PostHog } from "posthog-js";
import { posthogHost } from "./posthogConfig";

export const USAGE_PREFERENCE_EVENT = "hsf-usage-preference";
const PREFERENCE = "hsf-usage-disabled";
const EVENTS = new Set(["page_viewed", "scanner_viewed", "stock_viewed", "watchlist_created", "watchlist_stock_added", "watchlist_deleted", "watchlist_stock_removed", "alert_created", "alert_enabled_changed", "alert_deleted", "custom_scan_started", "journal_trade_logged", "journal_trade_closed", "checkout_started", "signup_completed", "getting_started_step_opened", "getting_started_dismissed", "feedback_sent", "stock_shared", "webull_opened", "checkout_completed", "ask_hsf_asked", "quick_setup_completed", "scheduled_scan_saved", "founding_checkout_started", "sales_demo_run", "sales_chat_asked", "sales_demo_signup"]);
export type UsageEvent = "page_viewed" | "scanner_viewed" | "stock_viewed" | "watchlist_created" | "watchlist_stock_added" | "watchlist_deleted" | "watchlist_stock_removed" | "alert_created" | "alert_enabled_changed" | "alert_deleted" | "custom_scan_started" | "journal_trade_logged" | "journal_trade_closed" | "checkout_started" | "signup_completed" | "getting_started_step_opened" | "getting_started_dismissed" | "feedback_sent" | "stock_shared" | "webull_opened" | "checkout_completed" | "ask_hsf_asked" | "quick_setup_completed" | "scheduled_scan_saved" | "founding_checkout_started" | "sales_demo_run" | "sales_chat_asked" | "sales_demo_signup";
type UsageProperties = {
  route?: string;
  kind?: "price" | "technical" | "hsf" | "scan";
  enabled?: boolean;
  plan?: "pro" | "premium";
  interval?: "month" | "year";
  universe?: "sp500" | "nasdaq" | "combo" | "us_market" | "watchlist" | "ticker" | "earnings";
  session?: "regular" | "premarket" | "afterhours";
  step?: "watchlist" | "alert" | "delivery" | "guide";
  done?: number;
  method?: "native" | "copy";
  trade?: SalesTrade; // hsfinest.com's sales demo: what the visitor sells (never the city they typed)
  audience?: "rep" | "team";
};
const SALES_TRADES = ["security", "solar", "hvac", "cleaning", "it", "pos", "insurance", "furniture"] as const;
type SalesTrade = (typeof SALES_TRADES)[number];
const ROUTES = new Set(["/", "/demo", "/methodology", "/pricing", "/signup", "/today", "/brief", "/scanner", "/scanner/custom", "/scanner/history", "/compare", "/watchlists", "/alerts", "/track-record", "/day-trader", "/journal", "/ask", "/paper-trading", "/account", "/share/:ticker", "/how-hsf-works", "/weekly", "/weekly/:week", "/founding-100", "/founders", "/account/founder"]);
let sdk: PostHog | null = null;
let clientPromise: Promise<PostHog | null> | null = null;
let identityGeneration = 0;

export function analyticsConfigured(): boolean {
  return !!process.env.NEXT_PUBLIC_POSTHOG_KEY?.trim();
}

/** Route templates only: no tickers, account identifiers, query strings or tokens. */
export function usageRoute(pathname: string): string | null {
  const path = pathname.split(/[?#]/, 1)[0]!;
  if (/^\/stocks\/[^/]+$/.test(path)) return "/stocks/:ticker";
  if (/^\/share\/[^/]+$/.test(path)) return "/share/:ticker";
  if (/^\/weekly\/[^/]+$/.test(path)) return "/weekly/:week";
  return ROUTES.has(path) ? path : null;
}

export function usageAllowed(): boolean {
  if (typeof window === "undefined" || !analyticsConfigured()) return false;
  if (navigator.doNotTrack === "1" || (navigator as Navigator & { globalPrivacyControl?: boolean }).globalPrivacyControl) return false;
  try { return localStorage.getItem(PREFERENCE) !== "1"; } catch { return false; }
}

/** Final outbound allowlist also strips SDK-added URLs, referrers and person properties. */
export function sanitizeUsage(event: CaptureResult | null): CaptureResult | null {
  if (!event || !EVENTS.has(event.event)) return null;
  const safe: Record<string, unknown> = {};
  for (const key of ["distinct_id", "$device_id", "$session_id", "$window_id", "$insert_id", "$lib", "$lib_version", "token"]) {
    const value = event.properties[key];
    if (typeof value === "string") safe[key] = value;
  }
  const route = event.properties.route;
  if (typeof route === "string") {
    const normalized = usageRoute(route);
    if (normalized) safe.route = normalized;
  }
  const kind = event.properties.kind;
  if (typeof kind === "string" && ["price", "technical", "hsf", "scan"].includes(kind)) safe.kind = kind;
  if (typeof event.properties.enabled === "boolean") safe.enabled = event.properties.enabled;
  const plan = event.properties.plan;
  if (plan === "pro" || plan === "premium") safe.plan = plan;
  const interval = event.properties.interval;
  if (interval === "month" || interval === "year") safe.interval = interval;
  const universe = event.properties.universe;
  if (typeof universe === "string" && ["sp500", "nasdaq", "combo", "us_market", "watchlist", "ticker", "earnings"].includes(universe)) safe.universe = universe;
  const session = event.properties.session;
  if (typeof session === "string" && ["regular", "premarket", "afterhours"].includes(session)) safe.session = session;
  const step = event.properties.step;
  if (typeof step === "string" && ["watchlist", "alert", "delivery", "guide"].includes(step)) safe.step = step;
  const done = event.properties.done;
  if (typeof done === "number" && Number.isInteger(done) && done >= 0 && done <= 10) safe.done = done;
  const method = event.properties.method;
  if (method === "native" || method === "copy") safe.method = method;
  const trade = event.properties.trade;
  if (typeof trade === "string" && (SALES_TRADES as readonly string[]).includes(trade)) safe.trade = trade;
  const audience = event.properties.audience;
  if (audience === "rep" || audience === "team") safe.audience = audience;
  safe.$process_person_profile = false;
  return { uuid: event.uuid, event: event.event, properties: safe, ...(event.timestamp ? { timestamp: event.timestamp } : {}) };
}

export function initializeUsageAnalytics(): Promise<PostHog | null> {
  if (!usageAllowed()) return Promise.resolve(null);
  // Retain the shared promise after successful initialization too: clearing it
  // in a settlement callback opens another window for newer actions to overtake
  // older ones. Only failed initialization is cleared so a later action can retry.
  if (clientPromise) return clientPromise;
  const initGeneration = identityGeneration;
  clientPromise = import("posthog-js").then(({ default: posthog }) => {
    if (!usageAllowed()) return null;
    posthog.init(process.env.NEXT_PUBLIC_POSTHOG_KEY!, {
      api_host: posthogHost(process.env.NEXT_PUBLIC_POSTHOG_HOST),
      persistence: "localStorage", cross_subdomain_cookie: false,
      autocapture: false, capture_pageview: false, capture_pageleave: false,
      capture_dead_clicks: false, capture_heatmaps: false, capture_performance: false,
      capture_exceptions: false, disable_session_recording: true,
      disable_surveys: true, disable_product_tours: true, disable_web_experiments: true,
      disable_external_dependency_loading: true, advanced_disable_flags: true,
      person_profiles: "never", respect_dnt: true,
      save_referrer: false, save_campaign_params: false,
      before_send: (event) => usageAllowed() ? sanitizeUsage(event) : null,
    });
    if (initGeneration !== identityGeneration) posthog.reset(true);
    sdk = posthog;
    return sdk;
  }).catch(() => null).finally(() => { if (!sdk) clientPromise = null; });
  return clientPromise;
}

/** Best effort: analytics must never delay or reject a successful product action. */
export function captureUsage(event: UsageEvent, properties: UsageProperties = {}): void {
  if (!usageAllowed()) return;
  const generation = identityGeneration;
  void initializeUsageAnalytics().then((ph) => {
    if (ph && usageAllowed() && generation === identityGeneration) ph.capture(event, properties, (event === "signup_completed" || event === "checkout_started" || event === "founding_checkout_started") ? { send_instantly: true } : undefined);
  }).catch(() => undefined);
}

export function setUsageEnabled(enabled: boolean): void {
  try {
    localStorage.setItem(PREFERENCE, enabled ? "0" : "1");
    if (!enabled) { identityGeneration++; sdk?.opt_out_capturing(); sdk?.reset(true); }
    else sdk?.opt_in_capturing({ captureEventName: false });
    window.dispatchEvent(new Event(USAGE_PREFERENCE_EVENT));
  } catch { /* Blocked storage or analytics never blocks the app. */ }
}

/** Called before sign-out, so an anonymous browser identity isn't shared across accounts. */
export function resetUsageIdentity(): void {
  identityGeneration++;
  try { sdk?.reset(true); } catch { /* Best effort. */ }
}
