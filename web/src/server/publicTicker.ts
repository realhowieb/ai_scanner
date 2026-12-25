// Public ticker pages (/ticker/{T}) and their index, fetched on the web server.
import "server-only";

import { headers } from "next/headers";

import type { Schemas } from "@/api/client";

import { withClientAddress } from "./clientAddress";
import { SHARE_TICKER_RE } from "./publicStock";
import { upstream } from "./upstream";

export type TickerPage = Schemas["PublicTickerPage"];
export type TickerIndex = Schemas["PublicTickerIndex"];

export type TickerLoad = { page: TickerPage | null; missing: boolean };

async function caller() {
  try {
    return withClientAddress(new Request("http://ticker.local", { headers: await headers() }), upstream);
  } catch {
    return upstream; // outside a request (build, sitemap): the server's own address
  }
}

/** missing=true for an unknown ticker (404); page=null with missing=false when the API can't answer. */
export async function loadTickerPage(raw: string): Promise<TickerLoad> {
  let ticker = "";
  try {
    ticker = decodeURIComponent(raw || "").trim().toUpperCase();
  } catch {
    return { page: null, missing: true };
  }
  if (!SHARE_TICKER_RE.test(ticker)) return { page: null, missing: true };
  try {
    const res = await (await caller())(`/v1/public/tickers/${encodeURIComponent(ticker)}`, { method: "GET", headers: { accept: "application/json" } });
    if (res.status === 404) return { page: null, missing: true };
    if (!res.ok) return { page: null, missing: false };
    return { page: (await res.json()) as TickerPage, missing: false };
  } catch {
    return { page: null, missing: false };
  }
}

/** null when the API can't answer (the index page says so; the sitemap leaves tickers out). */
export async function loadTickerIndex(): Promise<TickerIndex | null> {
  try {
    const res = await (await caller())("/v1/public/tickers", { method: "GET", headers: { accept: "application/json" } });
    return res.ok ? ((await res.json()) as TickerIndex) : null;
  } catch {
    return null;
  }
}
