// Public daily market pages (/market/{YYYY-MM-DD}) and their index, fetched on the web server.
import "server-only";

import { headers } from "next/headers";

import type { Schemas } from "@/api/client";

import { withClientAddress } from "./clientAddress";
import { upstream } from "./upstream";

export type MarketDay = Schemas["PublicMarketDay"];
export type MarketDayIndex = Schemas["PublicMarketDayIndex"];
export const DAY_RE = /^\d{4}-\d{2}-\d{2}$/;

export type MarketDayLoad = { page: MarketDay | null; missing: boolean };

async function caller() {
  try {
    return withClientAddress(new Request("http://market.local", { headers: await headers() }), upstream);
  } catch {
    return upstream; // outside a request (build, sitemap): the server's own address
  }
}

/** missing=true for a malformed, unpublished or empty day (404); page=null with missing=false when the API can't answer. */
export async function loadMarketDay(raw: string): Promise<MarketDayLoad> {
  const day = (raw || "").trim();
  if (!DAY_RE.test(day)) return { page: null, missing: true };
  try {
    const res = await (await caller())(`/v1/public/market-days/${day}`, { method: "GET", headers: { accept: "application/json" } });
    if (res.status === 404 || res.status === 422) return { page: null, missing: true };
    if (!res.ok) return { page: null, missing: false };
    return { page: (await res.json()) as MarketDay, missing: false };
  } catch {
    return { page: null, missing: false };
  }
}

/** null when the API can't answer (the index page says so; the sitemap leaves days out). */
export async function loadMarketDayIndex(): Promise<MarketDayIndex | null> {
  try {
    const res = await (await caller())("/v1/public/market-days", { method: "GET", headers: { accept: "application/json" } });
    return res.ok ? ((await res.json()) as MarketDayIndex) : null;
  } catch {
    return null;
  }
}
