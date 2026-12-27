import type { MetadataRoute } from "next";

import { PUBLIC_PAGES, siteOrigin } from "@/lib/seo";
import { loadRecapIndex } from "@/server/publicRecap";
import { loadMarketDayIndex } from "@/server/publicMarketDay";
import { loadTickerIndex } from "@/server/publicTicker";

export const dynamic = "force-dynamic";

export default async function sitemap(): Promise<MetadataRoute.Sitemap> {
  const origin = siteOrigin();
  const pages: MetadataRoute.Sitemap = PUBLIC_PAGES.map((path) => ({
    url: `${origin}${path === "/" ? "" : path}`,
    changeFrequency: path === "/" || path === "/weekly" || path === "/results" ? "daily" : "weekly",
    priority: path === "/" ? 1 : 0.6,
  }));
  const [{ weeks }, tickers, days] = await Promise.all([loadRecapIndex(), loadTickerIndex(), loadMarketDayIndex()]);
  return [
    ...pages,
    ...weeks.map((w) => ({ url: `${origin}/weekly/${w.week}`, changeFrequency: "yearly" as const, priority: 0.4 })),
    // Ticker pages with setup history or a row in the latest scan (the API's index); others stay noindex.
    ...(tickers?.tickers ?? []).map((t) => ({ url: `${origin}/ticker/${t.ticker}`, changeFrequency: "daily" as const, priority: 0.5 })),
    // One page per finished trading day with setup picks; its 5-day results fill in over the next week.
    ...(days?.days ?? []).map((d) => ({ url: `${origin}/market/${d.day}`, changeFrequency: "weekly" as const, priority: 0.4 })),
  ];
}
