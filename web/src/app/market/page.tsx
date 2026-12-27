import type { Metadata } from "next";

import { MarketDayIndexView } from "@/features/MarketDayPage";
import { publicMetadata } from "@/lib/seo";
import { loadMarketDayIndex } from "@/server/publicMarketDay";

export const dynamic = "force-dynamic";

export const metadata: Metadata = publicMetadata("/market", "Daily stock setups and what happened next",
  "Every trading day's stocks flagged by HSF's 6 written, rules-based setups, with each stock's next 5 trading days vs SPY. Losers included.");

export default async function Page() {
  return <MarketDayIndexView index={await loadMarketDayIndex()} />;
}
