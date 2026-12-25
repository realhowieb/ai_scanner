import type { Metadata } from "next";

import { TickerIndexView } from "@/features/TickerPage";
import { publicMetadata } from "@/lib/seo";
import { loadTickerIndex } from "@/server/publicTicker";

export const dynamic = "force-dynamic";

export const metadata: Metadata = publicMetadata("/ticker", "Stocks and their setup history",
  "Every stock that has matched one of HSF's 6 written, rules-based setups, sorted by sector, with the rules checked and what happened next. Losers included.");

export default async function Page() {
  return <TickerIndexView index={await loadTickerIndex()} />;
}
