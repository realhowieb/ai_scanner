import type { Metadata } from "next";

import { PublicTrackRecordView } from "@/features/PublicTrackRecord";
import { publicMetadata } from "@/lib/seo";
import { loadPublicRecord, loadPublicSetups } from "@/server/publicRecord";

export const dynamic = "force-dynamic";

export const metadata: Metadata = publicMetadata("/results", "HSF track record: every top pick vs the S&P 500",
  "Every day's top HSF setups, saved when the scan ran, and how each did over the next 5 trading days against the S&P 500. Losers included, updated daily.");

export default async function Page() {
  const [record, setups] = await Promise.all([loadPublicRecord(), loadPublicSetups()]);
  return <PublicTrackRecordView record={record} setups={setups} />;
}
