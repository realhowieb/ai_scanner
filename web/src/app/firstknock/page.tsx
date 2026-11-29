import type { Metadata } from "next";

import { FirstKnockPage } from "@/features/FamilyHome";
import { publicMetadata } from "@/lib/seo";

export const metadata: Metadata = publicMetadata("/firstknock", "FirstKnock: Be the First to Knock on New Businesses",
  "FirstKnock finds businesses that are opening, moving or building out, from permits, liquor licenses, local news and the map, and ranks them for what you sell. Start free.");

export default function FirstKnock() {
  return <FirstKnockPage />;
}
