import type { Metadata } from "next";

import { CloserPage } from "@/features/FamilyHome";
import { publicMetadata } from "@/lib/seo";

export const metadata: Metadata = publicMetadata("/closer", "Closer: Quotes Signed On Screen for Door-to-Door Reps",
  "Write the quote at the table, get it signed on your phone, and record the deposit. Signed quotes are marked Won in FirstKnock and logged in Payday. Start free.");

export default function Page() {
  return <CloserPage />;
}
