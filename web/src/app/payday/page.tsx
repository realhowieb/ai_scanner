import type { Metadata } from "next";

import { PaydayPage } from "@/features/FamilyHome";
import { publicMetadata } from "@/lib/seo";

export const metadata: Metadata = publicMetadata("/payday", "Payday: Commission Tracking for Door-to-Door Sales Reps",
  "Payday tracks every commission from close to check: what you've earned, what you're still owed, your monthly goal and what to set aside for taxes. Start free.");

export default function Payday() {
  return <PaydayPage />;
}
