import type { Metadata } from "next";

import { MilesPage } from "@/features/FamilyHome";
import { publicMetadata } from "@/lib/seo";

export const metadata: Metadata = publicMetadata("/miles", "Miles: Mileage, Expenses and Tolls for Sales Reps",
  "Log business miles, receipts and tolls with pay-by reminders, and see what they take off your tax bill. Start free.");

export default function Page() {
  return <MilesPage />;
}
