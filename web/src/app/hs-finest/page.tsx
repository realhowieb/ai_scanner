import type { Metadata } from "next";

import { JsonLd } from "@/components/JsonLd";
import { AppHub } from "@/features/AppHub";
import { publicMetadata } from "@/lib/seo";
import { organizationSchema, webSiteSchema } from "@/lib/schema";

// The hsfinest.com home page. The proxy serves it at "/" on www.hsfinest.com and hsfinest.com
// (app.hsfinest.com's "/" stays Stock Scanner's landing page), so its canonical URL is "/".
export const metadata: Metadata = publicMetadata("/", "HS Finest Apps",
  "Explore Stock Scanner for market research, and for sales reps: FirstKnock for leads, bookings and referrals, Closer for signed quotes, Crew for teams, Payday for commissions, and Miles for mileage, expenses and tolls.");

export default function FamilyHomePage() {
  return (
    <>
      <JsonLd data={[organizationSchema(), webSiteSchema()]} />
      <AppHub />
    </>
  );
}
