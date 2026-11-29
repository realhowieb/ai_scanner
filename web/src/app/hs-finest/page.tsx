import type { Metadata } from "next";

import { JsonLd } from "@/components/JsonLd";
import { AppHub } from "@/features/AppHub";
import { publicMetadata } from "@/lib/seo";
import { organizationSchema, webSiteSchema } from "@/lib/schema";

// The hsfinest.com home page. The proxy serves it at "/" on www.hsfinest.com and hsfinest.com
// (app.hsfinest.com's "/" stays Stock Scanner's landing page), so its canonical URL is "/".
export const metadata: Metadata = publicMetadata("/", "HS Finest Apps",
  "Explore Stock Scanner for market research, FirstKnock for lead discovery, Payday for commissions, Crew for sales teams, and TollGuard for tolls and tickets.");

export default function FamilyHomePage() {
  return (
    <>
      <JsonLd data={[organizationSchema(), webSiteSchema()]} />
      <AppHub />
    </>
  );
}
