import type { Metadata } from "next";

import { JsonLd } from "@/components/JsonLd";
import { FAMILY_SUB, FamilyHome } from "@/features/FamilyHome";
import { publicMetadata } from "@/lib/seo";
import { organizationSchema, webSiteSchema } from "@/lib/schema";

// The hsfinest.com home page. The proxy serves it at "/" on www.hsfinest.com and hsfinest.com
// (app.hsfinest.com's "/" stays Stock Scanner's landing page), so its canonical URL is "/".
export const metadata: Metadata = publicMetadata("/", "HS Finest: Stock Scanner, FirstKnock, Payday, Crew and TollGuard", FAMILY_SUB);

export default function FamilyHomePage() {
  return (
    <>
      <JsonLd data={[organizationSchema(), webSiteSchema()]} />
      <FamilyHome />
    </>
  );
}
