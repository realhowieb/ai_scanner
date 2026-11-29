import type { Metadata } from "next";

import { JsonLd } from "@/components/JsonLd";
import { Landing } from "@/features/Landing";
import { publicMetadata } from "@/lib/seo";
import { softwareApplicationSchema } from "@/lib/schema";

// Stock Scanner's landing page on hsfinest.com (it used to be hsfinest.com itself). The same page
// is app.hsfinest.com's "/" for signed-out visitors, which points search engines here.
const SCANNER_TITLE = "HSF AI: Find Market Opportunities with AI-Powered Intelligence";
const SCANNER_DESCRIPTION = "Discover momentum, analyze technical signals and monitor market activity. HSF AI scans thousands of U.S. stocks and explains the evidence behind every setup. Free Starter plan.";

export const metadata: Metadata = publicMetadata("/stock-scanner", SCANNER_TITLE, SCANNER_DESCRIPTION);

export default function StockScannerPage() {
  return (
    <>
      <JsonLd data={[softwareApplicationSchema(
        "Stock-market research platform: scheduled scans of thousands of U.S. stocks, ranked by the 0-100 HSF Score, with the technical evidence behind every setup. Free Starter plan.")]} />
      <Landing />
    </>
  );
}
