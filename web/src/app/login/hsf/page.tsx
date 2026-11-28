import type { Metadata } from "next";
import { Suspense } from "react";

import { termsPublished } from "@/server/legalStatus";

import { HsfCallback } from "./HsfCallback";

export const metadata: Metadata = { title: "Sign in with HS Finest", robots: { index: false } };

export const dynamic = "force-dynamic";

export default async function HsfCallbackPage() {
  const terms = await termsPublished();
  return (
    <main className="center">
      <Suspense>
        <HsfCallback terms={terms} />
      </Suspense>
    </main>
  );
}
