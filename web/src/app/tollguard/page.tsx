import type { Metadata } from "next";

import { TollGuardPage } from "@/features/FamilyHome";
import { publicMetadata } from "@/lib/seo";

export const metadata: Metadata = publicMetadata("/tollguard", "TollGuard: Stop Tolls and Tickets From Turning Into Penalties",
  "TollGuard keeps toll violations, parking tickets and rental-car toll charges from turning into penalties, for one car or a whole fleet. Join the waitlist.");

export default function TollGuard() {
  return <TollGuardPage />;
}
