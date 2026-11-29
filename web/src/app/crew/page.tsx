import type { Metadata } from "next";

import { CrewPage } from "@/features/FamilyHome";
import { publicMetadata } from "@/lib/seo";

export const metadata: Metadata = publicMetadata("/crew", "Crew: Leaderboards and Contests for Door-to-Door Sales Teams",
  "Crew puts your door-to-door sales team on one live leaderboard, runs contests and keeps territories straight, using the work reps already log in FirstKnock and Payday. Start free.");

export default function Crew() {
  return <CrewPage />;
}
