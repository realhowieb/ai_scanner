import { finishHsfSignup } from "@/server/hsfSso";
import { upstreamFor } from "@/server/upstream";

export const dynamic = "force-dynamic";

export function POST(req: Request): Promise<Response> {
  return finishHsfSignup(req, upstreamFor(req));
}
