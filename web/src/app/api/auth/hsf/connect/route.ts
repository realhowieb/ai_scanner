import { finishHsfConnect } from "@/server/hsfSso";
import { upstreamFor } from "@/server/upstream";

export const dynamic = "force-dynamic";

export function POST(req: Request): Promise<Response> {
  return finishHsfConnect(req, upstreamFor(req));
}
