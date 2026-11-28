import { hsfCallbackRedirect } from "@/server/hsfSso";

export const dynamic = "force-dynamic";

export function GET(req: Request): Response {
  return hsfCallbackRedirect(req);
}
