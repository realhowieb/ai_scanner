import { clientAddress } from "@/server/clientAddress";

// hsfinest.com's instant demo and sales chat. The page stays same-origin (see next.config.ts's CSP);
// this server passes the request to the FirstKnock API's public demo routes, with the visitor's
// address so the API's per-visitor limits apply to each visitor, not to this server.
export const dynamic = "force-dynamic";

const ACTIONS: Record<string, string> = { demo: "/v1/public/demo", chat: "/v1/public/sales-chat" };
const MAX_BODY = 40_000;

export function firstKnockApi(): string {
  return (process.env.FIRSTKNOCK_API_URL || "https://firstknock-api-1weh.onrender.com").trim().replace(/\/$/, "");
}

type Ctx = { params: Promise<{ action: string }> };

const json = (body: unknown, status: number) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json", "cache-control": "no-store" } });

export async function POST(req: Request, ctx: Ctx): Promise<Response> {
  const path = ACTIONS[(await ctx.params).action];
  if (!path) return json({ detail: "Not found." }, 404);
  const body = await req.text();
  if (body.length > MAX_BODY) return json({ detail: "That's too long." }, 413);
  const headers: Record<string, string> = { "content-type": "application/json" };
  const ip = clientAddress(req);
  if (ip) headers["x-forwarded-for"] = ip;
  try {
    const res = await fetch(`${firstKnockApi()}${path}`, {
      method: "POST", body, headers, cache: "no-store", redirect: "manual", signal: AbortSignal.timeout(60_000),
    });
    return new Response(await res.text(), { status: res.status, headers: { "content-type": "application/json", "cache-control": "no-store" } });
  } catch {
    return json({ detail: "The demo couldn't be reached just now. Try again in a minute." }, 502);
  }
}
