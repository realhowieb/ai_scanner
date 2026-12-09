// @vitest-environment node
import { afterEach, expect, it, vi } from "vitest";

import { POST } from "@/app/api/sales-demo/[action]/route";

afterEach(() => { vi.unstubAllGlobals(); vi.unstubAllEnvs(); });
const ctx = (action: string) => ({ params: Promise.resolve({ action }) });

it("passes the demo search to the FirstKnock API with the visitor's address", async () => {
  vi.stubEnv("FIRSTKNOCK_API_URL", "https://fk.example.test/");
  const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify({ count: 3 }), { status: 200 }));
  vi.stubGlobal("fetch", fetchMock);
  const req = new Request("https://www.hsfinest.com/api/sales-demo/demo", {
    method: "POST", body: JSON.stringify({ trade: "pos", area: "Palo Alto, CA" }),
    headers: { "x-forwarded-for": "6.6.6.6, 203.0.113.9" },
  });
  const res = await POST(req, ctx("demo"));
  expect(res.status).toBe(200);
  expect(await res.json()).toEqual({ count: 3 });
  const [url, init] = fetchMock.mock.calls[0]!;
  expect(url).toBe("https://fk.example.test/v1/public/demo");
  expect(init.headers["x-forwarded-for"]).toBe("203.0.113.9"); // Render's real client address, not the forged first entry
  expect(JSON.parse(init.body)).toEqual({ trade: "pos", area: "Palo Alto, CA" });
});

it("keeps the API's error and status, and only allows the two actions", async () => {
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify({ detail: "slow down" }), { status: 429 })));
  const res = await POST(new Request("https://x.test/api/sales-demo/chat", { method: "POST", body: "{}" }), ctx("chat"));
  expect((await res.json()).detail).toBe("slow down");
  expect(res.status).toBe(429);
  expect((await POST(new Request("https://x.test/", { method: "POST", body: "{}" }), ctx("admin"))).status).toBe(404);
  vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new Error("down")));
  expect((await POST(new Request("https://x.test/", { method: "POST", body: "{}" }), ctx("demo"))).status).toBe(502);
});
