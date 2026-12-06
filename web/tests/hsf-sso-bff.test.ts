// @vitest-environment node
import { createHash } from "node:crypto";
import { describe, expect, it } from "vitest";

import { NOT_INVITED } from "@/server/auth";
import type { Upstream } from "@/server/bff";
import { REFRESH_COOKIE } from "@/server/cookies";
import { HSF_CONNECT_COOKIE, HSF_STATE_COOKIE, HSF_TICKET_COOKIE, finishHsfConnect, finishHsfSignIn, finishHsfSignup, hsfCallbackRedirect, hsfConfig, startHsfSignIn } from "@/server/hsfSso";
import { hsfStartHref } from "@/lib/nextPath";

import { jsonResponse, jwt, setCookies } from "./helpers";

const HOST = "app.example.test";
const CFG = { supabaseUrl: "https://proj.supabase.co", clientId: "scanner-client", redirectUri: `https://${HOST}/login/hsf` };

function post(path: string, body: unknown, { cookies = {}, origin = `https://${HOST}` }: { cookies?: Record<string, string>; origin?: string } = {}): Request {
  const headers: Record<string, string> = { host: HOST, origin, "content-type": "application/json" };
  const jar = Object.entries(cookies).map(([k, v]) => `${k}=${v}`).join("; ");
  if (jar) headers.cookie = jar;
  return new Request(`https://${HOST}${path}`, { method: "POST", headers, body: JSON.stringify(body) });
}

type Call = { path: string; body: Record<string, unknown> };
function fakeUpstream(handler: (c: Call) => Response) {
  const calls: Call[] = [];
  const up: Upstream = async (path, init) => {
    const c = { path, body: JSON.parse((init.body as string) || "{}") };
    calls.push(c);
    return handler(c);
  };
  return { up, calls };
}

/** Run the start route and return what the browser would carry back. */
function start(next = "/watchlists") {
  const res = startHsfSignIn(new Request(`https://${HOST}/api/auth/hsf/start?next=${encodeURIComponent(next)}`), CFG);
  const location = new URL(res.headers.get("location")!);
  const stateCookie = setCookies(res).find((c) => c.startsWith(`${HSF_STATE_COOKIE}=`))!;
  const value = decodeURIComponent(stateCookie.split(";")[0]!.split("=")[1]!);
  return { res, location, stateCookie, value, state: location.searchParams.get("state")! };
}

describe("Sign in with HS Finest: start", () => {
  it("sends the browser to accounts.hsfinest.com with PKCE, state and the registered callback", () => {
    const { res, location, stateCookie, value } = start();
    expect(res.status).toBe(302);
    expect(`${location.origin}${location.pathname}`).toBe("https://proj.supabase.co/auth/v1/oauth/authorize");
    const q = location.searchParams;
    expect(q.get("client_id")).toBe("scanner-client");
    expect(q.get("redirect_uri")).toBe(CFG.redirectUri);
    expect(q.get("response_type")).toBe("code");
    expect(q.get("scope")).toBe("openid email");
    expect(q.get("code_challenge_method")).toBe("S256");
    expect(stateCookie).toContain("HttpOnly");
    expect(stateCookie).toContain("SameSite=Lax");
    const pending = JSON.parse(Buffer.from(value, "base64url").toString("utf8"));
    expect(pending.s).toBe(q.get("state"));
    expect(pending.n).toBe("/watchlists");
    // the challenge is the verifier's SHA-256; the verifier itself never leaves the cookie
    expect(createHash("sha256").update(pending.v).digest("base64url")).toBe(q.get("code_challenge"));
    expect(location.toString()).not.toContain(pending.v);
  });

  it("never carries an off-site destination, and says when it isn't set up", () => {
    const { value } = start("https://evil.example/");
    expect(JSON.parse(Buffer.from(value, "base64url").toString("utf8")).n).toBe("/today");
    const off = startHsfSignIn(new Request(`https://${HOST}/api/auth/hsf/start`), null);
    expect(off.headers.get("location")).toBe("/login?hsf=unavailable");
    expect(hsfConfig({ HSF_ACCOUNTS_SUPABASE_URL: "https://proj.supabase.co", HSF_OAUTH_CLIENT_ID: "c" })).toBeNull();
    expect(hsfStartHref("/alerts")).toBe("/api/auth/hsf/start?next=%2Falerts");
    expect(hsfStartHref(null)).toBe("/api/auth/hsf/start");
  });
});

describe("Sign in with HS Finest: back from accounts.hsfinest.com", () => {
  const pair = { status: "signed_in", email: "pro@example.com", access_token: jwt(900), refresh_token: "rt-9", expires_in: 900, token_type: "bearer" };

  it("hands code + verifier to the API and puts the token pair only in cookies", async () => {
    const { value, state } = start();
    const { up, calls } = fakeUpstream(() => jsonResponse(pair));
    const res = await finishHsfSignIn(post("/api/auth/hsf", { code: "one-time-code", state }, { cookies: { [HSF_STATE_COOKIE]: value } }), up, null);
    expect(res.status).toBe(200);
    const text = await res.text();
    expect(text).not.toContain("rt-9");
    expect(JSON.parse(text)).toEqual({ status: "signed_in", next: "/watchlists" });
    const verifier = JSON.parse(Buffer.from(value, "base64url").toString("utf8")).v;
    expect(calls[0]).toEqual({ path: "/v1/auth/hsf", body: { code: "one-time-code", code_verifier: verifier, redirect_uri: CFG.redirectUri, client: "web" } });
    const cookies = setCookies(res);
    expect(cookies.some((c) => c.startsWith(`${REFRESH_COOKIE}=rt-9`))).toBe(true);
    expect(cookies.some((c) => c.startsWith(`${HSF_STATE_COOKIE}=;`) && c.includes("Max-Age=0"))).toBe(true);
  });

  it("refuses a state that doesn't match, a missing cookie and cross-site posts, without calling the API", async () => {
    const { value } = start();
    const { up, calls } = fakeUpstream(() => jsonResponse(pair));
    expect((await finishHsfSignIn(post("/api/auth/hsf", { code: "c", state: "forged" }, { cookies: { [HSF_STATE_COOKIE]: value } }), up, null)).status).toBe(400);
    expect((await finishHsfSignIn(post("/api/auth/hsf", { code: "c", state: "x" }), up, null)).status).toBe(400);
    const { value: v2, state: s2 } = start();
    const cross = await finishHsfSignIn(post("/api/auth/hsf", { code: "c", state: s2 }, { cookies: { [HSF_STATE_COOKIE]: v2 }, origin: "https://evil.example" }), up, null);
    expect(cross.status).toBe(403);
    expect(calls).toEqual([]);
  });

  it("passes the API's reason through (for example, an unconfirmed email)", async () => {
    const { value, state } = start();
    const { up } = fakeUpstream(() => jsonResponse({ detail: "Confirm your email address for your HS Finest account first." }, 403));
    const res = await finishHsfSignIn(post("/api/auth/hsf", { code: "c", state }, { cookies: { [HSF_STATE_COOKIE]: value } }), up, null);
    expect(res.status).toBe(403);
    expect((await res.json()).detail).toContain("Confirm your email");
    expect(setCookies(res).some((c) => c.startsWith(REFRESH_COOKIE))).toBe(false);
  });

  it("a new person gets the signup ticket as an HttpOnly cookie, not in the page", async () => {
    const { value, state } = start();
    const { up } = fakeUpstream(() => jsonResponse({ status: "needs_signup", email: "new@example.com", signup_ticket: "ticket-abc" }));
    const res = await finishHsfSignIn(post("/api/auth/hsf", { code: "c", state }, { cookies: { [HSF_STATE_COOKIE]: value } }), up, null);
    const text = await res.text();
    expect(JSON.parse(text)).toEqual({ status: "needs_signup", email: "new@example.com", next: "/watchlists" });
    expect(text).not.toContain("ticket-abc");
    const ticket = setCookies(res).find((c) => c.startsWith(`${HSF_TICKET_COOKIE}=ticket-abc`));
    expect(ticket).toContain("HttpOnly");
  });

  it("with an invite list, other accounts are refused and their new session ended", async () => {
    const { value, state } = start();
    const { up, calls } = fakeUpstream((c) => (c.path === "/v1/auth/logout" ? new Response(null, { status: 204 }) : jsonResponse(pair)));
    const res = await finishHsfSignIn(post("/api/auth/hsf", { code: "c", state }, { cookies: { [HSF_STATE_COOKIE]: value } }), up, new Set(["me@x.co"]));
    expect(res.status).toBe(403);
    expect((await res.json()).detail).toBe(NOT_INVITED);
    expect(calls.map((c) => c.path)).toEqual(["/v1/auth/hsf", "/v1/auth/logout"]);
    expect(setCookies(res).some((c) => c.startsWith(REFRESH_COOKIE))).toBe(false);
  });
});

describe("Sign in with HS Finest: connecting an existing account with the emailed code", () => {
  const pair = { status: "signed_in", email: "pro@example.com", access_token: jwt(900), refresh_token: "rt-c", expires_in: 900, token_type: "bearer" };

  it("an existing account gets the connect ticket as an HttpOnly cookie and no session yet", async () => {
    const { value, state } = start();
    const { up } = fakeUpstream(() => jsonResponse({ status: "confirm_email", email: "pro@example.com", connect_ticket: "connect-xyz" }));
    const res = await finishHsfSignIn(post("/api/auth/hsf", { code: "c", state }, { cookies: { [HSF_STATE_COOKIE]: value } }), up, null);
    const text = await res.text();
    expect(JSON.parse(text)).toEqual({ status: "confirm_email", email: "pro@example.com", next: "/watchlists" });
    expect(text).not.toContain("connect-xyz");
    const cookies = setCookies(res);
    expect(cookies.find((c) => c.startsWith(`${HSF_CONNECT_COOKIE}=connect-xyz`))).toContain("HttpOnly");
    expect(cookies.some((c) => c.startsWith(REFRESH_COOKIE))).toBe(false);
  });

  it("sends the code with the ticket cookie and signs in", async () => {
    const { up, calls } = fakeUpstream(() => jsonResponse(pair));
    const res = await finishHsfConnect(post("/api/auth/hsf/connect", { code: " 123 456 " }, { cookies: { [HSF_CONNECT_COOKIE]: "connect-xyz" } }), up);
    expect(res.status).toBe(200);
    expect(await res.text()).not.toContain("rt-c");
    expect(calls[0]).toEqual({ path: "/v1/auth/hsf/connect", body: { connect_ticket: "connect-xyz", code: "123456", client: "web" } });
    const cookies = setCookies(res);
    expect(cookies.some((c) => c.startsWith(`${REFRESH_COOKIE}=rt-c`))).toBe(true);
    expect(cookies.some((c) => c.startsWith(`${HSF_CONNECT_COOKIE}=;`))).toBe(true);
  });

  it("keeps the ticket for a wrong code, drops it when the code is used up", async () => {
    const wrong = fakeUpstream(() => jsonResponse({ detail: "That code isn't right." }, 400));
    const r1 = await finishHsfConnect(post("/api/auth/hsf/connect", { code: "000000" }, { cookies: { [HSF_CONNECT_COOKIE]: "t" } }), wrong.up);
    expect(r1.status).toBe(400);
    expect(setCookies(r1).some((c) => c.startsWith(`${HSF_CONNECT_COOKIE}=`))).toBe(false);
    const gone = fakeUpstream(() => jsonResponse({ detail: "This confirmation has expired." }, 410));
    const r2 = await finishHsfConnect(post("/api/auth/hsf/connect", { code: "000000" }, { cookies: { [HSF_CONNECT_COOKIE]: "t" } }), gone.up);
    expect(r2.status).toBe(410);
    expect(setCookies(r2).some((c) => c.startsWith(`${HSF_CONNECT_COOKIE}=;`))).toBe(true);
  });

  it("without the ticket cookie, a malformed code or from another site, the API isn't called", async () => {
    const { up, calls } = fakeUpstream(() => jsonResponse(pair));
    expect((await finishHsfConnect(post("/api/auth/hsf/connect", { code: "123456" }), up)).status).toBe(410);
    expect((await finishHsfConnect(post("/api/auth/hsf/connect", { code: "12ab" }, { cookies: { [HSF_CONNECT_COOKIE]: "t" } }), up)).status).toBe(400);
    expect((await finishHsfConnect(post("/api/auth/hsf/connect", { code: "123456" },
      { cookies: { [HSF_CONNECT_COOKIE]: "t" }, origin: "https://evil.example" }), up)).status).toBe(403);
    expect(calls).toEqual([]);
  });
});

describe("Sign in with HS Finest: creating the account", () => {
  const created = { email: "new@example.com", access_token: jwt(900), refresh_token: "rt-new", expires_in: 900, token_type: "bearer" };

  it("needs the agreement, then creates the account from the ticket cookie", async () => {
    const { up, calls } = fakeUpstream(() => jsonResponse(created, 201));
    const no = await finishHsfSignup(post("/api/auth/hsf/signup", { accept_terms: false }, { cookies: { [HSF_TICKET_COOKIE]: "ticket-abc" } }), up);
    expect(no.status).toBe(400);
    expect(calls).toEqual([]);
    const ok = await finishHsfSignup(post("/api/auth/hsf/signup", { accept_terms: true, attribution: { utm_source: "x" } },
      { cookies: { [HSF_TICKET_COOKIE]: "ticket-abc" } }), up);
    expect(ok.status).toBe(201);
    expect(await ok.text()).not.toContain("rt-new");
    expect(calls[0]).toEqual({ path: "/v1/auth/hsf/signup", body: { signup_ticket: "ticket-abc", accept_terms: true, client: "web", attribution: { utm_source: "x" } } });
    const cookies = setCookies(ok);
    expect(cookies.some((c) => c.startsWith(`${REFRESH_COOKIE}=rt-new`))).toBe(true);
    expect(cookies.some((c) => c.startsWith(`${HSF_TICKET_COOKIE}=;`))).toBe(true);
  });

  it("without the ticket cookie, or from another site, nothing is created", async () => {
    const { up, calls } = fakeUpstream(() => jsonResponse(created, 201));
    expect((await finishHsfSignup(post("/api/auth/hsf/signup", { accept_terms: true }), up)).status).toBe(400);
    expect((await finishHsfSignup(post("/api/auth/hsf/signup", { accept_terms: true },
      { cookies: { [HSF_TICKET_COOKIE]: "t" }, origin: "https://evil.example" }), up)).status).toBe(403);
    expect(calls).toEqual([]);
  });
});

describe("GET /api/auth/hsf/callback", () => {
  it("passes the code and state on to the sign-in page, and nothing else", () => {
    const res = hsfCallbackRedirect(new Request(`https://${HOST}/api/auth/hsf/callback?code=abc123&state=s1&extra=evil`));
    expect(res.status).toBe(302);
    expect(res.headers.get("location")).toBe("/login/hsf?code=abc123&state=s1");
    expect(res.headers.get("referrer-policy")).toBe("no-referrer");
  });

  it("passes a cancelled sign-in's error on too", () => {
    const res = hsfCallbackRedirect(new Request(`https://${HOST}/api/auth/hsf/callback?error=access_denied&state=s1`));
    expect(res.headers.get("location")).toBe("/login/hsf?state=s1&error=access_denied");
  });
});
