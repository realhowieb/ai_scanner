// Sign in with HS Finest: the shared account at accounts.hsfinest.com (Supabase Auth's OAuth 2.1
// server, the same account as FirstKnock and TollGuard).
//
// 1. GET /api/auth/hsf/start makes a PKCE verifier and a state, keeps them in a short-lived HttpOnly
//    cookie and sends the browser to accounts.hsfinest.com.
// 2. accounts.hsfinest.com sends it back to /api/auth/hsf/callback, which forwards to /login/hsf; that page posts the
//    code to /api/auth/hsf, which checks the state and hands code + verifier to the API. The API
//    swaps the code itself with HSF's client secret (it never sees one from here).
// 3. Signed in: the token pair goes into the session cookies, as with a password. A new person gets
//    a signup ticket (HttpOnly cookie) and agrees to the terms; /api/auth/hsf/signup creates the account.
//    An existing HSF account that isn't linked yet gets a connect ticket (HttpOnly cookie) and HSF emails
//    a 6-digit code to its address; /api/auth/hsf/connect checks the code, links and signs in.
//
// Server environment: HSF_ACCOUNTS_SUPABASE_URL, HSF_OAUTH_CLIENT_ID and HSF_OAUTH_REDIRECT_URI
// (exactly as registered in Supabase and listed in the API's HSF_OAUTH_REDIRECT_URIS).
import { createHash, randomBytes, timingSafeEqual } from "node:crypto";

import { safeNext } from "@/lib/nextPath";

import { betaAllowlist, NOT_INVITED } from "./auth";
import type { Upstream } from "./bff";
import { json, requestIdFor, sameOrigin } from "./bff";
import { parseCookies, secureCookies, sessionCookies } from "./cookies";
import type { TokenPair } from "./cookies";
import { cleanAttribution } from "./public";

const SECURE = secureCookies();
export const HSF_STATE_COOKIE = SECURE ? "__Host-hsf_oauth" : "hsf_oauth";
export const HSF_TICKET_COOKIE = SECURE ? "__Host-hsf_signup" : "hsf_signup";
export const HSF_CONNECT_COOKIE = SECURE ? "__Host-hsf_connect" : "hsf_connect";
const STATE_MAX_AGE_S = 10 * 60; // as long as accounts.hsfinest.com keeps the request open
const TICKET_MAX_AGE_S = 15 * 60; // the API's signup and connect ticket lifetime
const UNREACHABLE = "Couldn't reach the HSF service. Try again.";
const RESTART = "This sign-in has expired. Start again with Sign in with HS Finest.";

export type HsfConfig = { supabaseUrl: string; clientId: string; redirectUri: string };

export function hsfConfig(env: Record<string, string | undefined> = process.env): HsfConfig | null {
  const supabaseUrl = (env.HSF_ACCOUNTS_SUPABASE_URL || "").trim().replace(/\/+$/, "");
  const clientId = (env.HSF_OAUTH_CLIENT_ID || "").trim();
  const redirectUri = (env.HSF_OAUTH_REDIRECT_URI || "").trim();
  if (!supabaseUrl.startsWith("https://") || !clientId || !/^https?:\/\//.test(redirectUri)) return null;
  return { supabaseUrl, clientId, redirectUri };
}

/** Whether the login and sign-up pages show "Sign in with HS Finest". */
export const hsfSignInEnabled = (): boolean => hsfConfig() !== null;

const b64url = (buf: Buffer) => buf.toString("base64url");

function cookie(name: string, value: string, maxAge: number): string {
  return `${name}=${encodeURIComponent(value)}; Path=/; Max-Age=${Math.max(0, Math.floor(maxAge))}; HttpOnly;${SECURE ? " Secure;" : ""} SameSite=Lax`;
}

type Pending = { s: string; v: string; n: string; r: string };

function readPending(req: Request): Pending | null {
  const raw = parseCookies(req.headers.get("cookie"))[HSF_STATE_COOKIE];
  if (!raw) return null;
  try {
    const p = JSON.parse(Buffer.from(raw, "base64url").toString("utf8")) as Partial<Pending>;
    return typeof p.s === "string" && typeof p.v === "string" && typeof p.n === "string" && typeof p.r === "string" ? (p as Pending) : null;
  } catch {
    return null;
  }
}

function sameText(a: string, b: string): boolean {
  const x = Buffer.from(a);
  const y = Buffer.from(b);
  return x.length === y.length && timingSafeEqual(x, y);
}

function redirect(location: string, cookies: string[] = []): Response {
  const headers = new Headers({ location, "cache-control": "no-store" });
  for (const c of cookies) headers.append("set-cookie", c);
  return new Response(null, { status: 302, headers });
}

/** GET /api/auth/hsf/start?next=/path: off to accounts.hsfinest.com. */
export function startHsfSignIn(req: Request, cfg: HsfConfig | null = hsfConfig()): Response {
  if (!cfg) return redirect("/login?hsf=unavailable");
  const next = safeNext(new URL(req.url).searchParams.get("next"));
  const state = b64url(randomBytes(24));
  const verifier = b64url(randomBytes(48)); // 64 characters
  const challenge = b64url(createHash("sha256").update(verifier).digest());
  const pending: Pending = { s: state, v: verifier, n: next, r: cfg.redirectUri };
  const q = new URLSearchParams({
    client_id: cfg.clientId,
    redirect_uri: cfg.redirectUri,
    response_type: "code",
    scope: "openid email",
    state,
    code_challenge: challenge,
    code_challenge_method: "S256",
  });
  return redirect(`${cfg.supabaseUrl}/auth/v1/oauth/authorize?${q}`,
    [cookie(HSF_STATE_COOKIE, b64url(Buffer.from(JSON.stringify(pending))), STATE_MAX_AGE_S)]);
}

async function detail(res: Response): Promise<string> {
  try {
    const d = ((await res.json()) as { detail?: unknown }).detail;
    return typeof d === "string" ? d : "Sign-in failed.";
  } catch {
    return res.status >= 502 ? "The HSF service is starting up. Wait a moment and try again." : "Sign-in failed.";
  }
}

/** POST /api/auth/hsf {code, state}: back from accounts.hsfinest.com. */
export async function finishHsfSignIn(req: Request, upstream: Upstream, allow: Set<string> | null = betaAllowlist()): Promise<Response> {
  const rid = requestIdFor(req);
  if (!sameOrigin(req)) return json({ detail: "Cross-site request refused." }, 403, rid);
  const clearState = cookie(HSF_STATE_COOKIE, "", 0);
  const body = (await req.json().catch(() => null)) as { code?: unknown; state?: unknown } | null;
  const code = typeof body?.code === "string" ? body.code : "";
  const state = typeof body?.state === "string" ? body.state : "";
  const pending = readPending(req);
  if (!pending || !code || code.length > 512 || !state || !sameText(state, pending.s)) {
    return json({ detail: RESTART }, 400, rid, [clearState]);
  }
  let res: Response;
  try {
    res = await upstream("/v1/auth/hsf", {
      method: "POST",
      headers: { "content-type": "application/json", accept: "application/json", "x-request-id": rid },
      body: JSON.stringify({ code, code_verifier: pending.v, redirect_uri: pending.r, client: "web" }),
    });
  } catch {
    return json({ detail: UNREACHABLE }, 502, rid, [clearState]);
  }
  const id = res.headers.get("x-request-id") || rid;
  if (!res.ok) return json({ detail: await detail(res) }, res.status, id, [clearState]);
  const out = (await res.json()) as Partial<TokenPair> & { status?: string; email?: string; signup_ticket?: string; connect_ticket?: string };
  const email = (out.email || "").trim().toLowerCase();
  if (allow && !allow.has(email)) {
    if (out.refresh_token) {
      await upstream("/v1/auth/logout", { method: "POST", headers: { "content-type": "application/json", "x-request-id": rid },
        body: JSON.stringify({ refresh_token: out.refresh_token }) }).catch(() => undefined);
    }
    return json({ detail: NOT_INVITED, code: "not_invited" }, 403, id, [clearState]);
  }
  if (out.status === "confirm_email" && out.connect_ticket) {
    return json({ status: "confirm_email", email, next: pending.n }, 200, id,
      [clearState, cookie(HSF_CONNECT_COOKIE, out.connect_ticket, TICKET_MAX_AGE_S)]);
  }
  if (out.status === "needs_signup" && out.signup_ticket) {
    return json({ status: "needs_signup", email, next: pending.n }, 200, id,
      [clearState, cookie(HSF_TICKET_COOKIE, out.signup_ticket, TICKET_MAX_AGE_S)]);
  }
  if (out.status !== "signed_in" || !out.access_token || !out.refresh_token || !out.expires_in) {
    return json({ detail: "Sign-in failed. Try again." }, 502, id, [clearState]);
  }
  return json({ status: "signed_in", next: pending.n }, 200, id,
    [clearState, ...sessionCookies(out as TokenPair)]);
}

/** POST /api/auth/hsf/signup {accept_terms, attribution?}: create the HSF account for a new person. */
export async function finishHsfSignup(req: Request, upstream: Upstream): Promise<Response> {
  const rid = requestIdFor(req);
  if (!sameOrigin(req)) return json({ detail: "Cross-site request refused." }, 403, rid);
  const ticket = parseCookies(req.headers.get("cookie"))[HSF_TICKET_COOKIE];
  if (!ticket) return json({ detail: RESTART }, 400, rid);
  const body = (await req.json().catch(() => null)) as { accept_terms?: unknown; attribution?: unknown } | null;
  if (body?.accept_terms !== true) return json({ detail: "Please confirm the usage agreement to continue." }, 400, rid);
  const attribution = cleanAttribution(body.attribution);
  let res: Response;
  try {
    res = await upstream("/v1/auth/hsf/signup", {
      method: "POST",
      headers: { "content-type": "application/json", accept: "application/json", "x-request-id": rid },
      body: JSON.stringify({ signup_ticket: ticket, accept_terms: true, client: "web", ...(attribution ? { attribution } : {}) }),
    });
  } catch {
    return json({ detail: UNREACHABLE }, 502, rid);
  }
  const id = res.headers.get("x-request-id") || rid;
  const clearTicket = cookie(HSF_TICKET_COOKIE, "", 0);
  if (!res.ok) {
    // An expired ticket can't be retried; anything else (the API waking up) can.
    return json({ detail: await detail(res) }, res.status, id, res.status === 400 || res.status === 409 ? [clearTicket] : []);
  }
  const out = (await res.json()) as TokenPair & { email?: string };
  return json({ ok: true, email: out.email ?? "" }, 201, id, [clearTicket, ...sessionCookies(out)]);
}

/** POST /api/auth/hsf/connect {code}: the code HSF emailed, to connect an existing HSF account. */
export async function finishHsfConnect(req: Request, upstream: Upstream): Promise<Response> {
  const rid = requestIdFor(req);
  if (!sameOrigin(req)) return json({ detail: "Cross-site request refused." }, 403, rid);
  const ticket = parseCookies(req.headers.get("cookie"))[HSF_CONNECT_COOKIE];
  if (!ticket) return json({ detail: RESTART }, 410, rid);
  const body = (await req.json().catch(() => null)) as { code?: unknown } | null;
  const code = typeof body?.code === "string" ? body.code.replace(/\s+/g, "") : "";
  if (!/^\d{6}$/.test(code)) return json({ detail: "Enter the 6-digit code from the email." }, 400, rid);
  let res: Response;
  try {
    res = await upstream("/v1/auth/hsf/connect", {
      method: "POST",
      headers: { "content-type": "application/json", accept: "application/json", "x-request-id": rid },
      body: JSON.stringify({ connect_ticket: ticket, code, client: "web" }),
    });
  } catch {
    return json({ detail: UNREACHABLE }, 502, rid);
  }
  const id = res.headers.get("x-request-id") || rid;
  const clearTicket = cookie(HSF_CONNECT_COOKIE, "", 0);
  if (!res.ok) {
    // A wrong code can be tried again with the same ticket; an expired or used-up one can't.
    return json({ detail: await detail(res) }, res.status, id, res.status === 410 || res.status === 409 ? [clearTicket] : []);
  }
  const out = (await res.json()) as Partial<TokenPair>;
  if (!out.access_token || !out.refresh_token || !out.expires_in) return json({ detail: "Sign-in failed. Try again." }, 502, id);
  return json({ status: "signed_in" }, 200, id, [clearTicket, ...sessionCookies(out as TokenPair)]);
}

/** GET /api/auth/hsf/callback: the callback URL registered in Supabase. Passes the code and state
 * (or the error) on to the /login/hsf page, which finishes the sign-in with a click-free POST.
 * Set HSF_OAUTH_REDIRECT_URI (web) and HSF_OAUTH_REDIRECT_URIS (API) to this address. */
export function hsfCallbackRedirect(req: Request): Response {
  const from = new URL(req.url).searchParams;
  const keep = new URLSearchParams();
  for (const k of ["code", "state", "error", "error_description"]) {
    const v = from.get(k);
    if (v && v.length <= 1024) keep.set(k, v);
  }
  const qs = keep.toString();
  return new Response(null, {
    status: 302,
    headers: { location: `/login/hsf${qs ? `?${qs}` : ""}`, "cache-control": "no-store", "referrer-policy": "no-referrer" },
  });
}
