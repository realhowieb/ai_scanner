// Sign a test account in with HS Finest without a browser UI, for the live checks
// (beta-smoke, journey, a11y). Same steps as scripts/hsf_signin.py:
//   1. GET /api/auth/hsf/start: the website keeps its PKCE verifier + state in a cookie and answers
//      the accounts.hsfinest.com authorization URL.
//   2. Sign in to HS Finest with email + password (Supabase password grant, public anon key).
//   3. Open that authorization request with the session and approve it, as the consent page does:
//      that answers the callback query (code + state).
//   4. POST /api/auth/hsf {code, state} with the website's state cookie: session cookies.
// HSF_ACCOUNTS_ANON_KEY must hold the accounts project's anon key (the workflow reads it from
// accounts.hsfinest.com with `python scripts/hsf_signin.py --anon-key`). Prints no secrets.

const errOf = async (res) => {
  let code = "";
  try {
    const d = await res.json();
    code = String(d?.error_code || d?.error || d?.code || "").slice(0, 60);
  } catch { /* not JSON */ }
  return `HTTP ${res.status}${code ? ` ${code}` : ""}`;
};

function anonKey() {
  const key = (process.env.HSF_ACCOUNTS_ANON_KEY || "").trim();
  if (!key) throw new Error("HS Finest sign-in: HSF_ACCOUNTS_ANON_KEY isn't set");
  return key;
}

/** Steps 2-3: the callback query ({code, state}) for this authorization URL. */
export async function approveAuthorization(authorizeUrl, email, password) {
  const key = anonKey();
  const sb = new URL(authorizeUrl).origin;
  const tok = await fetch(`${sb}/auth/v1/token?grant_type=password`, {
    method: "POST", headers: { apikey: key, "content-type": "application/json" }, body: JSON.stringify({ email, password }),
  });
  if (!tok.ok) {
    const why = await errOf(tok);
    const hint = /captcha/i.test(why) ? " - HS Finest asks for a captcha; a script can't sign in" : "";
    throw new Error(`HS Finest password sign-in: ${why}${hint}`);
  }
  const access = (await tok.json())?.access_token;
  if (!access) throw new Error("HS Finest password sign-in answered no session (an extra step such as MFA?)");
  const h = { apikey: key, authorization: `Bearer ${access}`, accept: "application/json" };
  const a = await fetch(authorizeUrl, { headers: h, redirect: "manual" });
  const loc = a.headers.get("location") || "";
  const q = loc ? new URL(loc, sb).searchParams : new URLSearchParams();
  if (q.get("code")) return { code: q.get("code"), state: q.get("state") || "" };
  let id = q.get("authorization_id") || "";
  if (!id) id = String((await a.json().catch(() => ({})))?.authorization_id || "");
  if (!id) throw new Error(`HS Finest authorize step gave no authorization id (HTTP ${a.status})`);
  const d = await fetch(`${sb}/auth/v1/oauth/authorizations/${id}`, { headers: h });
  if (!d.ok) throw new Error(`HS Finest authorization details: ${await errOf(d)}`);
  let redirect = String((await d.json())?.redirect_url || "");
  if (!redirect) {
    const c = await fetch(`${sb}/auth/v1/oauth/authorizations/${id}/consent`, {
      method: "POST", headers: { ...h, "content-type": "application/json" }, body: JSON.stringify({ action: "approve" }),
    });
    if (!c.ok) throw new Error(`HS Finest consent: ${await errOf(c)}`);
    redirect = String((await c.json())?.redirect_url || "");
  }
  const back = new URL(redirect || "about:blank").searchParams;
  if (!back.get("code")) throw new Error(`HS Finest consent didn't answer a code (${back.get("error") || "no redirect"})`);
  return { code: back.get("code"), state: back.get("state") || "" };
}

/** Plain fetch: answers the POST /api/auth/hsf Response (its Set-Cookie holds the session). */
export async function signInWithFetch(base, email, password) {
  const start = await fetch(`${base}/api/auth/hsf/start?next=/today`, { redirect: "manual" });
  const authorizeUrl = start.headers.get("location") || "";
  if (!authorizeUrl.includes("/auth/v1/oauth/authorize")) throw new Error(`/api/auth/hsf/start didn't send to HS Finest (HTTP ${start.status})`);
  const jar = start.headers.getSetCookie().map((c) => c.split(";")[0]).join("; ");
  const { code, state } = await approveAuthorization(authorizeUrl, email, password);
  return fetch(`${base}/api/auth/hsf`, {
    method: "POST",
    headers: { origin: new URL(base).origin, "content-type": "application/json", cookie: jar },
    body: JSON.stringify({ code, state }),
  });
}

/** Playwright: signs the browser context in (ctx.request shares its cookies). Throws on failure. */
export async function signInContext(ctx, base, email, password) {
  const start = await ctx.request.get(`${base}/api/auth/hsf/start?next=/today`, { maxRedirects: 0 });
  const authorizeUrl = start.headers().location || "";
  if (!authorizeUrl.includes("/auth/v1/oauth/authorize")) throw new Error(`/api/auth/hsf/start didn't send to HS Finest (HTTP ${start.status()})`);
  const { code, state } = await approveAuthorization(authorizeUrl, email, password);
  const res = await ctx.request.post(`${base}/api/auth/hsf`, {
    headers: { origin: new URL(base).origin, "content-type": "application/json" }, data: { code, state },
  });
  const out = await res.json().catch(() => ({}));
  if (!res.ok() || out.status !== "signed_in") {
    throw new Error(`POST /api/auth/hsf HTTP ${res.status()}, status=${out.status ?? "-"} ${String(out.detail ?? "").slice(0, 120)}`);
  }
}
