"use client";

import { captureUsage } from "@/lib/usageAnalytics";

// Sign-up, password reset and email verification, so none of them needs the classic
// app. They post to this site's /api/auth/* routes; tokens from sign-up go straight
// into HttpOnly cookies on the server. The reset and verify pages live at the same
// paths the emailed links use (/reset_password?token=, /verify_email?token=).
import Link from "@/components/Link";
import { useSearchParams } from "next/navigation";
import { useEffect, useId, useRef, useState, useSyncExternalStore } from "react";
import type { FormEvent, ReactNode } from "react";

import { PasswordField } from "@/components/PasswordField";
import { TURNSTILE_SITE_KEY, Turnstile } from "@/components/Turnstile";
import { messageFrom, newRequestId } from "@/api/client";
import { WAKING_UP, useSlow } from "@/components/ui";
import { captureAttribution, track } from "@/lib/funnel";
import { hsfStartHref, safeNext, withNext } from "@/lib/nextPath";
import { PLAN_NAME, parseInterval, parsePlan, readPlanIntent, savePlanIntent, upgradeHref } from "@/lib/planIntent";
import { HsfMark } from "@/components/HsfMark";
import { ACCOUNTS_ORIGIN } from "@/lib/siteHosts";

type Outcome = { ok: boolean; status: number; body: Record<string, unknown> | null; requestId: string | null };

export async function postAuth(path: string, body: unknown): Promise<Outcome> {
  try {
    const res = await fetch(`/api/auth/${path}`, {
      method: "POST",
      credentials: "same-origin",
      headers: { "content-type": "application/json", "x-request-id": newRequestId() },
      body: JSON.stringify(body),
    });
    const parsed = (await res.json().catch(() => null)) as Record<string, unknown> | null;
    return { ok: res.ok, status: res.status, body: parsed, requestId: res.headers.get("x-request-id") };
  } catch {
    return { ok: false, status: 0, body: { detail: "Couldn't reach HSF. Check your connection and try again." }, requestId: null };
  }
}

const errorOf = (o: Outcome) => (o.status === 0 ? String(o.body?.detail) : messageFrom(o.body, o.status)) + (o.status >= 500 && o.requestId ? ` Support code: ${o.requestId}` : "");

export function AuthShell({ title, subtitle, mark, children }: { title: string; subtitle?: ReactNode; mark?: ReactNode; children: ReactNode }) {
  return (
    <div className="card narrow login">
      <div className="auth-head">
        <Link href="/" className="brand brand-lg" aria-label="HSFinest.com home"><HsfMark size={30} />HSFinest<span>.com</span></Link>
        <Link href="/" className="auth-home">&larr; Back to home</Link>
      </div>
      <div className="auth-title">
        {mark}
        <h1 className="h1">{title}</h1>
        {subtitle && <p className="cap">{subtitle}</p>}
      </div>
      {children}
    </div>
  );
}

const noSubscribe = () => () => {};

// useSyncExternalStore needs a stable snapshot, so the stored intent is read once per page load.
let intentSnapshot: ReturnType<typeof readPlanIntent> | undefined;
function readPlanIntentCached() {
  if (intentSnapshot === undefined) intentSnapshot = readPlanIntent();
  return intentSnapshot;
}

/** A shared stock link sends people to that stock after sign-up (?next=/stocks/X). */
function nextAfterSignup(): string {
  try {
    return safeNext(new URLSearchParams(window.location.search).get("next"));
  } catch {
    return "/today";
  }
}

/** Why the API refused a sign-up, as a short tag for the funnel (no personal data). */
export function signupFailureKind(status: number, message: string): string {
  const m = message.toLowerCase();
  if (status === 0) return "network";
  if (status === 409 || m.includes("taken")) return "taken";
  if (m.includes("verification") || m.includes("captcha") || m.includes("turnstile") || m.includes("security check")) return "captcha";
  if (m.includes("password")) return "password";
  if (m.includes("email")) return "email";
  if (m.includes("agreement") || m.includes("terms")) return "terms";
  if (status === 429) return "rate_limited";
  return status >= 500 ? "server" : "other";
}

/** `terms`: the Terms of Service are published, so the agreement links them. A `?plan=pro|premium`
 * from Pricing is kept (lib/planIntent) so the account lands on that plan's checkout. */
export function SignupForm({ terms = false, hsf = false }: { terms?: boolean; hsf?: boolean } = {}) {
  const fieldId = useId();
  const [showPassword, setShowPassword] = useState(false);
  const [email, setEmail] = useState("");
  const [pw, setPw] = useState("");
  const [agree, setAgree] = useState(false);
  const params = useSearchParams();
  const nextParam = params.get("next");
  const plan = parsePlan(params.get("plan"));
  const interval = parseInterval(params.get("interval"));
  const invited = useSyncExternalStore(noSubscribe, () => !!captureAttribution().ref, () => false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [captcha, setCaptcha] = useState<string | null>(null);
  const [captchaReset, setCaptchaReset] = useState(0);
  const needsCaptcha = !!TURNSTILE_SITE_KEY && !captcha;
  const slow = useSlow(busy);
  useEffect(() => {
    if (plan) savePlanIntent(plan, interval);
  }, [plan, interval]);
  if (hsf) {
    // New accounts are HS Finest accounts: one sign-in for every app. The terms come after, on the way back.
    return (
      <AuthShell title="Create your account">
        {plan
          ? <p className="notice" role="status">You picked {PLAN_NAME[plan]}. Create your HS Finest account and we&apos;ll take you straight to checkout.</p>
          : <p className="cap">Free to start. No card needed.</p>}
        {invited && <p className="notice" role="status">You were invited by a friend. Confirm your email after signing up and you both get free Pro time.</p>}
        <a className="btn btn-primary btn-block hsf-signin" href={hsfStartHref(nextParam)} onClick={() => track("signup_started", plan ? `signup_hsf_${plan}` : "signup_hsf")}>
          Create your HS Finest account
        </a>
        <p className="cap">One account for Stock Scanner, FirstKnock, Payday, Crew and TollGuard. On the next page choose <strong>Create account</strong>.</p>
        <p className="notice hsf-migrate" role="note">Had a Stock Scanner account? Use the same email and your watchlists, alerts and plan come with you.</p>
        <p className="cap login-links">Already have an account? <Link href={withNext("/login", nextParam)}>Sign in</Link></p>
      </AuthShell>
    );
  }
  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    const attribution = captureAttribution();
    track("signup_started", plan ? `signup_form_${plan}` : "signup_form");
    const o = await postAuth("signup", { email, password: pw, accept_terms: agree, attribution, ...(captcha ? { turnstile_token: captcha } : {}) });
    if (o.ok) {
      captureUsage("signup_completed");
      // A full page load: the new session's cookies are already set.
      window.location.assign(nextAfterSignup());
      return;
    }
    const message = errorOf(o);
    track("signup_failed", signupFailureKind(o.status, message));
    setError(message);
    setCaptchaReset((n) => n + 1);
    setBusy(false);
  };
  return (
    <form onSubmit={submit} noValidate>
      <AuthShell title="Create your account">
        {plan
          ? <p className="notice" role="status">You picked {PLAN_NAME[plan]}. Create your account and confirm your email, and we&apos;ll take you straight to checkout.</p>
          : <p className="cap">Free to start. No card needed.</p>}
        {invited && <p className="notice" role="status">You were invited by a friend. Confirm your email after signing up and you both get free Pro time.</p>}
        <label className="field"><span>Email</span>
          <input type="email" autoComplete="email" required value={email} onChange={(e) => setEmail(e.target.value)} />
        </label>
        <label className="field"><span>Password</span>
          <input id={`${fieldId}-password`} type={showPassword ? "text" : "password"} autoComplete="new-password" required value={pw}
            aria-describedby={`${fieldId}-password-help`} onChange={(e) => setPw(e.target.value)} />
        </label>
        <div className="password-guidance">
          <p className="cap" id={`${fieldId}-password-help`}>At least 10 characters. Avoid common passwords and your email.</p>
          <button type="button" className="btn btn-sm" aria-pressed={showPassword} aria-controls={`${fieldId}-password`}
            onClick={() => setShowPassword((v) => !v)}>{showPassword ? "Hide password" : "Show password"}</button>
        </div>
        <label className="check"><input type="checkbox" checked={agree} onChange={(e) => setAgree(e.target.checked)} />
          {terms ? (
            <span>I agree to the <Link href="/terms" target="_blank">Terms of Service</Link> and have read the{" "}
              <Link href="/privacy" target="_blank">Privacy Policy</Link>. I understand HSF AI is a research tool, not financial advice.</span>
          ) : <span>I agree to use this tool for educational/informational purposes only.</span>}</label>
        <Turnstile action="signup" onToken={setCaptcha} resetKey={captchaReset} />
        {error && <p className="form-error" role="alert">{error}</p>}
        <button type="submit" className="btn btn-primary btn-block" disabled={busy || !email || !pw || !agree || needsCaptcha}>
          {busy ? "Creating account…" : "Create account"}
        </button>
        {slow && <p className="cap" role="status">{WAKING_UP}</p>}
        <p className="cap">Next, you&apos;ll open Today. We&apos;ll email a link to confirm your address{plan ? ", then checkout opens" : ""}. You can change your display name in Account.</p>
        {hsf && (
          <>
            <div className="auth-or" aria-hidden="true">or</div>
            <a className="btn btn-block" href={hsfStartHref(nextParam)}>Sign up with HS Finest</a>
          </>
        )}
        <p className="cap login-links">Already have an account? <Link href={withNext("/login", nextParam)}>Sign in</Link></p>
      </AuthShell>
    </form>
  );
}

export function ForgotPasswordForm({ hsf = false }: { hsf?: boolean } = {}) {
  const [email, setEmail] = useState("");
  const [busy, setBusy] = useState(false);
  const [sent, setSent] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [captcha, setCaptcha] = useState<string | null>(null);
  const [captchaReset, setCaptchaReset] = useState(0);
  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    const o = await postAuth("password-reset", { email, ...(captcha ? { turnstile_token: captcha } : {}) });
    if (o.ok) setSent(String(o.body?.message ?? "If that email is registered, a reset link has been sent."));
    else { setError(errorOf(o)); setCaptchaReset((n) => n + 1); }
    setBusy(false);
  };
  if (hsf) {
    // Stock Scanner signs in with HS Finest: the password lives on accounts.hsfinest.com.
    return (
      <AuthShell title="Reset your password">
        <p className="cap">Stock Scanner signs in with your HS Finest account, so its password is reset there.</p>
        <a className="btn btn-primary btn-block" href={`${ACCOUNTS_ORIGIN}/login/?app=scanner`}>Reset my HS Finest password</a>
        <p className="cap login-links"><Link href="/login">Back to sign in</Link></p>
      </AuthShell>
    );
  }
  return (
    <form onSubmit={submit} noValidate>
      <AuthShell title="Reset your password">
        {sent ? <p className="notice" role="status">{sent}</p> : (
          <>
            <p className="cap">We&apos;ll email you a link to set a new password.</p>
            <label className="field"><span>Email</span>
              <input type="email" autoComplete="email" required value={email} onChange={(e) => setEmail(e.target.value)} />
            </label>
            <Turnstile action="password_reset" onToken={setCaptcha} resetKey={captchaReset} />
            {error && <p className="form-error" role="alert">{error}</p>}
            <button type="submit" className="btn btn-primary btn-block" disabled={busy || !email || (!!TURNSTILE_SITE_KEY && !captcha)}>{busy ? "Sending…" : "Send reset link"}</button>
          </>
        )}
        <p className="cap login-links"><Link href="/login">Back to sign in</Link></p>
      </AuthShell>
    </form>
  );
}

export function ResetPasswordForm() {
  const token = useSearchParams().get("token") || "";
  const [pw, setPw] = useState("");
  const [pw2, setPw2] = useState("");
  const [busy, setBusy] = useState(false);
  const [done, setDone] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const submit = async (e: FormEvent) => {
    e.preventDefault();
    if (pw !== pw2) return;
    setBusy(true);
    setError(null);
    const o = await postAuth("password-reset-confirm", { token, new_password: pw });
    if (o.ok) setDone(String(o.body?.message ?? "Password updated."));
    else setError(errorOf(o));
    setBusy(false);
  };
  if (!token) {
    return (
      <AuthShell title="Reset link missing">
        <p className="body-sm">Open the link from the reset email, or ask for a new one.</p>
        <Link href="/forgot-password" className="btn btn-primary btn-block">Send a new link</Link>
      </AuthShell>
    );
  }
  return (
    <form onSubmit={submit} noValidate>
      <AuthShell title="Set a new password">
        {done ? (
          <>
            <p className="notice" role="status">{done} You&apos;ve been signed out everywhere.</p>
            <Link href="/login" className="btn btn-primary btn-block">Sign in</Link>
          </>
        ) : (
          <>
            <p className="cap">Use at least 10 characters. Avoid common passwords, repeated patterns, and your name or email.</p>
            <PasswordField label="New password" autoComplete="new-password" required value={pw} onChange={(e) => setPw(e.target.value)} />
            <PasswordField label="Repeat new password" autoComplete="new-password" required value={pw2} onChange={(e) => setPw2(e.target.value)} aria-invalid={!!pw2 && pw !== pw2 || undefined} />
            {!!pw2 && pw !== pw2 && <p className="form-error">The passwords don&apos;t match.</p>}
            {error && <p className="form-error" role="alert">{error} <Link href="/forgot-password">Get a new link</Link></p>}
            <button type="submit" className="btn btn-primary btn-block" disabled={busy || !pw || pw !== pw2}>{busy ? "Saving…" : "Set password"}</button>
          </>
        )}
      </AuthShell>
    </form>
  );
}

export function VerifyEmail() {
  const token = useSearchParams().get("token") || "";
  const [state, setState] = useState<{ ok: boolean; text: string } | null>(null);
  const intent = useSyncExternalStore(noSubscribe, readPlanIntentCached, () => null);
  const started = useRef(false);
  useEffect(() => {
    if (!token || started.current) return;
    started.current = true;
    void postAuth("verify-email", { token }).then((o) =>
      setState(o.ok ? { ok: true, text: String(o.body?.message ?? "Email verified.") } : { ok: false, text: errorOf(o) }));
  }, [token]);
  return (
    <AuthShell title="Verify your email">
      {!token ? <p className="body-sm">Open the link from the verification email. Signed in, you can send a new one from Account.</p>
        : !state ? <p className="cap" role="status">Checking your link…</p>
        : state.ok ? <p className="notice" role="status">{state.text} {intent ? `Next, finish choosing ${PLAN_NAME[intent.plan]}.` : "You can upgrade and get email alerts now."}</p>
        : <p className="form-error" role="alert">{state.text} Signed in, you can send a new link from Account.</p>}
      {state?.ok && intent
        ? <div className="row-actions"><Link href={upgradeHref(intent.plan, intent.interval)} className="btn btn-primary">Continue to {PLAN_NAME[intent.plan]} checkout</Link><Link href="/today">Not now</Link></div>
        : <div className="row-actions"><Link href="/today" className="btn btn-primary">Open HSF</Link><Link href="/account">Account</Link></div>}
    </AuthShell>
  );
}
