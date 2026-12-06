"use client";

// Where accounts.hsfinest.com sends the browser back (/login/hsf?code=…&state=…). The code is
// used straight away (once): signed in opens `next`; a new person agrees to the terms first; an existing
// HSF account that isn't connected yet types the code HSF emailed to its address.
import Link from "@/components/Link";
import { useSearchParams } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";

import { AuthShell, postAuth } from "@/features/AuthForms";
import { messageFrom } from "@/api/client";
import { WAKING_UP, useSlow } from "@/components/ui";
import { captureAttribution } from "@/lib/funnel";
import { safeNext } from "@/lib/nextPath";

import { finishSignIn } from "../LoginForm";

type Step = { kind: "working" } | { kind: "error"; message: string } | { kind: "signup"; email: string; next: string }
  | { kind: "confirm"; email: string; next: string };

export function HsfCallback({ terms }: { terms: boolean }) {
  const params = useSearchParams();
  const [step, setStep] = useState<Step>(() => {
    const denied = params.get("error");
    if (denied) return { kind: "error", message: denied === "access_denied" ? "Sign-in was cancelled." : params.get("error_description") || "HS Finest sign-in didn't work." };
    if (!params.get("code") || !params.get("state")) return { kind: "error", message: "This sign-in link is incomplete. Start again." };
    return { kind: "working" };
  });
  const [agree, setAgree] = useState(false);
  const [code, setCode] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const slow = useSlow(step.kind === "working" || busy);
  const started = useRef(false); // the code works once: never post it twice

  useEffect(() => {
    if (started.current) return;
    started.current = true;
    const code = params.get("code") || "";
    const state = params.get("state") || "";
    // Never leave the one-time code in the address bar or browser history.
    window.history.replaceState(null, "", "/login/hsf");
    if (params.get("error") || !code || !state) return; // the first render already says why
    void (async () => {
      const o = await postAuth("hsf", { code, state });
      const body = (o.body || {}) as { status?: string; email?: string; next?: string };
      if (!o.ok) {
        setStep({ kind: "error", message: o.status === 0 ? String(o.body?.detail) : messageFrom(o.body, o.status) });
        return;
      }
      const next = safeNext(body.next);
      if (body.status === "confirm_email") {
        setStep({ kind: "confirm", email: body.email || "", next });
        return;
      }
      if (body.status === "needs_signup") {
        setStep({ kind: "signup", email: body.email || "", next });
        return;
      }
      const failed = await finishSignIn(next).catch(() => ({ error: "Couldn't reach HSF. Check your connection and try again.", supportId: null }));
      if (failed) setStep({ kind: "error", message: failed.error + (failed.supportId ? ` Support code: ${failed.supportId}` : "") });
    })();
  }, [params]);

  const createAccount = async (e: FormEvent) => {
    e.preventDefault();
    if (step.kind !== "signup") return;
    setBusy(true);
    setError(null);
    const o = await postAuth("hsf/signup", { accept_terms: agree, attribution: captureAttribution() });
    if (o.ok) {
      const failed = await finishSignIn(step.next).catch(() => ({ error: "Couldn't reach HSF. Check your connection and try again.", supportId: null }));
      if (!failed) return;
      setError(failed.error);
    } else {
      setError(o.status === 0 ? String(o.body?.detail) : messageFrom(o.body, o.status));
    }
    setBusy(false);
  };

  const connect = async (e: FormEvent) => {
    e.preventDefault();
    if (step.kind !== "confirm") return;
    setBusy(true);
    setError(null);
    const o = await postAuth("hsf/connect", { code });
    if (o.ok) {
      const failed = await finishSignIn(step.next).catch(() => ({ error: "Couldn't reach HSF. Check your connection and try again.", supportId: null }));
      if (!failed) return;
      setError(failed.error);
    } else if (o.status === 410) {
      setStep({ kind: "error", message: messageFrom(o.body, o.status) });
    } else {
      setError(o.status === 0 ? String(o.body?.detail) : messageFrom(o.body, o.status));
    }
    setBusy(false);
  };

  if (step.kind === "confirm") {
    return (
      <form onSubmit={connect} noValidate>
        <AuthShell title="Confirm it's you" subtitle={<>We emailed a 6-digit code to <b>{step.email}</b>.</>}>
          <div className="field">
            <label htmlFor="hsf-connect-code">Code from the email</label>
            <input id="hsf-connect-code" inputMode="numeric" autoComplete="one-time-code" maxLength={6}
              pattern="[0-9]{6}" value={code} onChange={(e) => setCode(e.target.value.replace(/\D/g, "").slice(0, 6))} autoFocus />
          </div>
          {error && <p className="form-error" role="alert">{error}</p>}
          <button type="submit" className="btn btn-primary btn-block" disabled={busy || code.length !== 6}>{busy ? "Connecting…" : "Connect and sign in"}</button>
          {slow && <p className="cap" role="status">{WAKING_UP}</p>}
          <p className="cap">This connects your HS Finest account to your existing HSF account, once. Your watchlists, alerts and plan come with you. The code expires in 15 minutes.</p>
        </AuthShell>
      </form>
    );
  }

  if (step.kind === "signup") {
    return (
      <form onSubmit={createAccount} noValidate>
        <AuthShell title="Create your HSF account" subtitle={<>Signed in with HS Finest as <b>{step.email}</b>.</>}>
          <label className="check"><input type="checkbox" checked={agree} onChange={(e) => setAgree(e.target.checked)} />
            {terms ? (
              <span>I agree to the <Link href="/terms" target="_blank">Terms of Service</Link> and have read the{" "}
                <Link href="/privacy" target="_blank">Privacy Policy</Link>. I understand HSF AI is a research tool, not financial advice.</span>
            ) : <span>I agree to use this tool for educational/informational purposes only.</span>}</label>
          {error && <p className="form-error" role="alert">{error}</p>}
          <button type="submit" className="btn btn-primary btn-block" disabled={busy || !agree}>{busy ? "Creating account…" : "Create account"}</button>
          {slow && <p className="cap" role="status">{WAKING_UP}</p>}
          <p className="cap">Your HS Finest email is already confirmed, so your free Pro trial starts now. Next, you&apos;ll open Today.</p>
        </AuthShell>
      </form>
    );
  }
  return (
    <AuthShell title="Sign in with HS Finest">
      {step.kind === "error" ? (
        <>
          <p className="form-error" role="alert">{step.message}</p>
          <a className="btn btn-primary btn-block" href="/api/auth/hsf/start">Try again</a>
        </>
      ) : (
        <>
          <p role="status">Signing you in…</p>
          {slow && <p className="cap" role="status">{WAKING_UP}</p>}
        </>
      )}
      <p className="cap login-links"><Link href="/login">Sign in with a password instead</Link></p>
    </AuthShell>
  );
}
