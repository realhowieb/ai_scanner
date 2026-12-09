"use client";

import { useRef, useState } from "react";
import type { FormEvent } from "react";

import { captureUsage } from "@/lib/usageAnalytics";
import { CREW_ORIGIN, FIRSTKNOCK_ORIGIN } from "@/lib/siteHosts";

import styles from "./SalesDemo.module.css";

/**
 * The instant demo: "what do you sell, and where?" shows real businesses there with a door opener each and a
 * morning's route, then the free trial. Below it, a chat that answers questions and points to the right plan.
 */
type SalesTradeId = "security" | "solar" | "hvac" | "cleaning" | "it" | "pos" | "insurance" | "furniture";
export const DEMO_TRADES: [SalesTradeId, string][] = [
  ["security", "Security & low-voltage"], ["solar", "Solar & energy"], ["hvac", "HVAC & mechanical"],
  ["cleaning", "Commercial cleaning"], ["it", "IT, telecom & internet"], ["pos", "POS & payments"],
  ["insurance", "Business insurance"], ["furniture", "Office furniture"],
];
const ASKS = ["Does it work for what I sell?", "What does it cost?", "I manage a team of reps", "Why not just use Google Maps?"];

type Lead = { id: string; name: string; category: string; address: string; pitch: string; opener: string };
type Demo = { area: string; trade: string; trade_label: string; count: number; leads: Lead[]; route: string[]; route_miles: number };
type Turn = { role: "user" | "assistant"; content: string };

async function post<T>(action: "demo" | "chat", body: unknown): Promise<T> {
  const res = await fetch(`/api/sales-demo/${action}`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = typeof data?.detail === "string" ? data.detail : "Something went wrong. Try again in a minute.";
    throw new Error(detail);
  }
  return data as T;
}

export const signupUrl = (trade: string) => `${FIRSTKNOCK_ORIGIN}/login/?signup=1&trade=${encodeURIComponent(trade)}`;

export function SalesDemo() {
  const [trade, setTrade] = useState("security");
  const [area, setArea] = useState("");
  const [demo, setDemo] = useState<Demo | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [ask, setAsk] = useState("");
  const [thinking, setThinking] = useState(false);
  const [chatError, setChatError] = useState("");
  const chatEnd = useRef<HTMLDivElement>(null);

  async function run(e: FormEvent) {
    e.preventDefault();
    if (area.trim().length < 2) return setError("Type a city, like “Palo Alto, CA”.");
    setBusy(true);
    setError("");
    setDemo(null);
    try {
      const d = await post<Demo>("demo", { trade, area: area.trim() });
      setDemo(d);
      captureUsage("sales_demo_run", { trade: trade as SalesTradeId, done: Math.min(10, d.leads.length) });
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function send(text: string) {
    const q = text.trim();
    if (!q || thinking) return;
    const next: Turn[] = [...turns, { role: "user", content: q.slice(0, 1500) }];
    setTurns(next);
    setAsk("");
    setThinking(true);
    setChatError("");
    captureUsage("sales_chat_asked", { trade: trade as SalesTradeId });
    const tradeLabel = DEMO_TRADES.find(([id]) => id === trade)?.[1] ?? trade;
    const context = demo ? `${demo.trade_label} in ${demo.area}: ${demo.count} businesses found` : `Looking at: ${tradeLabel}`;
    try {
      const { reply } = await post<{ reply: string }>("chat", { messages: next.slice(-12), context });
      setTurns([...next, { role: "assistant", content: reply }]);
    } catch (err) {
      setChatError((err as Error).message);
      setTurns(turns); // let them try the same question again
      setAsk(q);
    } finally {
      setThinking(false);
      setTimeout(() => chatEnd.current?.scrollIntoView({ block: "nearest", behavior: "smooth" }), 50);
    }
  }

  const byId = new Map((demo?.leads ?? []).map((l) => [l.id, l]));
  const route = (demo?.route ?? []).map((id) => byId.get(id)).filter(Boolean) as Lead[];

  return (
    <section className={styles.demo} id="try" aria-labelledby="demo-title">
      <div className={styles.head}>
        <p className={styles.eyebrow}>Try FirstKnock free · no sign-up</p>
        <h2 id="demo-title">See your leads in 30 seconds.</h2>
        <p className={styles.lede}>Tell us what you sell and where. We&apos;ll show you real businesses there, what to say at each door, and your first stops.</p>
      </div>

      <form className={styles.form} onSubmit={run}>
        <label>What you sell
          <select value={trade} onChange={(e) => setTrade(e.target.value)}>
            {DEMO_TRADES.map(([id, label]) => <option key={id} value={id}>{label}</option>)}
          </select>
        </label>
        <label>Where
          <input value={area} onChange={(e) => setArea(e.target.value)} placeholder="Palo Alto, CA" maxLength={120} autoComplete="address-level2" />
        </label>
        <button type="submit" className={styles.primary} disabled={busy}>{busy ? "Finding businesses…" : "Show me my leads"}</button>
      </form>
      {error ? <p className={styles.error} role="alert">{error}</p> : null}

      {demo ? (
        <div className={styles.result} aria-live="polite">
          {demo.count === 0 ? (
            <p>Nothing came up in {demo.area} for that. Try the nearest bigger city.</p>
          ) : (
            <>
              <p className={styles.found}><b>{demo.count}</b> businesses in {demo.area} for {demo.trade_label}. Here are {demo.leads.length}:</p>
              <ol className={styles.leads}>
                {demo.leads.map((l) => (
                  <li key={l.id}>
                    <p className={styles.name}>{l.name}</p>
                    <p className={styles.meta}>{[l.category, l.address].filter(Boolean).join(" · ")}</p>
                    {l.pitch ? <p className={styles.meta}>Lead with: {l.pitch}</p> : null}
                    <p className={styles.opener}>“{l.opener}”</p>
                  </li>
                ))}
              </ol>
              {route.length > 1 ? (
                <p className={styles.route}><b>Your first {route.length} stops</b> ({demo.route_miles} mi): {route.map((r) => r.name).join(" → ")}</p>
              ) : null}
              <div className={styles.cta}>
                <a className={styles.primary} href={signupUrl(demo.trade)} onClick={() => captureUsage("sales_demo_signup", { trade: demo.trade as SalesTradeId, audience: "rep" })}>
                  Get all {demo.count} and plan my day: start free
                </a>
                <a className={styles.outline} href={`${CREW_ORIGIN}/`} onClick={() => captureUsage("sales_demo_signup", { trade: demo.trade as SalesTradeId, audience: "team" })}>
                  Run a team? Crew is free up to 3 reps
                </a>
              </div>
              <p className={styles.small}>Free to start, no card. Sales Pro is $29 a month after a 7-day free trial.</p>
            </>
          )}
        </div>
      ) : null}

      <div className={styles.chat} aria-labelledby="chat-title">
        <h3 id="chat-title">Questions? Ask us anything.</h3>
        <div className={styles.turns} role="log" aria-live="polite">
          {turns.map((t, i) => (
            <p key={i} className={t.role === "user" ? styles.you : styles.us}>{t.content}</p>
          ))}
          {thinking ? <p className={styles.us}>…</p> : null}
          <div ref={chatEnd} />
        </div>
        {turns.length === 0 ? (
          <div className={styles.chips}>
            {ASKS.map((a) => <button type="button" key={a} onClick={() => send(a)}>{a}</button>)}
          </div>
        ) : null}
        <form className={styles.ask} onSubmit={(e) => { e.preventDefault(); void send(ask); }}>
          <input value={ask} onChange={(e) => setAsk(e.target.value)} placeholder="Ask about FirstKnock, Crew, pricing…" maxLength={1500} aria-label="Your question" />
          <button type="submit" className={styles.outline} disabled={thinking || !ask.trim()}>Ask</button>
        </form>
        {chatError ? <p className={styles.error} role="alert">{chatError}</p> : null}
      </div>
    </section>
  );
}
