"use client";

import Link from "next/link";
import { useState } from "react";
import { DropdownMenu } from "radix-ui";
import { HSF_ACCOUNT_URL, HSF_APPS, type HsfAppKey } from "@/lib/hsfApps";

/** Each app's glyph, white on its color tile (24px grid). Add one here for a new app. */
const ICONS: Record<HsfAppKey, React.ReactNode> = {
  scanner: <><path d="M3 17l6-6 4 4 8-8" /><path d="M15 7h6v6" /></>,
  firstknock: <><path d="M3 21h18" /><path d="M6 21V4a1 1 0 0 1 1-1h10a1 1 0 0 1 1 1v17" /><path d="M14 12h.01" /></>,
  payday: <><rect x="2" y="6" width="20" height="12" rx="2" /><circle cx="12" cy="12" r="2.5" /><path d="M6 12h.01M18 12h.01" /></>,
  crew: <><path d="M8 21h8M12 17v4M7 4h10v4a5 5 0 0 1-10 0V4z" /><path d="M7 6H4a3 3 0 0 0 3 4M17 6h3a3 3 0 0 1-3 4" /></>,
  closer: <><path d="M4 20h16" /><path d="M5 16c2-1 3-5 5-5s1 4 3 4 2-3 4-3" /><path d="m15 4 5 5-6 6H9v-5z" /></>,
  miles: <><path d="M5 20l3-16M19 20l-3-16M12 6v2M12 11v2M12 16v2" /></>,
};

/**
 * "Apps" in the top bar: every HS Finest app, one sign-in. The list lives in lib/hsfApps.ts, so a new app
 * shows up here by adding one entry there.
 */
export function AppsMenu({ current = "scanner" }: { current?: HsfAppKey }) {
  const [open, setOpen] = useState(false);
  return (
    <DropdownMenu.Root open={open} onOpenChange={setOpen} modal={false}>
      <DropdownMenu.Trigger className="btn apps-btn" aria-label="Apps" title="Switch to another HS Finest app">
        <svg width="18" height="18" viewBox="0 0 24 24" aria-hidden="true" fill="currentColor">
          {[5, 12, 19].flatMap((y) => [5, 12, 19].map((x) => <circle key={`${x}-${y}`} cx={x} cy={y} r="2" />))}
        </svg>
        <span className="apps-word">Apps</span>
      </DropdownMenu.Trigger>
      <DropdownMenu.Content className="menu apps-menu" align="end" sideOffset={6} collisionPadding={8} aria-label="HS Finest apps">
        <DropdownMenu.Label className="cap apps-head">HS Finest apps · one sign-in</DropdownMenu.Label>
        <div className="apps-grid">
          {HSF_APPS.map((a) => (
            <DropdownMenu.Item key={a.key} asChild>
              {a.key === current ? (
                <Link href="/today" className="apps-item here" aria-current="page">
                  <span className="apps-icon" style={{ background: a.color }}><Glyph app={a.key} /></span>
                  <b>{a.name}</b><small>You&apos;re here</small>
                </Link>
              ) : (
                <a href={a.href} className="apps-item">
                  <span className="apps-icon" style={{ background: a.color }}><Glyph app={a.key} /></span>
                  <b>{a.name}</b><small>{a.what}</small>
                </a>
              )}
            </DropdownMenu.Item>
          ))}
        </div>
        <DropdownMenu.Item asChild><a href={HSF_ACCOUNT_URL} className="menu-item apps-account">Your HS Finest account →</a></DropdownMenu.Item>
      </DropdownMenu.Content>
    </DropdownMenu.Root>
  );
}

function Glyph({ app }: { app: HsfAppKey }) {
  return (
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#fff" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {ICONS[app]}
    </svg>
  );
}
