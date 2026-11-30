type AppKey = "scanner" | "firstknock" | "payday" | "crew" | "closer" | "miles" | "tollguard";

export function AppIcon({ app, size = 26 }: { app: AppKey; size?: number }) {
  const path = {
    scanner: <><path d="M3 17l6-6 4 4 8-8" /><path d="M15 7h6v6" /></>,
    firstknock: <><path d="M3 21h18" /><path d="M6 21V4a1 1 0 0 1 1-1h10a1 1 0 0 1 1 1v17" /><path d="M14 12h.01" /></>,
    crew: <><path d="M8 21h8M12 17v4M7 4h10v4a5 5 0 0 1-10 0V4z" /><path d="M7 6H4a3 3 0 0 0 3 4M17 6h3a3 3 0 0 1-3 4" /></>,
    payday: <><rect x="2" y="6" width="20" height="12" rx="2" /><circle cx="12" cy="12" r="2.5" /><path d="M6 12h.01M18 12h.01" /></>,
    closer: <><path d="M4 20h16" /><path d="M5 16c2-1 3-5 5-5s1 4 3 4 2-3 4-3" /><path d="m15 4 5 5-6 6H9v-5z" /></>,
    miles: <><path d="M5 20l3-16M19 20l-3-16M12 6v2M12 11v2M12 16v2" /></>,
    tollguard: <><path d="M12 3l8 3v6c0 4.5-3.4 8.3-8 9-4.6-.7-8-4.5-8-9V6l8-3z" /><path d="M9 12l2 2 4-4" /></>,
  }[app];
  return (
    <span className={`fam-icon ${app}`} aria-hidden="true">
      <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">{path}</svg>
    </span>
  );
}
