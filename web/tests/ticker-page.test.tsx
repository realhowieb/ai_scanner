import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

vi.mock("@/features/Landing", () => ({ PublicHeader: () => null, PublicFooter: () => null, useLandingVisit: () => {} }));

import { TickerIndexView, TickerPageView } from "@/features/TickerPage";
import type { Schemas } from "@/api/client";

const page: Schemas["PublicTickerPage"] = {
  ticker: "NVDA", name: "NVIDIA Corporation", sector: "Technology", industry: "Semiconductors", size: "Mega cap ($200B+)",
  market_cap: 4e12, price: 188.42, change_pct: 1.84, price_from_scan: true, scan_at: "2026-12-24T20:37:00+00:00",
  in_latest_scan: true, rules_version: "setups-v1", indexable: true, next_earnings: "2027-02-25",
  checks: [
    { id: "pullback", name: "Pullback in uptrend", summary: "An uptrend that has dipped.", matched: true, passed: 4, total: 4,
      rules: [{ label: "Above the 50-day average", passed: true, value: "+8.0%" }] },
    { id: "coiled", name: "Coiled near high", summary: "Quiet.", matched: false, passed: 2, total: 3, rules: [] },
  ],
  matched: [{ id: "pullback", name: "Pullback in uptrend" }],
  records: [{ id: "pullback", name: "Pullback in uptrend", summary: "s", picks: 560, matured: 532, enough_data: true,
    avg_return_5d: 1.7, avg_vs_spy_5d: 1.5, up_rate: 53, hit_rate: 30, worst_5pct: -9.8, dip_median: -3.5, first_day: "2026-09-24" }],
  past: [
    { day: "2026-12-24", setup: "pullback", setup_name: "Pullback in uptrend", price: 188.42, matured: false, return_5d: null, vs_spy_5d: null, dip_5d: null },
    { day: "2026-12-09", setup: "coiled", setup_name: "Coiled near high", price: 181.1, matured: true, return_5d: -2.1, vs_spy_5d: -1.6, dip_5d: -4 },
  ],
  own: { picks: 2, matured: 1, up: 0, avg_return_5d: -2.1, first_day: "2026-12-09", last_day: "2026-12-24" },
  condition: { available: true, condition: "risk_off", label: "Risk-off" },
  sector_strength: { etf: "XLK", label: "Tech", vs_spy_20d: 1.2, rank: 3, count: 11 },
  related: { sector: ["AMD"], setup: ["META"] },
  generated_at: null,
};

describe("public ticker page", () => {
  it("shows the setup check, the setup record and past setups with losers, never the score", () => {
    render(<TickerPageView page={page} asked="NVDA" missing={false} />);
    expect(screen.getByRole("heading", { level: 1 }).textContent).toContain("NVDA");
    expect(screen.getByTestId("ticker-setup-check").textContent).toContain("✓ Pullback in uptrend");
    expect(screen.getByTestId("ticker-setup-check").textContent).toContain("Coiled near high: 2 of 3");
    expect(screen.getByTestId("ticker-setup-record").textContent).toContain("+1.5%");
    const past = screen.getByTestId("ticker-past-setups").textContent ?? "";
    expect(past).toContain("pending");
    expect(past).toContain("-2.1%");
    expect(document.body.textContent).not.toMatch(/HSF Score \d/);
    expect(screen.getByRole("link", { name: "AMD" }).getAttribute("href")).toBe("/ticker/AMD");
    expect(screen.getByRole("link", { name: /See the full NVDA page/ }).getAttribute("href")).toBe("/signup?next=%2Fstocks%2FNVDA");
  });

  it("says when a stock is unknown", () => {
    render(<TickerPageView page={null} asked="ZZZZ" missing />);
    expect(document.body.textContent).toContain("We don't have that stock.");
  });

  it("index groups stocks by today's setup and by sector", () => {
    render(<TickerIndexView index={{ count: 2, scan_at: null, generated_at: null, tickers: [
      { ticker: "NVDA", picks: 4, sector: "Technology", today: ["pullback"] },
      { ticker: "XOM", picks: 2, sector: "Energy", today: [] },
    ] }} />);
    expect(screen.getByTestId("ticker-index-today").textContent).toContain("Pullback in uptrend");
    expect(screen.getAllByRole("link", { name: "XOM" })[0]!.getAttribute("href")).toBe("/ticker/XOM");
  });
});
