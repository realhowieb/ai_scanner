import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

vi.mock("@/features/Landing", () => ({ PublicHeader: () => null, PublicFooter: () => null, useLandingVisit: () => {} }));

import { MarketDayIndexView, MarketDayView } from "@/features/MarketDayPage";
import { longDay } from "@/lib/format";
import type { Schemas } from "@/api/client";

const pick = (ticker: string, r5: number | null) => ({
  ticker, price: 50, matured: r5 != null, return_5d: r5, vs_spy_5d: r5 == null ? null : r5 - 5.8, dip_5d: r5 == null ? null : -2, live: false,
});
const picks = [14.7, 14.1, 13, 9, 8, 7, 6, -3.4, -5.5, -14.3].map((v, i) => pick(`T${i}`, v));

const page: Schemas["PublicMarketDay"] = {
  day: "2026-12-15", rules_version: "setups-v1",
  condition: { available: true, condition: "trending_up", label: "Trending up" },
  indexes: [{ ticker: "SPY", close: 606, chg_pct: 0.4 }, { ticker: "IWM", close: 240, chg_pct: -0.2 }],
  setups: [
    { id: "pullback", name: "Pullback in uptrend", summary: "An uptrend that has dipped.", count: 10, matured: 10, up: 7, beat_spy: 7,
      avg_return_5d: 4.9, avg_vs_spy_5d: -0.9, picks },
    { id: "gap_and_go", name: "Gap and go", summary: "Gaps up.", count: 1, matured: 0, up: 0, beat_spy: 0, avg_return_5d: null,
      avg_vs_spy_5d: null, picks: [pick("NET", null)] },
  ],
  picks: 11, stocks: 11, matured: 10, beat_spy: 7, trailed_spy: 3, backfilled: true, live_since: "2026-12-24",
  previous_day: "2026-12-12", next_day: "2026-12-16", week: "2026-W51", generated_at: null,
};

describe("public market day page", () => {
  it("shows each setup with winners and the weakest picks, the backfill note and day links, never the score", () => {
    render(<MarketDayView page={page} />);
    expect(screen.getByRole("heading", { level: 1 }).textContent).toBe("Stock setups for Tuesday, December 15, 2026");
    const cards = screen.getAllByTestId("market-day-setup");
    expect(cards).toHaveLength(2);
    expect(cards[0]!.textContent).toContain("T0");
    expect(cards[0]!.textContent).toContain("-14.3%");
    expect(cards[0]!.textContent).not.toContain("T4");
    fireEvent.click(screen.getByRole("button", { name: "Show all 10" }));
    expect(cards[0]!.textContent).toContain("T4");
    expect(cards[1]!.textContent).toContain("pending");
    expect(screen.getByTestId("market-day-backfilled").textContent).toContain("Thursday, December 24, 2026");
    expect(screen.getByTestId("market-day-summary").textContent).toContain("7 beat SPY");
    expect(screen.getByRole("link", { name: /Dec 12/ }).getAttribute("href")).toBe("/market/2026-12-12");
    expect(screen.getByRole("link", { name: "weekly recap 2026-W51" }).getAttribute("href")).toBe("/weekly/2026-W51");
    expect(screen.getByRole("link", { name: "T0" }).getAttribute("href")).toBe("/ticker/T0");
    expect(document.body.textContent).not.toMatch(/HSF Score \d/);
  });

  it("lists days by month in the index", () => {
    render(<MarketDayIndexView index={{ count: 2, live_since: null, generated_at: null,
      days: [{ day: "2026-12-15", picks: 72, matured: 72, live: 0 }, { day: "2026-11-28", picks: 10, matured: 10, live: 0 }] }} />);
    expect(screen.getAllByTestId("market-index-month").map((m) => m.querySelector("h2")?.textContent)).toEqual(["December 2026", "November 2026"]);
    expect(screen.getByRole("link", { name: /Dec 15/ }).getAttribute("href")).toBe("/market/2026-12-15");
  });

  it("formats the day in full", () => {
    expect(longDay("2026-12-15")).toBe("Tuesday, December 15, 2026");
  });
});
