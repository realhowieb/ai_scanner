// Part D: setup record by market condition, the chip's condition line, and sector strength (context only).
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { ConditionLine, SetupRecordTable } from "@/features/NamedSetups";
import type { SetupRecord } from "@/features/NamedSetups";
import { SectorStrengthLine } from "@/features/SectorStrength";
import type { SectorStrength } from "@/features/SectorStrength";

import { jsonResponse } from "./helpers";

let handler: (path: string) => unknown = () => undefined;
beforeEach(() => {
  vi.stubGlobal("fetch", vi.fn(async (input: Request | string) => {
    const r = typeof input === "string" ? new Request(new URL(input, "http://localhost")) : input;
    const out = handler(new URL(r.url).pathname.replace(/^\/api\/(hsf|public)/, ""));
    return out === undefined ? jsonResponse({ detail: "Not Found" }, 404) : jsonResponse(out);
  }));
});
afterEach(() => vi.unstubAllGlobals());

const split = (tu: [number, number | null, boolean], ch: [number, number | null, boolean], ro: [number, number | null, boolean]) => [
  { condition: "trending_up", label: "Trending up", picks: tu[0], matured: tu[0], avg_vs_spy_5d: tu[1], enough_data: tu[2] },
  { condition: "choppy", label: "Choppy", picks: ch[0], matured: ch[0], avg_vs_spy_5d: ch[1], enough_data: ch[2] },
  { condition: "risk_off", label: "Risk-off", picks: ro[0], matured: ro[0], avg_vs_spy_5d: ro[1], enough_data: ro[2] },
];
const coiled = {
  id: "coiled", name: "Coiled near high", summary: "s", rules: ["a"], picks: 617, matured: 617, pending: 0, recomputed: 0,
  enough_data: true, avg_vs_spy_5d: -0.4, by_condition: split([100, 2.45, true], [12, null, false], [449, -1.07, true]),
};
const record = { rules_version: "setups-v1", min_picks: 30, hit_threshold_pct: 4, horizon_days: 5, setups: [coiled] } as unknown as SetupRecord;

describe("setup record by market condition", () => {
  it("toggles to the condition table, with too few yet under the minimum", async () => {
    const u = userEvent.setup();
    render(<SetupRecordTable record={record} />);
    await u.click(screen.getByRole("button", { name: "By market condition" }));
    const t = screen.getByTestId("setup-record-by-condition");
    expect(t).toHaveTextContent("Trending up");
    expect(t).toHaveTextContent("+2.5 (100)");
    expect(t).toHaveTextContent("too few yet (12)");
    expect(t).toHaveTextContent("−1.1 (449)");
  });

  it("the chip line names today's condition and the other conditions with enough picks", async () => {
    handler = (p) => (p === "/v1/market/condition" ? { available: true, condition: "risk_off", label: "Risk-off", rule: "x" } : undefined);
    render(<ConditionLine row={coiled as never} />);
    const line = await screen.findByTestId("setup-condition-line");
    expect(line).toHaveTextContent("In Risk-off markets, past Coiled near high picks averaged −1.1 vs SPY over 5 days (449 picks).");
    expect(line).toHaveTextContent("Trending up: +2.5 (100).");
    expect(line).not.toHaveTextContent("Choppy:");
  });
});

describe("sector strength", () => {
  const data = { available: true, lookback: 20, count: 11, sectors: [
    { sector: "Technology", etf: "XLK", label: "Tech", return_20d: 4, vs_spy_20d: 3.1, rank: 2 },
  ] } as SectorStrength;
  it("shows the stock's sector ETF vs SPY and its rank", () => {
    render(<SectorStrengthLine sector="Technology" data={data} />);
    expect(screen.getByTestId("sector-strength")).toHaveTextContent("XLK +3.1% vs SPY over 20 days · 2nd of 11 sectors");
  });
  it("shows nothing for an unmapped sector", () => {
    const { container } = render(<SectorStrengthLine sector="ETF" data={data} />);
    expect(container).toBeEmptyDOMElement();
  });
});
