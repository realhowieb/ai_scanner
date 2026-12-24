// Risk tools: stop by setup, ADR check, past dips and size cap on the trade plan; open risk in the Journal.
import { render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { OpenRisk } from "@/features/JournalView";
import { StockView } from "@/features/StockView";

import { stockDetail } from "./fixtures";
import { jsonResponse } from "./helpers";

vi.mock("next/navigation", () => ({
  useSearchParams: () => new URLSearchParams(),
  useRouter: () => ({ replace: vi.fn(), push: vi.fn(), back: vi.fn() }),
  usePathname: () => "/",
}));

let handler: (path: string, url: URL) => unknown = () => undefined;
beforeEach(() => {
  localStorage.clear();
  vi.stubGlobal("fetch", vi.fn(async (input: Request | string) => {
    const r = typeof input === "string" ? new Request(new URL(input, "http://localhost")) : input;
    const url = new URL(r.url);
    const out = handler(url.pathname.replace(/^\/api\/(hsf|public)/, ""), url);
    return out === undefined ? jsonResponse({ detail: "Not Found" }, 404) : jsonResponse(out);
  }));
});
afterEach(() => vi.unstubAllGlobals());

const plan = {
  ticker: "AAA", entry: 184.2, entry_source: "scan", scan_price: 184.2, stop: 179.4, stop_pct: 2.6, targets: [191.4, 198.6],
  target_r: [1.5, 3], risk_per_share: 4.8, shares: 13, risk_budget: 100, shares_by_risk: 20, capped_by_position: true,
  max_position_pct: 25, position_pct_of_account: 23.9, risk_if_stopped: 62.4, adr: 6.9, stop_adr: 0.7,
  stop_rule: { source: "setup", setup: "breakout", setup_name: "Breakout", level: 180.1, rule: "under the 20-day high it broke out from", setup_stop_pct: 2.6 },
  setup_dips: { id: "breakout", name: "Breakout", matured: 330, dip_median: -2.3, dip_4_rate: 35, dip_8_rate: 14, winner_dip_p80: -2.6 },
  warnings: ["This stop is 0.7x the average daily range ($6.90): an ordinary day's swing could stop you out."],
};

describe("trade plan risk tools", () => {
  it("shows the setup stop, ADR check, capped size and past dips, and sends max in one stock", async () => {
    const seen: URL[] = [];
    handler = (p, url) => { if (p.endsWith("/plan")) { seen.push(url); return plan; } return undefined; };
    render(<StockView s={stockDetail()} premium={false} pro />);
    expect(await screen.findByTestId("plan-stop-rule")).toHaveTextContent("Breakout");
    expect(screen.getByTestId("plan-stop-rule")).toHaveTextContent("under the 20-day high it broke out from ($180.10)");
    expect(screen.getByTestId("plan-stop-adr")).toHaveTextContent("0.7× ADR");
    expect(screen.getByTestId("plan-shares")).toHaveTextContent("13");
    expect(screen.getByTestId("plan-shares")).toHaveTextContent("risks $62.40 if stopped");
    expect(screen.getByTestId("plan-capped")).toHaveTextContent("would allow 20 shares");
    expect(screen.getByTestId("plan-dips")).toHaveTextContent("typical −2.3%");
    expect(screen.getByTestId("plan-dips")).toHaveTextContent("35% dipped 4% or more");
    expect(screen.getByLabelText("Max in one stock (%)")).toHaveValue("25");
    expect(seen[0]!.searchParams.get("max_position_pct")).toBe("25");
  });
});

describe("journal open risk", () => {
  it("totals the risk as a share of the saved account size and flags trades without a stop", () => {
    localStorage.setItem("hsf.planPrefs", JSON.stringify({ size: 20_000, risk: 1, maxPos: 25 }));
    render(<OpenRisk summary={{ open_risk: 233, open_without_stop: 1 }} openCount={3} />);
    const line = screen.getByTestId("journal-open-risk");
    expect(line).toHaveTextContent("$233");
    expect(line).toHaveTextContent("1.2% of a $20,000");
    expect(line).toHaveTextContent("1 open trade has no stop");
  });

  it("renders nothing without open trades", () => {
    const { container } = render(<OpenRisk summary={{}} openCount={0} />);
    expect(container).toBeEmptyDOMElement();
  });
});
