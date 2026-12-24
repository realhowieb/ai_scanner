import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { backLabel } from "@/components/AppShell";
import { StockView } from "@/features/StockView";

import { stockDetail } from "./fixtures";
import { jsonResponse } from "./helpers";

// The market badge loads its own data; these tests count the page's own requests.
vi.mock("@/features/MarketCondition", async (orig) => ({ ...(await orig<typeof import("@/features/MarketCondition")>()), MarketConditionBadge: () => null }));

vi.mock("next/navigation", () => ({
  useSearchParams: () => new URLSearchParams(),
  useRouter: () => ({ replace: vi.fn(), push: vi.fn(), back: vi.fn() }),
  usePathname: () => "/stocks/AAA",
}));

const fetchMock = vi.fn();
// Company-name lookups (lib/companyNames) are batched side requests, not part of what these tests count.
const urls = () => fetchMock.mock.calls.map((c) => new URL((c[0] as Request).url)).filter((u) => !u.pathname.endsWith("/v1/symbols/names"));
// The Historical card also asks /v1/outcomes/symbols/{ticker}, and the score history card
// /v1/stocks/{ticker}/score-history; these tests are about the plan and AI note, so those calls are
// answered here (404: an API without them) and never reach fetchMock. So are the Smart alerts
// card's /v1/alerts/rules and /v1/watchlists calls.
const outcomeCalls: string[] = [];
beforeEach(() => {
  fetchMock.mockReset();
  outcomeCalls.length = 0;
  vi.stubGlobal("fetch", (req: Request, ...rest: unknown[]) => {
    const path = new URL(req.url).pathname;
    if (path.includes("/v1/alerts/rules") || path.endsWith("/v1/watchlists")) {
      return Promise.resolve(jsonResponse({ detail: "Not Found" }, 404));
    }
    if (path.endsWith("/v1/scans/latest")) return Promise.resolve(jsonResponse({ scan_at: null, setups: [], total: 0 }));
    if (path.endsWith("/news") || path.endsWith("/filings")) return Promise.resolve(jsonResponse({ detail: "Not Found" }, 404));
    if (path.includes("/v1/outcomes/") || path.endsWith("/score-history")) {
      outcomeCalls.push(req.url);
      return Promise.resolve(jsonResponse({ detail: "Not Found" }, 404));
    }
    return fetchMock(req, ...rest);
  });
});
afterEach(() => vi.unstubAllGlobals());

const plan = { ticker: "AAA", entry: 12.5, stop: 12.0, stop_pct: 4, targets: [13.25, 14.0], target_r: [1.5, 3], risk_per_share: 0.5, shares: 200, risk_budget: 100 };

describe("Stock detail: trade plan and AI note", () => {
  it("Pro: loads the API's plan, and asks again with the user's account size and risk", async () => {
    fetchMock.mockImplementation(async () => jsonResponse(plan));
    const u = userEvent.setup();
    render(<StockView s={stockDetail()} premium={false} pro />);
    expect(await screen.findByText("$12.00")).toBeInTheDocument();
    expect(screen.getByText("(−4.0%)")).toBeInTheDocument();
    expect(screen.getByText("(3R)")).toBeInTheDocument();
    expect(Object.fromEntries(urls()[0]!.searchParams)).toEqual({ account_size: "10000", risk_pct: "1", max_position_pct: "25" });
    await u.clear(screen.getByLabelText("Risk per trade (%)"));
    await u.type(screen.getByLabelText("Risk per trade (%)"), "12");
    expect(screen.getByRole("button", { name: "Update" })).toBeDisabled();
    await u.clear(screen.getByLabelText("Risk per trade (%)"));
    await u.type(screen.getByLabelText("Risk per trade (%)"), "2");
    await u.click(screen.getByRole("button", { name: "Update" }));
    await waitFor(() => expect(urls()).toHaveLength(2));
    expect(urls()[1]!.searchParams.get("risk_pct")).toBe("2");
  });

  it("Pro: a name the plan can't use shows the API's reason", async () => {
    fetchMock.mockResolvedValue(jsonResponse({ detail: "That ticker isn't in the latest market scan." }, 404));
    render(<StockView s={stockDetail()} premium={false} pro />);
    expect(await screen.findByText("That ticker isn't in the latest market scan.")).toBeInTheDocument();
  });

  it("Free: the plan is locked and never requested; names outside the scan get no plan card", () => {
    const { unmount } = render(<StockView s={stockDetail()} premium={false} />);
    expect(screen.getByText("Trade plans are part of Pro")).toBeInTheDocument();
    unmount();
    render(<StockView s={stockDetail({ in_latest_scan: false, from_history: true })} premium={false} pro />);
    expect(screen.queryByRole("heading", { name: "Trade plan" })).not.toBeInTheDocument();
    expect(fetchMock).not.toHaveBeenCalled();
    expect(outcomeCalls).toEqual([]);            // Free: historical research is locked, so no evidence request
  });

  it("Premium: writes an AI note on request, and shows the daily limit message", async () => {
    fetchMock
      .mockResolvedValueOnce(jsonResponse({ ticker: "AAA", run_id: 1, snapshot_time: null, text: null }))
      .mockResolvedValueOnce(jsonResponse({ ticker: "AAA", run_id: 1, snapshot_time: null, text: "AAA leads on volume." }))
      .mockResolvedValueOnce(jsonResponse({ detail: "You've used today's AI notes." }, 429));
    const u = userEvent.setup();
    render(<StockView s={stockDetail({ in_latest_scan: true, has_setup: false })} premium aiNotes />);
    await waitFor(() => expect(urls()).toHaveLength(1));   // the saved-note check on load
    await u.click(screen.getByRole("button", { name: "Write AI note" }));
    expect(await screen.findByText("AAA leads on volume.")).toBeInTheDocument();
    expect(urls()[1]!.pathname).toBe("/api/hsf/v1/ai/notes/AAA");
    await u.click(screen.getByRole("button", { name: "Write it again" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("You've used today's AI notes.");
  });

  it("Premium: shows a note HSF already wrote without a click", async () => {
    fetchMock.mockResolvedValueOnce(jsonResponse({ ticker: "AAA", run_id: 1, snapshot_time: null, text: "Saved note.",
      auto: true, written_at: "2026-11-03T14:00:00+00:00" }));
    render(<StockView s={stockDetail({ in_latest_scan: true, has_setup: false })} premium aiNotes />);
    expect(await screen.findByText("Saved note.")).toBeInTheDocument();
    expect(screen.getByTestId("auto-written")).toHaveTextContent("Already written for the latest scan");
    expect(screen.getByRole("button", { name: "Write it again" })).toBeInTheDocument();
  });

  it("goes back to where the user came from", () => {
    render(<StockView s={stockDetail()} premium={false} />);
    expect(screen.getByRole("link", { name: "← Back to Scanner" })).toHaveAttribute("href", "/scanner");
    expect(screen.getByRole("button", { name: "Watch AAA" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Alert near $12.50" })).toBeInTheDocument();
    expect(backLabel("/watchlists?id=3")).toBe("Back to Watchlists");
    expect(backLabel("/scanner/custom")).toBe("Back to Custom scan");
    expect(backLabel("/today")).toBe("Back to Today");
    expect(backLabel("/stocks/MSFT")).toBe("Back to the previous stock");
    expect(backLabel(null)).toBeNull();
  });
});
