import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import { SetupChips, SetupRecordTable } from "@/features/NamedSetups";
import type { SetupRecord } from "@/features/NamedSetups";

const record: SetupRecord = {
  rules_version: "setups-v1", min_picks: 30, hit_threshold_pct: 4, horizon_days: 5,
  setups: [
    { id: "pullback", name: "Pullback in uptrend", summary: "s", rules: ["Above the 50-day average"], picks: 602, matured: 560, pending: 42,
      recomputed: 560, enough_data: true, hit_rate: 53.4, avg_return_5d: 1.7, median_return_5d: 1.8, avg_vs_spy_5d: 1.42, up_rate: 58.6, worst_5pct: -11.3, worst: -34.6 },
    { id: "oversold_bounce", name: "Oversold bounce", summary: "s", rules: ["RSI dipped"], picks: 12, matured: 10, pending: 2,
      recomputed: 0, enough_data: false },
  ],
};

describe("named setups", () => {
  it("shows the record per setup, and only the count when there are too few picks", () => {
    render(<SetupRecordTable record={record} />);
    expect(screen.getByRole("rowheader", { name: "Pullback in uptrend" })).toBeTruthy();
    expect(screen.getByText("+1.4%")).toBeTruthy();
    expect(screen.getByText("Too early (10 of 30)")).toBeTruthy();
    expect(screen.getByText(/rebuilt from saved scans/)).toBeTruthy();
  });

  it("a chip opens the rule checklist with each number and the setup's record", async () => {
    render(<SetupChips ticker="AMZN" record={record} setups={[{ id: "pullback", name: "Pullback in uptrend", summary: "An uptrend that dipped.", matched: true,
      rules: [{ label: "Above the 50-day average", passed: true, value: "+4.0% vs 50-day" }, { label: "Up over the last 20 days", passed: true, value: "+8.0% over 20 days" }] }]} />);
    await userEvent.click(screen.getByRole("button", { name: /Pullback in uptrend: show the rules for AMZN/ }));
    expect(screen.getByText("+4.0% vs 50-day")).toBeTruthy();
    expect(screen.getByText(/Above the 50-day average/)).toBeTruthy();
    expect(screen.getByText(/reached \+4% in/)).toBeTruthy();
  });
});
