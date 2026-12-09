import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";

import { AppHub } from "@/features/AppHub";
import { SalesDemo, signupUrl } from "@/features/SalesDemo";
import { sanitizeUsage } from "@/lib/usageAnalytics";

import { jsonResponse } from "./helpers";

afterEach(() => vi.unstubAllGlobals());

const DEMO = {
  area: "Palo Alto, CA", trade: "pos", trade_label: "POS & payments", count: 143, route_miles: 0.6,
  leads: [
    { id: "node/1", name: "Palo Alto Sol", category: "Restaurant", address: "408 California Ave", pitch: "Tableside payments", opener: "Hi, I work with a lot of restaurants around here." },
    { id: "node/2", name: "Classico Gelato", category: "Ice cream", address: "435 Hamilton Ave", pitch: "", opener: "Hi there." },
  ],
  route: ["node/2", "node/1"],
};

it("shows real leads, an opener each and the first stops, then the free trial for that trade", async () => {
  const fetchMock = vi.fn(async () => jsonResponse(DEMO));
  vi.stubGlobal("fetch", fetchMock);
  render(<SalesDemo />);
  await userEvent.selectOptions(screen.getByLabelText("What you sell"), "pos");
  await userEvent.type(screen.getByLabelText("Where"), "Palo Alto, CA");
  await userEvent.click(screen.getByRole("button", { name: "Show me my leads" }));
  expect(await screen.findByText("Palo Alto Sol")).toBeTruthy();
  expect(screen.getByText(/businesses in Palo Alto, CA/).textContent).toContain("143 businesses in Palo Alto, CA for POS & payments");
  expect(screen.getByText("“Hi, I work with a lot of restaurants around here.”")).toBeTruthy();
  expect(screen.getByText(/Classico Gelato → Palo Alto Sol/)).toBeTruthy();
  const trial = screen.getByRole("link", { name: /Get all 143/ });
  expect(trial.getAttribute("href")).toBe(signupUrl("pos"));
  expect(trial.getAttribute("href")).toContain("signup=1&trade=pos");
  const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
  expect(url).toBe("/api/sales-demo/demo");
  expect(JSON.parse(init.body as string)).toEqual({ trade: "pos", area: "Palo Alto, CA" });
});

it("says what went wrong (a city it can't find, too many tries)", async () => {
  vi.stubGlobal("fetch", vi.fn(async () => jsonResponse({ detail: "Couldn't find “Nowhere”." }, 422)));
  render(<SalesDemo />);
  await userEvent.type(screen.getByLabelText("Where"), "Nowhere");
  await userEvent.click(screen.getByRole("button", { name: "Show me my leads" }));
  expect((await screen.findByRole("alert")).textContent).toBe("Couldn't find “Nowhere”.");
});

it("chat: a suggested question gets an answer, with what they tried in the demo sent along", async () => {
  const fetchMock = vi.fn(async (url: string) => (url.endsWith("/demo") ? jsonResponse(DEMO) : jsonResponse({ reply: "Yes: $29 a month after a 7-day free trial." })));
  vi.stubGlobal("fetch", fetchMock);
  render(<SalesDemo />);
  await userEvent.type(screen.getByLabelText("Where"), "Palo Alto, CA");
  await userEvent.click(screen.getByRole("button", { name: "Show me my leads" }));
  await screen.findByText("Palo Alto Sol");
  await userEvent.click(screen.getByRole("button", { name: "What does it cost?" }));
  const log = screen.getByRole("log");
  expect(await within(log).findByText("Yes: $29 a month after a 7-day free trial.")).toBeTruthy();
  const body = JSON.parse((fetchMock.mock.calls[1] as unknown as [string, RequestInit])[1].body as string);
  expect(body.messages).toEqual([{ role: "user", content: "What does it cost?" }]);
  expect(body.context).toBe("POS & payments in Palo Alto, CA: 143 businesses found");
});

it("the hsfinest.com home page leads with the demo", () => {
  render(<AppHub />);
  expect(screen.getByRole("heading", { name: "See your leads in 30 seconds." })).toBeTruthy();
  expect(screen.getByRole("link", { name: "Find my leads free" }).getAttribute("href")).toBe("#try");
});

it("analytics keeps the trade but never the city typed", () => {
  const out = sanitizeUsage({ uuid: "u", event: "sales_demo_run", properties: { trade: "pos", area: "Palo Alto, CA", audience: "rep", token: "t" } } as never);
  expect(out?.properties).toMatchObject({ trade: "pos", audience: "rep" });
  expect(out?.properties).not.toHaveProperty("area");
  expect(sanitizeUsage({ uuid: "u", event: "sales_demo_run", properties: { trade: "<script>" } } as never)?.properties).not.toHaveProperty("trade");
});
