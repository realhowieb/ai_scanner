import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { HsfCallback } from "@/app/login/hsf/HsfCallback";

let search = new URLSearchParams();
vi.mock("next/navigation", () => ({ useSearchParams: () => search, useRouter: () => ({ replace: vi.fn(), push: vi.fn() }), usePathname: () => "/" }));

const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
let fetchMock: ReturnType<typeof vi.fn>;

beforeEach(() => {
  search = new URLSearchParams({ code: "oauth-code", state: "s1" });
  fetchMock = vi.fn();
  vi.stubGlobal("fetch", fetchMock);
});
afterEach(() => vi.unstubAllGlobals());

describe("Sign in with HS Finest: an existing account confirms with the emailed code", () => {
  it("asks for the code, sends only digits, and keeps the form for a wrong code", async () => {
    fetchMock
      .mockResolvedValueOnce(json({ status: "confirm_email", email: "pro@example.com", next: "/watchlists" }))
      .mockResolvedValueOnce(json({ detail: "That code isn't right." }, 400));
    render(<HsfCallback terms />);
    expect(await screen.findByText("Confirm it's you")).toBeInTheDocument();
    expect(screen.getByText("pro@example.com")).toBeInTheDocument();
    const input = screen.getByLabelText("Code from the email");
    const submit = screen.getByRole("button", { name: "Connect and sign in" });
    expect(submit).toBeDisabled();
    fireEvent.change(input, { target: { value: "12a3 456" } });
    expect(input).toHaveValue("123456");
    fireEvent.click(submit);
    expect(await screen.findByRole("alert")).toHaveTextContent("That code isn't right.");
    expect(fetchMock.mock.calls[1]![0]).toBe("/api/auth/hsf/connect");
    expect(JSON.parse(fetchMock.mock.calls[1]![1].body)).toEqual({ code: "123456" });
    expect(screen.getByLabelText("Code from the email")).toBeInTheDocument();
  });

  it("a used-up code sends them back to start again", async () => {
    fetchMock
      .mockResolvedValueOnce(json({ status: "confirm_email", email: "pro@example.com", next: "/today" }))
      .mockResolvedValueOnce(json({ detail: "This confirmation has expired. Sign in with HS Finest again for a new code." }, 410));
    render(<HsfCallback terms />);
    fireEvent.change(await screen.findByLabelText("Code from the email"), { target: { value: "000000" } });
    fireEvent.click(screen.getByRole("button", { name: "Connect and sign in" }));
    await waitFor(() => expect(screen.queryByLabelText("Code from the email")).not.toBeInTheDocument());
    expect(screen.getByRole("alert")).toHaveTextContent("expired");
    expect(screen.getByRole("link", { name: "Try again" })).toHaveAttribute("href", "/api/auth/hsf/start");
  });
});
