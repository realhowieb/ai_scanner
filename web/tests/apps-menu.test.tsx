import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { AppShell } from "@/components/AppShell";
import { HSF_APPS } from "@/lib/hsfApps";
import { SessionProvider } from "@/session/SessionProvider";

import { me } from "./fixtures";
import { jsonResponse } from "./helpers";

vi.mock("next/navigation", () => ({
  useSearchParams: () => new URLSearchParams(),
  useRouter: () => ({ replace: vi.fn(), push: vi.fn(), back: vi.fn() }),
  usePathname: () => "/today",
}));
beforeEach(() => vi.stubGlobal("fetch", vi.fn(async () => jsonResponse([]))));
afterEach(() => vi.unstubAllGlobals());

describe("HS Finest apps menu", () => {
  it("lists every app once, each opening an HS Finest site over https", () => {
    const keys = HSF_APPS.map((a) => a.key);
    expect(new Set(keys).size).toBe(keys.length);
    for (const a of HSF_APPS) {
      expect(new URL(a.href).protocol).toBe("https:");
      expect(new URL(a.href).hostname.endsWith("hsfinest.com")).toBe(true);
    }
  });

  it("opens from the top bar with the other apps and the HS Finest account", async () => {
    const u = userEvent.setup();
    render(<SessionProvider initialMe={me("pro")}><AppShell><p>Body</p></AppShell></SessionProvider>);
    await u.click(screen.getByRole("button", { name: "Apps" }));
    const menu = await screen.findByRole("menu"); // Radix names the menu after its button ("Apps")
    expect(menu).toHaveTextContent("HS Finest apps · one sign-in");
    expect(within(menu).getByRole("menuitem", { name: /FirstKnock/ })).toHaveAttribute("href", "https://firstknock.hsfinest.com/today/");
    expect(within(menu).getByRole("menuitem", { name: /Payday/ })).toHaveAttribute("href", "https://payday.hsfinest.com/");
    expect(within(menu).getByRole("menuitem", { name: /Closer/ })).toHaveAttribute("href", "https://closer.hsfinest.com/");
    expect(within(menu).getByRole("menuitem", { name: /Miles/ })).toHaveTextContent("Miles, expenses & tolls");
    expect(within(menu).queryByRole("menuitem", { name: /TollGuard/ })).not.toBeInTheDocument();  // reps use Miles' Tolls tab
    expect(within(menu).getByRole("menuitem", { name: /Stock Scanner/ })).toHaveTextContent("You're here");
    expect(within(menu).getByRole("menuitem", { name: /Your HS Finest account/ })).toHaveAttribute("href", "https://accounts.hsfinest.com/");
    await u.keyboard("{Escape}");
    expect(screen.queryByRole("menu")).not.toBeInTheDocument();
  });
});
