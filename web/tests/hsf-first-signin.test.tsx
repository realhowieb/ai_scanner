import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { LoginForm } from "@/app/login/LoginForm";
import { ForgotPasswordForm, SignupForm } from "@/features/AuthForms";

let search = new URLSearchParams();
vi.mock("next/navigation", () => ({ useSearchParams: () => search, useRouter: () => ({ replace: vi.fn(), push: vi.fn() }), usePathname: () => "/" }));
beforeEach(() => { search = new URLSearchParams(); vi.stubGlobal("fetch", vi.fn()); });
afterEach(() => vi.unstubAllGlobals());

describe("HS Finest is the way to sign in", () => {
  it("sign-in leads with HS Finest and keeps the old password one tap away", async () => {
    search = new URLSearchParams({ next: "/watchlists" });
    render(<LoginForm hsf />);
    expect(screen.getByRole("link", { name: "Sign in with HS Finest" })).toHaveAttribute("href", "/api/auth/hsf/start?next=%2Fwatchlists");
    expect(screen.getByText(/Had a Stock Scanner account\? Use the same email/)).toBeInTheDocument();
    expect(screen.queryByLabelText("Password")).not.toBeInTheDocument();
    expect(screen.queryByRole("link", { name: /Create a free account/ })).not.toBeInTheDocument();
    await userEvent.setup().click(screen.getByRole("button", { name: "Use my old Stock Scanner password" }));
    expect(screen.getByLabelText("Password")).toBeInTheDocument();
  });

  it("?mode=password opens the old sign-in straight away (for links already sent)", () => {
    search = new URLSearchParams({ mode: "password" });
    render(<LoginForm hsf />);
    expect(screen.getByLabelText("Password")).toBeInTheDocument();
  });

  it("without HS Finest configured, sign-in is unchanged", () => {
    render(<LoginForm />);
    expect(screen.getByLabelText("Password")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Create a free account/ })).toBeInTheDocument();
  });

  it("sign-up creates an HS Finest account, keeping the plan picked on Pricing", () => {
    search = new URLSearchParams({ plan: "pro" });
    render(<SignupForm hsf />);
    expect(screen.getByRole("link", { name: "Create your HS Finest account" })).toHaveAttribute("href", "/api/auth/hsf/start");
    expect(screen.getByText(/You picked/)).toBeInTheDocument();
    expect(screen.queryByLabelText("Password")).not.toBeInTheDocument();
  });

  it("forgot password points HS Finest accounts to accounts.hsfinest.com", () => {
    render(<ForgotPasswordForm hsf />);
    expect(screen.getByRole("link", { name: "Reset my HS Finest password" })).toHaveAttribute("href", "https://accounts.hsfinest.com/login/?app=scanner");
  });
});
