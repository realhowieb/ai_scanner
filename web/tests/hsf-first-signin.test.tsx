import { render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { LoginForm } from "@/app/login/LoginForm";
import { ForgotPasswordForm, SignupForm } from "@/features/AuthForms";

let search = new URLSearchParams();
vi.mock("next/navigation", () => ({ useSearchParams: () => search, useRouter: () => ({ replace: vi.fn(), push: vi.fn() }), usePathname: () => "/" }));
beforeEach(() => { search = new URLSearchParams(); vi.stubGlobal("fetch", vi.fn()); });
afterEach(() => vi.unstubAllGlobals());

describe("HS Finest is the way to sign in", () => {
  it("sign-in is HS Finest only: no old password form, not even with ?mode=password", () => {
    search = new URLSearchParams({ next: "/watchlists", mode: "password" });
    render(<LoginForm hsf />);
    expect(screen.getByRole("link", { name: "Sign in with HS Finest" })).toHaveAttribute("href", "/api/auth/hsf/start?next=%2Fwatchlists");
    expect(screen.getByText(/Had a Stock Scanner account\? Use the same email/)).toBeInTheDocument();
    expect(screen.queryByLabelText("Password")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /old Stock Scanner password/ })).not.toBeInTheDocument();
    expect(screen.queryByRole("link", { name: /Create a free account/ })).not.toBeInTheDocument();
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

  it("forgot password sends people to reset their HS Finest password", () => {
    render(<ForgotPasswordForm hsf />);
    expect(screen.getByRole("link", { name: "Reset my HS Finest password" })).toHaveAttribute("href", "https://accounts.hsfinest.com/login/?app=scanner");
    expect(screen.queryByLabelText("Email")).not.toBeInTheDocument();
  });
});
