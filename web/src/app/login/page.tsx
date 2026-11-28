import type { Metadata } from "next";
import { Suspense } from "react";

import { LoginAside } from "./LoginAside";
import { hsfSignInEnabled } from "@/server/hsfSso";

import { LoginForm } from "./LoginForm";

export const metadata: Metadata = { title: "Sign in" };

export default function LoginPage() {
  return (
    <main className="auth-split">
      <LoginAside />
      <div className="center auth-main">
        <Suspense>
          <LoginForm hsf={hsfSignInEnabled()} />
        </Suspense>
      </div>
    </main>
  );
}
