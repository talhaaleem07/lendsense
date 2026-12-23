import axe from "axe-core";
import { describe, expect, it } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { mockRouter, server } from "@/test/setup";
import { LoginView } from "@/components/LoginView";
import { ChangePasswordView } from "@/components/ChangePasswordView";

const OK_HEALTH = {
  status: "ok" as const,
  model_loaded: true,
  artifacts_verified: true,
  demo_mode: true,
  checkpoint_backend: "postgres",
  policy_version: "v1.1",
  model_version: "xgboost_tuned_final",
  calibrator_version: "calibrator_isotonic",
  generation_model: "gemini-3.5-flash-lite",
  embedding_model: "gemini-embedding-2",
};

describe("P1 Email Login & ChangePasswordView", () => {
  it("validates email format on LoginView without enforcing password complexity", async () => {
    server.use(
      http.get("*/api/bff/health", () => HttpResponse.json(OK_HEALTH)),
      http.post("*/api/auth/login", () =>
        HttpResponse.json({
          officerId: "OFF-LEG",
          email: "legacy@example.test",
          fullName: "Legacy Officer",
          role: "officer",
          mustChangePassword: false,
          expiresAt: "2026-12-18T10:00:00Z",
        })
      )
    );

    const user = userEvent.setup();
    render(<LoginView />);
    await screen.findByText(/Policy v1\.1/i);

    await user.type(screen.getByLabelText(/^Email/i), "not-an-email");
    const pw = document.querySelector('input[name="password"]') as HTMLInputElement;
    await user.type(pw, "legacy-twenty-charpw");
    await user.click(screen.getByRole("button", { name: "Sign in" }));

    expect(screen.getAllByText("Please enter a valid email address.").length).toBeGreaterThan(0);

    await user.clear(screen.getByLabelText(/^Email/i));
    await user.type(screen.getByLabelText(/^Email/i), "legacy@example.test");
    await user.click(screen.getByRole("button", { name: "Sign in" }));

    await waitFor(() => {
      expect(mockRouter.replace).toHaveBeenCalledWith("/applications");
    });
  });

  it("validates live password checklist, maps server error codes, and passes axe", async () => {
    const { container } = render(<ChangePasswordView />);

    const results = await axe.run(container, {
      rules: { "color-contrast": { enabled: false } },
    });
    expect(results.violations).toEqual([]);

    const user = userEvent.setup();
    const cur = document.querySelector('input[name="current_password"]') as HTMLInputElement;
    const nw = document.querySelector('input[name="new_password"]') as HTMLInputElement;
    const cfm = document.querySelector('input[name="confirm_password"]') as HTMLInputElement;

    await user.type(cur, "ValidPass#1");
    await user.type(nw, "weak");
    await user.type(cfm, "weak");
    await user.click(screen.getByRole("button", { name: "Update password" }));
    expect(screen.getByText("Please satisfy all password requirements below.")).toBeInTheDocument();

    server.use(
      http.post("*/api/auth/change-password", () =>
        HttpResponse.json(
          {
            error: {
              code: "common_password",
              message: "Password is too common.",
              request_id: "req-cp1",
            },
          },
          { status: 422 }
        )
      )
    );

    await user.clear(nw);
    await user.clear(cfm);
    await user.type(nw, "Password1!");
    await user.type(cfm, "Password1!");
    await user.click(screen.getByRole("button", { name: "Update password" }));

    await screen.findByText(/too common/i);

    server.use(
      http.post("*/api/auth/change-password", () =>
        HttpResponse.json({
          changed: true,
          revoked: true,
          password_changed_at: "2026-12-23T10:00:00Z",
        })
      )
    );

    await user.clear(nw);
    await user.clear(cfm);
    await user.type(nw, "Unique#9Xy");
    await user.type(cfm, "Unique#9Xy");
    await user.click(screen.getByRole("button", { name: "Update password" }));

    await waitFor(() => {
      expect(mockRouter.replace).toHaveBeenCalledWith("/login?reason=password_changed");
    });
  });
});
