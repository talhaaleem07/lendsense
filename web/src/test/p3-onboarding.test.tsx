import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import axe from "axe-core";
import { describe, expect, it, vi } from "vitest";
import { AdminUsersView } from "@/components/AdminUsersView";
import { LoginView } from "@/components/LoginView";
import { TokenPasswordView } from "@/components/TokenPasswordView";
import { server } from "@/test/setup";

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), refresh: vi.fn() }),
  useSearchParams: () => new URLSearchParams(),
  usePathname: () => "/login",
}));

describe("P3 Web Onboarding, Recovery, and Admin Users", () => {
  it("TokenPasswordView strips token from URL, validates policy live, submits accept-invite, and passes axe", async () => {
    window.history.replaceState(null, "", "/accept-invite?token=TestInviteToken1234567890");
    let capturedBody: unknown = null;
    server.use(
      http.post("/api/bff/auth/accept-invite", async ({ request }) => {
        capturedBody = await request.json();
        return HttpResponse.json({ message: "Account activated. You can now sign in." });
      }),
    );

    const { container } = render(<TokenPasswordView mode="invite" />);
    expect(window.location.search).toBe("");

    fireEvent.change(screen.getByLabelText(/^New password/i), {
      target: { value: "ValidPass#26" },
    });
    fireEvent.change(screen.getByLabelText(/Confirm new password/i), {
      target: { value: "ValidPass#26" },
    });

    const results = await axe.run(container);
    expect(results.violations).toEqual([]);

    fireEvent.click(screen.getByRole("button", { name: /Activate account/i }));
    await waitFor(() => {
      expect(screen.getByRole("status")).toHaveTextContent("Account activated");
    });
    expect(capturedBody).toEqual({
      token: "TestInviteToken1234567890",
      new_password: "ValidPass#26",
    });
  });

  it("LoginView Forgot password? submits enumeration-safe reset request and passes axe", async () => {
    server.use(
      http.get("/api/bff/health", () =>
        HttpResponse.json({
          status: "ok",
          model_loaded: true,
          artifacts_verified: true,
          demo_mode: true,
          checkpoint_backend: "memory",
          policy_version: "v1",
          model_version: "xgb",
          calibrator_version: "iso",
          generation_model: "gemini",
          embedding_model: "emb",
        }),
      ),
      http.post("/api/bff/auth/forgot-password", () =>
        HttpResponse.json({
          message: "If an active account matches that email, a password reset link has been sent.",
        }),
      ),
    );

    const { container } = render(<LoginView maxWaitMs={100} />);
    fireEvent.click(screen.getByRole("button", { name: /Forgot password\?/i }));
    fireEvent.change(screen.getByLabelText(/Account email/i), {
      target: { value: "officer1@example.test" },
    });

    const results = await axe.run(container);
    expect(results.violations).toEqual([]);

    fireEvent.click(screen.getByRole("button", { name: /Send reset link/i }));
    await waitFor(() => {
      expect(screen.getByRole("status")).toHaveTextContent("If an active account matches");
    });
  });

  it("AdminUsersView renders directory, invites staff, confirms deactivation, and passes axe", async () => {
    const initialUser = {
      officer_id: "USR-01",
      email: "officer1@example.test",
      full_name: "Officer One",
      role: "officer",
      status: "active",
      active: true,
      invited_at: null,
      last_login_at: "2026-12-23T10:00:00+00:00",
      created_at: "2026-12-20T10:00:00+00:00",
    };

    server.use(
      http.get("/api/bff/admin/users", () =>
        HttpResponse.json({ items: [initialUser], total: 1 }),
      ),
      http.post("/api/bff/admin/users", () =>
        HttpResponse.json(
          {
            officer_id: "USR-02",
            email: "invited@example.test",
            full_name: "Invited Staff",
            role: "senior_officer",
            status: "invited",
            active: false,
            invited_at: "2026-12-23T11:00:00+00:00",
            last_login_at: null,
            created_at: "2026-12-23T11:00:00+00:00",
          },
          { status: 201 },
        ),
      ),
      http.post("/api/bff/admin/users/USR-01/deactivate", () =>
        HttpResponse.json({ ...initialUser, status: "disabled", active: false }),
      ),
    );

    const { container } = render(<AdminUsersView />);
    await waitFor(() => {
      expect(screen.getByText("officer1@example.test")).toBeInTheDocument();
    });

    const results = await axe.run(container);
    expect(results.violations).toEqual([]);

    fireEvent.click(screen.getByRole("button", { name: /Invite user/i }));
    fireEvent.change(screen.getByLabelText(/^Email/i), {
      target: { value: "invited@example.test" },
    });
    fireEvent.change(screen.getByLabelText(/Full name/i), {
      target: { value: "Invited Staff" },
    });
    fireEvent.click(screen.getByRole("button", { name: /Send invite/i }));

    await waitFor(() => {
      expect(screen.getByText("invited@example.test")).toBeInTheDocument();
    });

    fireEvent.click(screen.getAllByRole("button", { name: /^Deactivate$/i })[0]!);
    fireEvent.click(screen.getByRole("button", { name: /Confirm deactivate/i }));
    await waitFor(() => {
      expect(screen.getByText("disabled")).toBeInTheDocument();
    });
  });
});
