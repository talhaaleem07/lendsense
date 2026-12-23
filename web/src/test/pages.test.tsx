import { describe, expect, it, vi } from "vitest";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { FAKE_TIMER_OPTIONS, flushMicrotasksAndIO, mockRouter, server, setMockNavigation } from "@/test/setup";
import { LoginView } from "@/components/LoginView";
import { ApplicationsListView } from "@/components/ApplicationsListView";
import { ServerWakingProvider } from "@/components/ServerWaking";
import { AppShell } from "@/components/AppShell";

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

function makeAppItem(overrides: Record<string, unknown> = {}) {
  return {
    application_id: "APP-0001TEST",
    status: "pending_review",
    full_name: "Nadia Tahir",
    employer_name: "Northwind Test Software",
    designation: "Analyst",
    employment_years: 3.5,
    declared_monthly_income: 120000,
    requested_loan_amount: 450000,
    loan_term_months: 24,
    client_reference: null,
    created_by: "OFF-01",
    created_at: "2026-12-18T08:00:00Z",
    updated_at: "2026-12-18T08:05:00Z",
    latest_document_version: 1,
    latest_zone: "low",
    latest_recommendation: "approve_eligible",
    requires_second_review: false,
    ...overrides,
  };
}

describe("LoginView, ServerWaking, ApplicationsListView, and Session Expiry", () => {
  it("logs in successfully, toggles password visibility, and never touches localStorage/sessionStorage", async () => {
    const lsSpy = vi.spyOn(Storage.prototype, "setItem");
    setMockNavigation({ pathname: "/login", search: "?next=/applications/APP-42" });

    server.use(
      http.get("*/api/bff/health", () => HttpResponse.json(OK_HEALTH)),
      http.post("*/api/auth/login", () =>
        HttpResponse.json({
          officerId: "OFF-01",
          email: "officer1@example.test",
          fullName: "Officer One",
          role: "officer",
          mustChangePassword: false,
          expiresAt: "2026-12-18T10:00:00Z",
        })
      )
    );

    const user = userEvent.setup();
    render(<LoginView />);

    await screen.findByText(/Policy v1\.1/i);
    await user.type(screen.getByLabelText(/^Email/i), "officer1@example.test");
    const pwInput = document.querySelector('input[name="password"]') as HTMLInputElement;
    expect(pwInput.type).toBe("password");
    await user.type(pwInput, "test-only-password-123");

    await user.click(screen.getByRole("button", { name: "Show password" }));
    expect(pwInput.type).toBe("text");
    await user.click(screen.getByRole("button", { name: "Hide password" }));
    expect(pwInput.type).toBe("password");

    await user.click(screen.getByRole("button", { name: "Sign in" }));

    await waitFor(() => {
      expect(mockRouter.replace).toHaveBeenCalledWith("/applications/APP-42");
    });
    expect(lsSpy).not.toHaveBeenCalled();
    lsSpy.mockRestore();
  });

  it("shows generic failure on 401 and disables sign-in with live Retry-After countdown on 429", async () => {
    vi.useFakeTimers(FAKE_TIMER_OPTIONS);
    let attempt = 0;

    server.use(
      http.get("*/api/bff/health", () => HttpResponse.json(OK_HEALTH)),
      http.post("*/api/auth/login", () => {
        attempt += 1;
        if (attempt === 1) {
          return HttpResponse.json(
            {
              error: {
                code: "unauthorized",
                message: "Invalid email or password.",
                request_id: "req-1",
              },
            },
            { status: 401 }
          );
        }
        return HttpResponse.json(
          {
            error: {
              code: "rate_limited",
              message: "Locked",
              request_id: "req-2",
            },
          },
          { status: 429, headers: { "Retry-After": "3" } }
        );
      })
    );

    render(<LoginView />);
    await act(async () => {
      await flushMicrotasksAndIO();
    });

    fireEvent.change(screen.getByLabelText(/^Email/i), { target: { value: "officer1@example.test" } });
    const pw = document.querySelector('input[name="password"]') as HTMLInputElement;
    fireEvent.change(pw, { target: { value: "wrong-password-test" } });

    await act(async () => {
      fireEvent.submit(screen.getByRole("button", { name: "Sign in" }).closest("form")!);
      await flushMicrotasksAndIO();
    });
    expect(screen.getAllByText("Invalid email or password.").length).toBeGreaterThan(0);

    // Trigger 429 with 3s Retry-After
    await act(async () => {
      fireEvent.submit(screen.getByRole("button", { name: "Sign in" }).closest("form")!);
      await flushMicrotasksAndIO();
    });
    expect(screen.getByText(/try again in 3 seconds/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Sign in" })).toBeDisabled();

    for (let s = 0; s < 3; s++) {
      await act(async () => {
        await vi.advanceTimersByTimeAsync(1000);
        await flushMicrotasksAndIO(2);
      });
    }
    expect(screen.getByRole("button", { name: "Sign in" })).toBeEnabled();
  });

  it("shows ServerWaking backoff retries on 503 with fake timers and recovers or shows failure", async () => {
    vi.useFakeTimers(FAKE_TIMER_OPTIONS);
    let healthCalls = 0;

    server.use(
      http.get("*/api/bff/health", () => {
        healthCalls += 1;
        if (healthCalls < 3) {
          return HttpResponse.json(
            {
              error: {
                code: "backend_unreachable",
                message: "Sleeping",
                request_id: "req-wake",
              },
            },
            { status: 503 }
          );
        }
        return HttpResponse.json(OK_HEALTH);
      })
    );

    const firstRender = render(
      <ServerWakingProvider checkOnMount={true} maxWaitMs={30000}>
        <div>Child content</div>
      </ServerWakingProvider>
    );

    await act(async () => {
      await flushMicrotasksAndIO();
    });
    expect(
      screen.getByText(/The demo server is waking up and may take up to two minutes on the free tier/i)
    ).toBeInTheDocument();

    // Backoff schedule attempt 1 = 2000ms, attempt 2 = 4000ms -> succeeds on 3rd health call
    await act(async () => {
      await vi.advanceTimersByTimeAsync(2000);
      await flushMicrotasksAndIO();
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(4000);
      await flushMicrotasksAndIO();
    });

    expect(screen.queryByText(/waking up/i)).not.toBeInTheDocument();
    expect(healthCalls).toBe(3);
    firstRender.unmount();

    // Failure after maxWaitMs exceeded
    server.use(
      http.get("*/api/bff/health", () =>
        HttpResponse.json(
          { error: { code: "backend_unreachable", message: "Down", request_id: "r2" } },
          { status: 503 }
        )
      )
    );
    render(
      <ServerWakingProvider checkOnMount={true} maxWaitMs={2500}>
        <div>Down app</div>
      </ServerWakingProvider>
    );
    await act(async () => {
      await flushMicrotasksAndIO();
    });
    expect(screen.getByText(/demo server is waking up/i)).toBeInTheDocument();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(3000);
      await flushMicrotasksAndIO();
    });
    expect(screen.getByText(/could not be reached/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Retry connection/i })).toBeInTheDocument();
  });

  it("renders ApplicationsListView states (empty, error/retry, filter, pagination, scoring auto-refresh)", async () => {
    vi.useFakeTimers(FAKE_TIMER_OPTIONS);
    let listPhase = 0;

    server.use(
      http.get("*/api/bff/applications", ({ request }) => {
        const url = new URL(request.url);
        const status = url.searchParams.get("status");
        const offset = Number(url.searchParams.get("offset") ?? "0");
        listPhase += 1;
        if (listPhase === 1) {
          return HttpResponse.json(
            { error: { code: "internal_error", message: "Temporary DB hiccup", request_id: "r1" } },
            { status: 500 }
          );
        }
        if (status === "escalated") {
          return HttpResponse.json({ items: [], total: 0, limit: 20, offset: 0 });
        }
        if (offset === 20) {
          return HttpResponse.json({
            items: [makeAppItem({ application_id: "APP-PAGE2", status: "decided" })],
            total: 25,
            limit: 20,
            offset: 20,
          });
        }
        // Phase 2 returns scoring, phase 3+ returns pending_review
        const scoringNow = listPhase === 2;
        return HttpResponse.json({
          items: [
            makeAppItem({
              application_id: "APP-SCORE1",
              status: scoringNow ? "scoring" : "pending_review",
              latest_zone: scoringNow ? null : "medium",
              latest_recommendation: scoringNow ? null : "manual_review",
              requires_second_review: scoringNow ? null : true,
            }),
          ],
          total: 25,
          limit: 20,
          offset: 0,
        });
      })
    );

    render(<ApplicationsListView pollIntervalMs={1000} />);

    // 1. Error state with Retry
    await act(async () => {
      await flushMicrotasksAndIO();
    });
    expect(screen.getByText("Could not load applications")).toBeInTheDocument();
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Retry" }));
      await flushMicrotasksAndIO();
    });

    // 2. Visible scoring row triggers auto-refresh -> resolves to pending_review
    expect(screen.getAllByText("APP-SCORE1").length).toBeGreaterThan(0);
    expect(screen.getByText(/Auto-refreshing while scoring completes/i)).toBeInTheDocument();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1000);
      await flushMicrotasksAndIO();
    });
    expect(screen.getAllByText(/2nd review/i).length).toBeGreaterThan(0);

    // 3. Pagination next button sends offset=20
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Next" }));
      await flushMicrotasksAndIO();
    });
    expect(screen.getAllByText("APP-PAGE2").length).toBeGreaterThan(0);

    // 4. Filter to empty state with CTA
    await act(async () => {
      fireEvent.change(screen.getByLabelText("Filter by status"), {
        target: { value: "escalated" },
      });
      await flushMicrotasksAndIO();
    });
    expect(screen.getByText("No matching applications")).toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: "Clear filters" }).length).toBeGreaterThan(0);
  });

  it("hides admin links from officers and redirects on unauthorized event", async () => {
    render(
      <AppShell
        officer={{
          officer_id: "OFF-1",
          email: "officer1@example.test",
          full_name: "Officer One",
          role: "officer",
          active: true,
          must_change_password: false,
        }}
        initialHealth={OK_HEALTH}
      >
        <div>Body</div>
      </AppShell>
    );

    expect(screen.getByRole("link", { name: "Applications" })).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "Admin" })).not.toBeInTheDocument();

    act(() => {
      window.dispatchEvent(new CustomEvent("lendsense:unauthorized"));
    });
    expect(mockRouter.replace).toHaveBeenCalledWith("/login?reason=expired");
  });
});
