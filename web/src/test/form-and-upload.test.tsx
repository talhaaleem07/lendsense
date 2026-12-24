import { createHash } from "node:crypto";
import { readFileSync, readdirSync, statSync } from "node:fs";
import { join, resolve } from "node:path";
import { describe, expect, it, vi } from "vitest";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { FAKE_TIMER_OPTIONS, flushMicrotasksAndIO, mockRouter, server } from "@/test/setup";
import { MAX_UPLOAD_BYTES } from "@/lib/constants";
import { ALLOWED_MODEL_INPUT_KEYS, MODEL_INPUT_SPECS } from "@/lib/schemas";
import { NewApplicationView } from "@/components/NewApplicationView";
import { ApplicationDetailView } from "@/components/ApplicationDetailView";
import { SsrWakingRecovery } from "@/components/SsrWakingRecovery";

const WEB_ROOT = resolve(__dirname, "../..");
const REPO_ROOT = resolve(WEB_ROOT, "..");

const SAMPLES_JSON = JSON.parse(
  readFileSync(join(WEB_ROOT, "public/demo/samples.json"), "utf8")
) as Array<{
  sample_id: string;
  scenario: string;
  slip_filename: string;
  slip_path: string;
  slip_sha256: string;
  form: Record<string, unknown>;
}>;

function makeDetailPayload(overrides: Record<string, unknown> = {}) {
  return {
    application_id: "APP-DETAIL01",
    status: "document_uploaded",
    full_name: "Nadia Tahir",
    employer_name: "Northwind Test Software",
    designation: "Senior Engineer",
    employment_years: 4.5,
    declared_monthly_income: 120000,
    requested_loan_amount: 500000,
    loan_term_months: 24,
    client_reference: "SAMPLE-APP-0036",
    created_by: "OFF-01",
    created_at: "2026-12-18T08:00:00Z",
    updated_at: "2026-12-18T08:01:00Z",
    latest_document_version: 1,
    latest_zone: null,
    latest_recommendation: null,
    requires_second_review: null,
    model_inputs: { ext_source_1: 0.72 },
    latest_document: {
      document_id: "DOC-001",
      application_id: "APP-DETAIL01",
      version: 1,
      original_filename: "slip_036.pdf",
      content_type: "application/pdf",
      size_bytes: 2999,
      sha256: "a".repeat(64),
      page_count: 1,
      demo_marker_verified: true,
      uploaded_by: "OFF-01",
      uploaded_at: "2026-12-18T08:01:00Z",
    },
    latest_score: null,
    latest_decision: null,
    last_score_error: null,
    ...overrides,
  };
}

function makeScoreResult() {
  return {
    application_id: "APP-DETAIL01",
    document_version: 1,
    document_sha256: "a".repeat(64),
    flags: [],
    verified_net_salary: 120000,
    raw_probability: 0.09,
    calibrated_probability: 0.1074,
    calibrated_risk_display: "10.74%",
    zone: "low",
    top_factors: [],
    top_factors_note: "Associations only",
    recommendation: "approve_eligible",
    applicable_rule_ids: ["R-5.1"],
    supporting_rules: [],
    memo_text: "Demo summary",
    memo_source: "template",
    requires_second_review: false,
    pending_stage: "human_approval",
    model_version: "xgb_final",
    calibrator_version: "calibrator_isotonic",
    policy_version: "v1.1",
    model_hash: "b".repeat(64),
    scored_at: "2026-12-18T08:02:00Z",
    errors: [],
  };
}

describe("NewApplicationView validation, OpenAPI sync, Upload & Async Scoring Polling", () => {
  it("validates form fields, focuses first invalid field, loads sample + slip link, and maps server 422", async () => {
    let postCall = 0;
    server.use(
      http.get("*/demo/samples.json", () => HttpResponse.json(SAMPLES_JSON)),
      http.post("*/api/bff/applications", () => {
        postCall += 1;
        if (postCall === 1) {
          return HttpResponse.json(
            {
              error: {
                code: "validation_error",
                message: "Validation failed",
                request_id: "req-422",
                details: [
                  {
                    field: "body.declared_monthly_income",
                    type: "value_error",
                    message: "Server rejected income threshold.",
                  },
                ],
              },
            },
            { status: 422 }
          );
        }
        return HttpResponse.json(
          makeDetailPayload({ application_id: "APP-CREATED9", status: "received", latest_document: null }),
          { status: 201 }
        );
      })
    );

    render(<NewApplicationView />);
    await screen.findByText(/APP-0036/);

    // Step 1: Invalid empty Continue focuses first invalid field (Full name)
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Continue" }));
    });
    const fullNameInput = document.querySelector('input[name="full_name"]') as HTMLInputElement;
    expect(document.activeElement).toBe(fullNameInput);
    expect(await screen.findByText(/Full name is required/i)).toBeInTheDocument();

    // Load fictional sample -> fills fields + renders matching slip download link
    fireEvent.change(screen.getByLabelText(/Load a fictional sample/i), {
      target: { value: "APP-0036" },
    });
    const downloadLink = screen.getByRole("link", { name: /Download slip_036\.pdf/i });
    expect(downloadLink).toHaveAttribute("href", "/demo/slips/slip_036.pdf");

    // Advance Step 1 -> Step 2 -> Step 3
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Continue" }));
    });
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Continue" }));
    });

    // Step 3: Client numeric validation catches out-of-range employment_years > 60
    const empInput = document.querySelector('input[name="employment_years"]') as HTMLInputElement;
    fireEvent.change(empInput, { target: { value: "75" } });
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Continue" }));
    });
    expect(document.activeElement).toBe(empInput);
    expect(await screen.findByText(/must not exceed 60/i)).toBeInTheDocument();

    // Fix & advance Step 3 -> Step 4 (Review & create)
    fireEvent.change(empInput, { target: { value: "3.5" } });
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Continue" }));
    });

    // Test server 422 mapping back to declared_monthly_income (navigates back to Step 3 with error)
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Create application" }));
    });
    expect(await screen.findByText("Server rejected income threshold.")).toBeInTheDocument();

    // Advance back to Step 4 & second submit succeeds and navigates
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Continue" }));
    });
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Create application" }));
    });
    await waitFor(() => {
      expect(mockRouter.push).toHaveBeenCalledWith("/applications/APP-CREATED9");
    });
  });

  it("keeps ApplicationCreateSchema and MODEL_INPUT_SPECS in sync with reports/openapi.json", () => {
    const openapi = JSON.parse(readFileSync(join(REPO_ROOT, "reports/openapi.json"), "utf8"));
    const appCreateProps = openapi.components.schemas.ApplicationCreate.properties;
    for (const reqKey of [
      "full_name",
      "employer_name",
      "designation",
      "employment_years",
      "declared_monthly_income",
      "requested_loan_amount",
      "loan_term_months",
      "model_inputs",
      "client_reference",
    ]) {
      expect(appCreateProps).toHaveProperty(reqKey);
    }

    const demoApps = JSON.parse(readFileSync(join(REPO_ROOT, "demo/applications.json"), "utf8"));
    const demoKeys = Object.keys(demoApps[0].model_inputs).sort();
    expect([...ALLOWED_MODEL_INPUT_KEYS].sort()).toEqual(demoKeys);
    expect(MODEL_INPUT_SPECS).toHaveLength(10);
  });

  it("handles document client validation, upload errors (demo_document_rejected / 413), async 202 polling, failure & unmount cleanup", async () => {
    vi.useFakeTimers(FAKE_TIMER_OPTIONS);
    let getCalls = 0;
    let phase: "uploaded" | "scoring" | "pending_review" | "failed" = "uploaded";

    server.use(
      http.get("*/api/bff/applications/APP-DETAIL01/audit", () =>
        HttpResponse.json({ application_id: "APP-DETAIL01", events: [] })
      ),
      http.get("*/api/bff/applications/APP-DETAIL01", () => {
        getCalls += 1;
        if (phase === "scoring") {
          return HttpResponse.json(makeDetailPayload({ status: "scoring" }));
        }
        if (phase === "pending_review") {
          return HttpResponse.json(
            makeDetailPayload({
              status: "pending_review",
              latest_score: makeScoreResult(),
              latest_zone: "low",
              latest_recommendation: "approve_eligible",
              requires_second_review: false,
            })
          );
        }
        if (phase === "failed") {
          return HttpResponse.json(
            makeDetailPayload({ status: "document_uploaded", last_score_error: "scoring_timeout" })
          );
        }
        return HttpResponse.json(makeDetailPayload({ status: "document_uploaded" }));
      }),
      http.post("*/api/bff/applications/APP-DETAIL01/documents", async () => {
        return HttpResponse.json(
          {
            error: {
              code: "demo_document_rejected",
              message: "Missing marker",
              request_id: "req-demo",
            },
          },
          { status: 422 }
        );
      }),
      http.post("*/api/bff/applications/APP-DETAIL01/score", () => {
        phase = "scoring";
        return HttpResponse.json(
          { application_id: "APP-DETAIL01", status: "scoring" },
          { status: 202 }
        );
      })
    );

    const { unmount } = render(
      <ApplicationDetailView
        applicationId="APP-DETAIL01"
        officerRole="officer"
        initialTab="document"
        pollIntervalMs={2000}
      />
    );

    await act(async () => {
      await flushMicrotasksAndIO();
    });
    expect(screen.getByText(/slip_036\.pdf/i)).toBeInTheDocument();
    const fileInput = screen.getByLabelText("Choose PDF salary slip file") as HTMLInputElement;

    // 1. Client-side rejects non-PDF without calling server
    const txtFile = new File(["hello"], "notes.txt", { type: "text/plain" });
    await act(async () => {
      fireEvent.change(fileInput, { target: { files: [txtFile] } });
      await flushMicrotasksAndIO(2);
    });
    expect(screen.getByText(/Only PDF salary slip files/i)).toBeInTheDocument();

    // 2. Client-side rejects oversize PDF (>2MB)
    const bigPdf = new File([new Uint8Array(MAX_UPLOAD_BYTES + 500)], "huge.pdf", {
      type: "application/pdf",
    });
    await act(async () => {
      fireEvent.change(fileInput, { target: { files: [bigPdf] } });
      await flushMicrotasksAndIO(2);
    });
    expect(screen.getByText(/exceeds the 2 MB maximum/i)).toBeInTheDocument();

    // 3. Valid PDF triggers demo_document_rejected helpful guidance
    const okPdf = new File(["%PDF-1.4\n%%EOF"], "real_slip.pdf", { type: "application/pdf" });
    await act(async () => {
      fireEvent.change(fileInput, { target: { files: [okPdf] } });
      await flushMicrotasksAndIO();
    });
    expect(screen.getByText(/Only synthetic demo documents are accepted/i)).toBeInTheDocument();

    // 4. Start async scoring -> 202 -> poll every 2000ms -> pauses when tab hidden -> finishes when visible
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Run assistant" }));
      await flushMicrotasksAndIO();
    });
    expect(screen.getByText(/Reading document/i)).toBeInTheDocument();

    // Hide tab: polling pauses!
    const callsBeforeHide = getCalls;
    Object.defineProperty(document, "visibilityState", { value: "hidden", configurable: true });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(4000);
      await flushMicrotasksAndIO();
    });
    expect(getCalls).toBe(callsBeforeHide);

    // Reveal tab -> transitions to pending_review and stops polling!
    phase = "pending_review";
    Object.defineProperty(document, "visibilityState", { value: "visible", configurable: true });
    await act(async () => {
      document.dispatchEvent(new Event("visibilitychange"));
      await flushMicrotasksAndIO();
    });
    expect(screen.getByText("Ready for review")).toBeInTheDocument();

    const callsAfterDone = getCalls;
    unmount();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(6000);
      await flushMicrotasksAndIO(2);
    });
    expect(getCalls).toBe(callsAfterDone);
  });

  it("displays last_score_error when async scoring reverts to document_uploaded", async () => {
    server.use(
      http.get("*/api/bff/applications/APP-DETAIL01/audit", () =>
        HttpResponse.json({ application_id: "APP-DETAIL01", events: [] })
      ),
      http.get("*/api/bff/applications/APP-DETAIL01", () =>
        HttpResponse.json(
          makeDetailPayload({ status: "document_uploaded", last_score_error: "scoring_failed" })
        )
      )
    );

    render(
      <ApplicationDetailView
        applicationId="APP-DETAIL01"
        officerRole="officer"
        initialTab="document"
      />
    );
    expect(await screen.findByText(/Scoring could not complete/i)).toBeInTheDocument();
  });

  it("verifies zero dangerouslySetInnerHTML, zero NEXT_PUBLIC_ secrets, and exact demo slip SHA-256 hashes", () => {
    const walkFiles = (dir: string): string[] => {
      const out: string[] = [];
      for (const entry of readdirSync(dir)) {
        const full = join(dir, entry);
        if (statSync(full).isDirectory()) {
          out.push(...walkFiles(full));
        } else if (/\.(ts|tsx|js|jsx|mjs)$/.test(entry)) {
          out.push(full);
        }
      }
      return out;
    };

    for (const filePath of walkFiles(join(WEB_ROOT, "src"))) {
      if (filePath.includes(`${join("src", "test")}`)) continue;
      const content = readFileSync(filePath, "utf8");
      if (filePath.endsWith(join("src", "app", "layout.tsx"))) {
        const matches = content.match(/dangerouslySetInnerHTML/g) ?? [];
        expect(matches).toHaveLength(1);
        expect(content).toContain("dangerouslySetInnerHTML={{ __html: THEME_INIT_SCRIPT }}");
      } else {
        expect(content).not.toContain("dangerouslySetInnerHTML");
      }
      expect(content).not.toContain("NEXT_PUBLIC_");
    }

    expect(SAMPLES_JSON).toHaveLength(6);
    for (const sample of SAMPLES_JSON) {
      const webPdf = readFileSync(join(WEB_ROOT, "public/demo/slips", sample.slip_filename));
      const origPdf = readFileSync(join(REPO_ROOT, "demo/slips", sample.slip_filename));
      const webSha = createHash("sha256").update(webPdf).digest("hex");
      const origSha = createHash("sha256").update(origPdf).digest("hex");
      expect(webSha).toBe(origSha);
      expect(sample.slip_sha256).toBe(origSha);
    }
  });

  it("keeps detail tabs mounted during transient 503 background polling and recovers SsrWakingRecovery on first healthy probe", async () => {
    vi.useFakeTimers(FAKE_TIMER_OPTIONS);
    let pollCalls = 0;
    server.use(
      http.get("/api/bff/applications/APP-DETAIL01", () => {
        pollCalls += 1;
        if (pollCalls === 1) {
          return HttpResponse.json(makeDetailPayload({ status: "scoring" }));
        }
        if (pollCalls === 2) {
          return HttpResponse.json(
            { error: { code: "upstream_timeout", message: "Backend timed out.", request_id: "req-w1" } },
            { status: 503 }
          );
        }
        return HttpResponse.json(
          makeDetailPayload({
            status: "pending_review",
            latest_score: makeScoreResult(),
          })
        );
      }),
      http.get("/api/bff/applications/APP-DETAIL01/audit", () =>
        HttpResponse.json({ application_id: "APP-DETAIL01", events: [] })
      ),
      http.get("*/api/bff/health", () =>
        HttpResponse.json({
          status: "ok",
          model_loaded: true,
          artifacts_verified: true,
          demo_mode: true,
          checkpoint_backend: "postgres",
          policy_version: "v1.1",
          model_version: "xgb",
          calibrator_version: "iso",
          embedding_model: "emb",
          generation_model: "gen",
        })
      )
    );

    try {
      const { unmount } = render(
        <ApplicationDetailView
          applicationId="APP-DETAIL01"
          officerRole="officer"
          initialTab="document"
        />
      );
      await flushMicrotasksAndIO();
      expect(screen.getByText(/Scoring in progress/i)).toBeInTheDocument();

      await act(async () => {
        await vi.advanceTimersByTimeAsync(2100);
      });
      await flushMicrotasksAndIO();
      // Transient 503 during background poll must NOT replace the page with loadError.
      expect(screen.queryByText(/Waiting for the demo server to wake up/i)).not.toBeInTheDocument();
      expect(screen.getByText(/Scoring in progress/i)).toBeInTheDocument();

      await act(async () => {
        await vi.advanceTimersByTimeAsync(2100);
      });
      await flushMicrotasksAndIO();
      expect(screen.getByText("Ready for review")).toBeInTheDocument();
      unmount();

      // SsrWakingRecovery must refresh even when /api/bff/health succeeds on the first probe.
      mockRouter.refresh.mockClear();
      render(<SsrWakingRecovery />);
      await flushMicrotasksAndIO();
      expect(mockRouter.refresh).toHaveBeenCalledTimes(1);
    } finally {
      vi.useRealTimers();
    }
  });

  it("displays daily_quota_reached message when /score returns 429 daily_quota_reached", async () => {
    server.use(
      http.get("/api/bff/applications/APP-DETAIL01", () =>
        HttpResponse.json(makeDetailPayload({ status: "document_uploaded" }))
      ),
      http.get("/api/bff/applications/APP-DETAIL01/audit", () =>
        HttpResponse.json({ application_id: "APP-DETAIL01", events: [] })
      ),
      http.post("/api/bff/applications/APP-DETAIL01/score", () =>
        HttpResponse.json(
          {
            error: {
              code: "daily_quota_reached",
              message: "The demo's daily assistant quota is used up; try again tomorrow (UTC).",
              request_id: "req-quota-1",
            },
          },
          { status: 429 }
        )
      )
    );

    render(
      <ApplicationDetailView
        applicationId="APP-DETAIL01"
        officerRole="officer"
        initialTab="document"
      />
    );

    const scoreBtn = await screen.findByRole("button", { name: /Run assistant/i });
    fireEvent.click(scoreBtn);

    expect(
      await screen.findByText(/daily assistant quota is used up; try again tomorrow \(UTC\)/i)
    ).toBeInTheDocument();
  });
});
