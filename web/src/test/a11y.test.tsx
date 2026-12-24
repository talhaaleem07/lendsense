import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import axe from "axe-core";
import { describe, expect, it } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { server } from "@/test/setup";
import { LoginView } from "@/components/LoginView";
import { ApplicationsListView } from "@/components/ApplicationsListView";
import { NewApplicationView } from "@/components/NewApplicationView";
import { ApplicationDetailView } from "@/components/ApplicationDetailView";
import { ReviewTabPanel } from "@/components/ReviewTabPanel";
import { AuditTabPanel } from "@/components/AuditTabPanel";
import { AdminAuditView } from "@/components/AdminAuditView";

const WEB_ROOT = resolve(__dirname, "../..");
const SAMPLES_JSON = JSON.parse(
  readFileSync(join(WEB_ROOT, "public/demo/samples.json"), "utf8")
);

async function expectNoAxeViolations(container: HTMLElement) {
  const results = await axe.run(container, {
    rules: {
      // jsdom does not implement CSS contrast pixel computation cleanly on headless DOM
      "color-contrast": { enabled: false },
    },
  });
  expect(results.violations).toEqual([]);
}

describe("Accessibility Checks (axe-core)", () => {
  it("has zero axe violations on LoginView", async () => {
    server.use(
      http.get("*/api/bff/health", () =>
        HttpResponse.json({
          status: "ok",
          model_loaded: true,
          artifacts_verified: true,
          demo_mode: true,
          checkpoint_backend: "postgres",
          policy_version: "v1.1",
          model_version: "xgb_final",
          calibrator_version: "iso",
          generation_model: "gemini",
          embedding_model: "gemini-emb",
        })
      )
    );
    const { container } = render(<LoginView />);
    await screen.findByText(/Policy v1\.1/i);
    await expectNoAxeViolations(container);
  });

  it("has zero axe violations on ApplicationsListView", async () => {
    server.use(
      http.get("*/api/bff/applications", () =>
        HttpResponse.json({ items: [], total: 0, limit: 20, offset: 0 })
      )
    );
    const { container } = render(<ApplicationsListView />);
    await screen.findByText("No applications yet");
    await expectNoAxeViolations(container);
  });

  it("has zero axe violations on NewApplicationView", async () => {
    server.use(http.get("*/demo/samples.json", () => HttpResponse.json(SAMPLES_JSON)));
    const { container } = render(<NewApplicationView />);
    await screen.findByText(/APP-0036/);
    await expectNoAxeViolations(container);
  });

  it("has zero axe violations on ApplicationDetailView", async () => {
    server.use(
      http.get("*/api/bff/applications/APP-AXE1/audit", () =>
        HttpResponse.json({ application_id: "APP-AXE1", events: [] })
      ),
      http.get("*/api/bff/applications/APP-AXE1", () =>
        HttpResponse.json({
          application_id: "APP-AXE1",
          status: "document_uploaded",
          full_name: "Nadia Tahir",
          employer_name: "Northwind Test Software",
          designation: "Engineer",
          employment_years: 3.5,
          declared_monthly_income: 120000,
          requested_loan_amount: 450000,
          loan_term_months: 24,
          client_reference: null,
          created_by: "OFF-01",
          created_at: "2026-12-18T08:00:00Z",
          updated_at: "2026-12-18T08:00:00Z",
          latest_document_version: 1,
          latest_zone: null,
          latest_recommendation: null,
          requires_second_review: null,
          model_inputs: { ext_source_1: 0.7 },
          latest_document: {
            document_id: "DOC-1",
            application_id: "APP-AXE1",
            version: 1,
            original_filename: "slip_036.pdf",
            content_type: "application/pdf",
            size_bytes: 2999,
            sha256: "a".repeat(64),
            page_count: 1,
            demo_marker_verified: true,
            uploaded_by: "OFF-01",
            uploaded_at: "2026-12-18T08:00:00Z",
          },
          latest_score: null,
          latest_decision: null,
          last_score_error: null,
        })
      )
    );
    const { container } = render(
      <ApplicationDetailView
        applicationId="APP-AXE1"
        officerRole="officer"
        initialTab="document"
      />
    );
    await screen.findByText(/slip_036\.pdf/i);
    await expectNoAxeViolations(container);
  });

  it("has zero axe violations on ReviewTabPanel (ready and error states)", async () => {
    server.use(
      http.get("*/api/bff/applications/APP-REV1/review", () =>
        HttpResponse.json({
          application_id: "APP-REV1",
          status: "pending_review",
          flags: [],
          verification_checks: [
            {
              key: "injection",
              category: "document",
              label: "Prompt-injection quarantine",
              status: "pass",
              rule_ids: ["R-4.8"],
              severity: "clean",
              detail: "No instruction-like patterns detected in slip text.",
            },
          ],
          declared_monthly_income: 120000,
          verified_net_salary: 120000,
          raw_probability: 0.08,
          calibrated_probability: 0.095,
          calibrated_risk_display: "9.50%",
          zone: "low",
          top_factors: [
            {
              feature: "EXT_SOURCE_2",
              friendly_name: "External Risk Score 2",
              value: 0.72,
              contribution: -0.25,
              abs_contribution: 0.25,
              direction: "lowers risk",
            },
          ],
          top_factors_note: "Associations only",
          recommendation: "approve_eligible",
          applicable_rule_ids: ["R-5.1", "R-1.3"],
          rule_reasons: {
            "R-5.1": "Calibrated risk below 13.2% threshold.",
            "R-1.3": "AI output is advisory.",
          },
          supporting_rules: [
            {
              rule_id: "R-5.1",
              title: "Approve-eligible band",
              score: 0.91,
              snippet: "Calibrated risk < 13.2%...",
            },
          ],
          memo_text: "Verified clean profile for demo applicant.",
          memo_source: "llm",
          requires_second_review: false,
          pending_stage: "human_approval",
          allowed_actions: ["approve", "decline", "request_documents", "escalate"],
          first_review: null,
          validation_error: null,
          advisory_notice: "Advisory only.",
        })
      ),
      http.get("*/api/bff/policy/rules", () =>
        HttpResponse.json({
          policy_version: "v1.1",
          thresholds: { t_low_percent: 13.2, t_high_percent: 29.0 },
          total: 0,
          rules: [],
        })
      )
    );
    const { container } = render(
      <ReviewTabPanel
        applicationId="APP-REV1"
        appStatus="pending_review"
        officerId="OFF-01"
        officerRole="officer"
        rateLimitSeconds={0}
        onRateLimit={() => {}}
        onServerWaking={() => {}}
        onGoToDocumentTab={() => {}}
        onDecisionRecorded={() => {}}
      />
    );
    await screen.findAllByText("9.50%");
    await expectNoAxeViolations(container);

    // Error state accessibility
    server.use(
      http.get("*/api/bff/applications/APP-REV2/review", () =>
        HttpResponse.json(
          { error: { code: "internal_error", message: "Upstream error", request_id: "r1" } },
          { status: 500 }
        )
      )
    );
    const { container: errContainer } = render(
      <ReviewTabPanel
        applicationId="APP-REV2"
        appStatus="pending_review"
        officerId="OFF-01"
        officerRole="officer"
        rateLimitSeconds={0}
        onRateLimit={() => {}}
        onServerWaking={() => {}}
        onGoToDocumentTab={() => {}}
        onDecisionRecorded={() => {}}
      />
    );
    await screen.findByText("Upstream error");
    await expectNoAxeViolations(errContainer);
  });

  it("has zero axe violations on AuditTabPanel and AdminAuditView", async () => {
    server.use(
      http.get("*/api/bff/applications/APP-AUD1/audit", () =>
        HttpResponse.json({
          application_id: "APP-AUD1",
          events: [
            {
              seq: 1,
              ts: "2026-12-18T08:00:00Z",
              actor: "OFF-01",
              action: "application_created",
              entity: "application",
              entity_id: "APP-AUD1",
              request_id: "req-1",
              payload: { requested_loan_amount: 500000, loan_term_months: 24 },
              prev_hash: "0".repeat(64),
              hash: "a".repeat(64),
            },
          ],
        })
      ),
      http.get("*/api/bff/admin/audit/verify", () =>
        HttpResponse.json({
          valid: true,
          total_entries: 12,
          broken_seq: null,
          message: "All 12 audit entries verified.",
        })
      ),
      http.get("*/api/bff/admin/metrics", () =>
        HttpResponse.json({
          scope_note: "Per-process ring buffer.",
          process_started_at: "2026-12-20T00:00:00Z",
          uptime_seconds: 50.0,
          resident_memory_mb: 150.0,
          buffer_size: 4,
          rate_limited_429_count: 0,
          scoring_duration_ms: { count: 1, p50_ms: 100.0, p95_ms: 100.0, p99_ms: 100.0 },
          routes: [
            {
              route: "/applications",
              count: 4,
              error_count: 0,
              error_rate: 0.0,
              p50_ms: 12.0,
              p95_ms: 20.0,
              p99_ms: 22.0,
            },
          ],
        })
      ),
      http.get("*/api/bff/admin/drift", () =>
        HttpResponse.json({
          status: "ok",
          message: "Monitored distributions within thresholds.",
          sample_size: 25,
          min_samples: 20,
          warn_threshold: 0.1,
          alert_threshold: 0.25,
          policy_rule_id: "R-11.1",
          demo_caveat: "Demo applicants supply partial features.",
          zone_mix: null,
          score_drift: {
            name: "calibrated_probability",
            psi: 0.04,
            status: "ok",
            sample_size: 25,
            missing_count: 0,
            top_contributing_bins: [],
          },
          features: [],
        })
      )
    );
    const { container: audContainer } = render(<AuditTabPanel applicationId="APP-AUD1" />);
    await screen.findByText(/Application submitted/i);
    await expectNoAxeViolations(audContainer);

    const { container: admContainer } = render(<AdminAuditView />);
    await screen.findByText("Verify audit chain");
    fireEvent.click(screen.getByRole("tab", { name: "Monitoring" }));
    fireEvent.click(await screen.findByRole("button", { name: /Refresh metrics/i }));
    await screen.findByText("/applications");
    fireEvent.click(screen.getByRole("button", { name: /Refresh drift/i }));
    await screen.findByText("calibrated_probability");
    await expectNoAxeViolations(admContainer);
  });
});
