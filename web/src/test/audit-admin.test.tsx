import { describe, expect, it } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { server } from "@/test/setup";
import { AdminAuditView } from "@/components/AdminAuditView";
import { ApplicationDetailView } from "@/components/ApplicationDetailView";
import { AuditTabPanel } from "@/components/AuditTabPanel";

const ALL_AUDIT_EVENTS = [
  {
    seq: 1,
    ts: "2026-12-18T08:00:00Z",
    actor: "OFF-01",
    action: "application_created",
    entity: "application",
    entity_id: "APP-AUD99",
    request_id: "r1",
    payload: { requested_loan_amount: 500000, loan_term_months: 24 },
    prev_hash: "0".repeat(64),
    hash: "1".repeat(64),
  },
  {
    seq: 2,
    ts: "2026-12-18T08:01:00Z",
    actor: "OFF-01",
    action: "document_uploaded",
    entity: "application",
    entity_id: "APP-AUD99",
    request_id: "r2",
    payload: { version: 1, size_bytes: 3072, page_count: 1, sha256: "deadbeef12345678" },
    prev_hash: "1".repeat(64),
    hash: "2".repeat(64),
  },
  {
    seq: 3,
    ts: "2026-12-18T08:02:00Z",
    actor: "OFF-01",
    action: "score_failed",
    entity: "application",
    entity_id: "APP-AUD99",
    request_id: "r3",
    payload: { code: "scoring_timeout" },
    prev_hash: "2".repeat(64),
    hash: "3".repeat(64),
  },
  {
    seq: 4,
    ts: "2026-12-18T08:03:00Z",
    actor: "system",
    action: "score_stale_recovered",
    entity: "application",
    entity_id: "APP-AUD99",
    request_id: "r4",
    payload: { code: "scoring_stale_timeout" },
    prev_hash: "3".repeat(64),
    hash: "4".repeat(64),
  },
  {
    seq: 5,
    ts: "2026-12-18T08:04:00Z",
    actor: "OFF-01",
    action: "document_uploaded",
    entity: "application",
    entity_id: "APP-AUD99",
    request_id: "r5",
    payload: { version: 2, size_bytes: 4096, page_count: 2, sha256: "cafebabe12345678" },
    prev_hash: "4".repeat(64),
    hash: "5".repeat(64),
  },
  {
    seq: 6,
    ts: "2026-12-18T08:05:00Z",
    actor: "OFF-01",
    action: "score_run",
    entity: "application",
    entity_id: "APP-AUD99",
    request_id: "r6",
    payload: {
      document_version: 2,
      calibrated_probability: 0.195,
      zone: "medium",
      recommendation: "manual_review",
    },
    prev_hash: "5".repeat(64),
    hash: "6".repeat(64),
  },
  {
    seq: 7,
    ts: "2026-12-18T08:06:00Z",
    actor: "SEN-01",
    action: "decision_refused",
    entity: "application",
    entity_id: "APP-AUD99",
    request_id: "r7",
    payload: { attempted_action: "approve", reason_code: "graph_validation_refused" },
    prev_hash: "6".repeat(64),
    hash: "7".repeat(64),
  },
  {
    seq: 8,
    ts: "2026-12-18T08:07:00Z",
    actor: "SEN-01",
    action: "decision_submitted",
    entity: "application",
    entity_id: "APP-AUD99",
    request_id: "r8",
    payload: { action: "escalate", status_after: "awaiting_second_review", requires_second_review: true },
    prev_hash: "7".repeat(64),
    hash: "8".repeat(64),
  },
  {
    seq: 9,
    ts: "2026-12-18T08:08:00Z",
    actor: "SEN-02",
    action: "second_review",
    entity: "application",
    entity_id: "APP-AUD99",
    request_id: "r9",
    payload: {
      final_action: "request_documents",
      status_after: "documents_requested",
      first_officer_id: "SEN-01",
      second_officer_id: "SEN-02",
    },
    prev_hash: "8".repeat(64),
    hash: "9".repeat(64),
  },
  {
    seq: 10,
    ts: "2026-12-18T08:09:00Z",
    actor: "system",
    action: "custom_unlisted_hook",
    entity: "application",
    entity_id: "APP-AUD99",
    request_id: "r10",
    payload: { raw_secret_or_unknown_field: "SHOULD_NEVER_RENDER" },
    prev_hash: "9".repeat(64),
    hash: "a".repeat(64),
  },
];

describe("AuditTabPanel, Detail Timeline Enrichment, and AdminAuditView", () => {
  it("maps every known audit event cleanly from whitelists and falls back safely for unknown event types", async () => {
    server.use(
      http.get("*/api/bff/applications/APP-AUD99/audit", () =>
        HttpResponse.json({ application_id: "APP-AUD99", events: ALL_AUDIT_EVENTS })
      )
    );

    const { container } = render(<AuditTabPanel applicationId="APP-AUD99" />);
    expect(await screen.findByText(/Application submitted \(PKR 500,000 over 24 months\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Synthetic salary slip uploaded \(v1, 3\.0 KB, 1 page\(s\)\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Scoring run did not complete \(error code: scoring_timeout\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Stale scoring lock recovered to document_uploaded/i)).toBeInTheDocument();
    expect(screen.getByText(/Underwriting assistant scored for slip v2: 19\.50% calibrated risk/i)).toBeInTheDocument();
    expect(screen.getByText(/Attempted decision \(Approve\) was refused \(graph_validation_refused\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Decision recorded: Escalate -> status "Awaiting 2nd review"/i)).toBeInTheDocument();
    expect(screen.getByText(/Four-eyes second review completed \(SEN-01 -> SEN-02\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Event "custom_unlisted_hook" recorded at/i)).toBeInTheDocument();
    expect(screen.getByText(/append-only and SHA-256 hash-chained/i)).toBeInTheDocument();

    // Arbitrary un-whitelisted payload fields must NEVER render
    expect(container.textContent).not.toContain("SHOULD_NEVER_RENDER");
    expect(container.textContent).not.toContain("raw_secret_or_unknown_field");
  });

  it("populates Summary timeline and Document version history from audit events", async () => {
    server.use(
      http.get("*/api/bff/applications/APP-AUD99", () =>
        HttpResponse.json({
          application_id: "APP-AUD99",
          status: "documents_requested",
          full_name: "Sana Usmani",
          employer_name: "Northwind Mock Textiles",
          designation: "Supervisor",
          employment_years: 9.8,
          declared_monthly_income: 40000,
          requested_loan_amount: 315000,
          loan_term_months: 24,
          client_reference: null,
          created_by: "OFF-01",
          created_at: "2026-12-18T08:00:00Z",
          updated_at: "2026-12-18T08:08:00Z",
          latest_document_version: 2,
          latest_zone: "medium",
          latest_recommendation: "manual_review",
          requires_second_review: true,
          model_inputs: { ext_source_1: 0.55 },
          latest_document: {
            document_id: "DOC-2",
            application_id: "APP-AUD99",
            version: 2,
            original_filename: "slip_v2.pdf",
            content_type: "application/pdf",
            size_bytes: 4096,
            sha256: "cafebabe12345678" + "0".repeat(48),
            page_count: 2,
            demo_marker_verified: true,
            uploaded_by: "OFF-01",
            uploaded_at: "2026-12-18T08:04:00Z",
          },
          latest_score: null,
          latest_decision: null,
          last_score_error: null,
        })
      ),
      http.get("*/api/bff/applications/APP-AUD99/audit", () =>
        HttpResponse.json({ application_id: "APP-AUD99", events: ALL_AUDIT_EVENTS })
      )
    );

    render(
      <ApplicationDetailView
        applicationId="APP-AUD99"
        officerId="SEN-02"
        officerRole="senior_officer"
        initialTab="summary"
      />
    );

    // Summary timeline populated with all audit sentences
    expect(await screen.findByText(/Four-eyes second review completed/i)).toBeInTheDocument();

    // Document tab shows Document Version History with v2 and v1
    fireEvent.click(screen.getByRole("tab", { name: /Document & Scoring/i }));
    expect(await screen.findByText("Document Version History")).toBeInTheDocument();
    expect(screen.getAllByText(/Version 2/).length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText("Version 1")).toBeInTheDocument();
  });

  it("handles AdminAuditView OK, broken sequence, 403 forbidden, and 429 rate-limit countdown", async () => {
    let callNum = 0;
    server.use(
      http.get("*/api/bff/admin/audit/verify", () => {
        callNum += 1;
        if (callNum === 1) {
          return HttpResponse.json({
            valid: true,
            total_entries: 42,
            broken_seq: null,
            message: "All 42 entries verified.",
          });
        }
        if (callNum === 2) {
          return HttpResponse.json({
            valid: false,
            total_entries: 42,
            broken_seq: 17,
            message: "Hash mismatch at seq 17.",
          });
        }
        if (callNum === 3) {
          return HttpResponse.json(
            { error: { code: "forbidden", message: "Admin only", request_id: "r403" } },
            { status: 403 }
          );
        }
        return HttpResponse.json(
          { error: { code: "rate_limited", message: "Slow down", request_id: "r429" } },
          { status: 429, headers: { "Retry-After": "12" } }
        );
      })
    );

    render(<AdminAuditView />);
    const btn = screen.getByRole("button", { name: "Verify audit chain" });

    // 1. OK
    fireEvent.click(btn);
    expect(await screen.findByText(/Audit chain verified — OK/i)).toBeInTheDocument();
    expect(screen.getByText("42")).toBeInTheDocument();

    // 2. Broken seq #17
    fireEvent.click(btn);
    expect(await screen.findByText(/Audit chain mismatch detected/i)).toBeInTheDocument();
    expect(screen.getByText(/Broken at seq #17/i)).toBeInTheDocument();

    // 3. 403 forbidden
    fireEvent.click(btn);
    expect(await screen.findByText(/restricted to administrators/i)).toBeInTheDocument();

    // 4. 429 rate-limit countdown disables button cleanly
    fireEvent.click(btn);
    await waitFor(() =>
      expect(screen.getByText(/Too many requests\. Please wait before retrying\./i)).toBeInTheDocument()
    );
    expect(screen.getByText((_, el) => el?.textContent === "You can try again in 12 seconds.")).toBeInTheDocument();
    expect(btn).toBeDisabled();
  });

  it("renders AdminAuditView monitoring latency metrics and PSI drift states", async () => {
    let driftCall = 0;
    server.use(
      http.get("*/api/bff/admin/metrics", () =>
        HttpResponse.json({
          scope_note: "Per-process ring buffer.",
          process_started_at: "2026-12-20T00:00:00Z",
          uptime_seconds: 123.4,
          resident_memory_mb: 182.5,
          buffer_size: 45,
          rate_limited_429_count: 2,
          scoring_duration_ms: {
            count: 10,
            p50_ms: 420.5,
            p95_ms: 890.0,
            p99_ms: 950.2,
          },
          routes: [
            {
              route: "/applications/{application_id}/score",
              count: 10,
              error_count: 1,
              error_rate: 0.1,
              p50_ms: 420.5,
              p95_ms: 890.0,
              p99_ms: 950.2,
            },
          ],
        })
      ),
      http.get("*/api/bff/admin/drift", () => {
        driftCall += 1;
        if (driftCall === 1) {
          return HttpResponse.json({
            status: "reference_unavailable",
            message: "Drift reference file is absent.",
            sample_size: 0,
            min_samples: 20,
            warn_threshold: 0.1,
            alert_threshold: 0.25,
            policy_rule_id: "R-11.1",
            demo_caveat: "Demo applicants supply partial features.",
            zone_mix: null,
            score_drift: null,
            features: [],
          });
        }
        return HttpResponse.json({
          status: "alert",
          message: "One or more monitored distributions exceed alert threshold.",
          sample_size: 30,
          min_samples: 20,
          warn_threshold: 0.1,
          alert_threshold: 0.25,
          policy_rule_id: "R-11.1",
          demo_caveat: "Demo applicants supply partial features.",
          zone_mix: null,
          score_drift: {
            name: "calibrated_probability",
            psi: 0.3125,
            status: "alert",
            sample_size: 30,
            missing_count: 0,
            top_contributing_bins: [],
          },
          features: [
            {
              name: "EXT_SOURCE_2",
              psi: 0.142,
              status: "warn",
              sample_size: 30,
              missing_count: 0,
              top_contributing_bins: [],
            },
            {
              name: "AMT_CREDIT",
              psi: 0.031,
              status: "ok",
              sample_size: 30,
              missing_count: 0,
              top_contributing_bins: [],
            },
          ],
        });
      })
    );

    render(<AdminAuditView />);

    fireEvent.click(screen.getByRole("tab", { name: "Monitoring" }));
    fireEvent.click(await screen.findByRole("button", { name: /Refresh metrics/i }));
    expect(await screen.findByText("/applications/{application_id}/score")).toBeInTheDocument();
    expect(screen.getByText("123.4 s")).toBeInTheDocument();
    expect(screen.getByText("182.5 MB")).toBeInTheDocument();

    const driftBtn = screen.getByRole("button", { name: /Refresh drift/i });
    fireEvent.click(driftBtn);
    expect(await screen.findByText(/Drift reference file is absent\./i)).toBeInTheDocument();

    fireEvent.click(driftBtn);
    expect(await screen.findByText("calibrated_probability")).toBeInTheDocument();
    expect(screen.getByText("0.3125")).toBeInTheDocument();
    expect(screen.getByText("EXT_SOURCE_2")).toBeInTheDocument();
    expect(screen.getByText("AMT_CREDIT")).toBeInTheDocument();
    expect(screen.getByText("Alert")).toBeInTheDocument();
    expect(screen.getByText("Watch")).toBeInTheDocument();
    expect(screen.getByText("OK")).toBeInTheDocument();
  });
});
