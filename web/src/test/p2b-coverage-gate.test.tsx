import { render, screen, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";
import { ReviewTabPanel } from "@/components/ReviewTabPanel";
import { server } from "@/test/setup";

function makeReviewPayload(overrides: Record<string, unknown> = {}) {
  return {
    application_id: "APP-COV-1",
    status: "pending_review",
    flags: [],
    verification_checks: [],
    declared_monthly_income: 120000,
    verified_net_salary: 120000,
    raw_probability: null,
    calibrated_probability: null,
    calibrated_risk_display: "Insufficient inputs",
    zone: "unavailable",
    top_factors: [],
    top_factors_note: "Statistical associations.",
    recommendation: "manual_review",
    applicable_rule_ids: ["R-1.3", "R-1.4"],
    rule_reasons: {
      insufficient_model_inputs: "Model input coverage is below minimum threshold.",
    },
    supporting_rules: [],
    memo_text:
      "Insufficient model inputs for numeric risk presentation. manual_review R-1.3 R-1.4 advisory.",
    memo_source: "template",
    requires_second_review: false,
    pending_stage: "human_approval",
    allowed_actions: ["approve", "decline", "escalate"],
    first_review: null,
    validation_error: null,
    advisory_notice: "Advisory only.",
    input_coverage: 13 / 205,
    supplied_inputs_count: 13,
    total_model_features: 205,
    score_status: "insufficient_inputs",
    ...overrides,
  };
}

describe("ReviewTabPanel coverage gate (P2b)", () => {
  it("renders coverage chip and gated panel when score_status is insufficient_inputs", async () => {
    server.use(
      http.get("/api/bff/policy/rules", () =>
        HttpResponse.json({
          policy_version: "v1",
          thresholds: { t_low_percent: 13.2, t_high_percent: 29.0 },
          total: 0,
          rules: [],
        }),
      ),
      http.get("/api/bff/applications/APP-COV-1/review", () =>
        HttpResponse.json(makeReviewPayload()),
      ),
    );

    render(
      <ReviewTabPanel
        applicationId="APP-COV-1"
        appStatus="pending_review"
        officerId="officer1"
        officerRole="officer"
        rateLimitSeconds={0}
        onRateLimit={() => {}}
        onServerWaking={() => {}}
        onGoToDocumentTab={() => {}}
        onDecisionRecorded={() => {}}
      />,
    );

    await waitFor(() => {
      expect(screen.getByTestId("coverage-chip")).toHaveTextContent(
        "Model input coverage 13 of 205",
      );
    });
    expect(screen.getByTestId("coverage-gated-panel")).toHaveTextContent(
      "Not enough inputs to assess",
    );
    expect(screen.queryByRole("img", { name: /Risk gauge/i })).not.toBeInTheDocument();
  });

  it("renders numeric risk gauge when score_status is scored", async () => {
    server.use(
      http.get("/api/bff/policy/rules", () =>
        HttpResponse.json({
          policy_version: "v1",
          thresholds: { t_low_percent: 13.2, t_high_percent: 29.0 },
          total: 0,
          rules: [],
        }),
      ),
      http.get("/api/bff/applications/APP-COV-2/review", () =>
        HttpResponse.json(
          makeReviewPayload({
            application_id: "APP-COV-2",
            score_status: "scored",
            calibrated_probability: 0.112,
            calibrated_risk_display: "11.20%",
            zone: "low",
            supplied_inputs_count: 120,
          }),
        ),
      ),
    );

    render(
      <ReviewTabPanel
        applicationId="APP-COV-2"
        appStatus="pending_review"
        officerId="officer1"
        officerRole="officer"
        rateLimitSeconds={0}
        onRateLimit={() => {}}
        onServerWaking={() => {}}
        onGoToDocumentTab={() => {}}
        onDecisionRecorded={() => {}}
      />,
    );

    await waitFor(() => {
      expect(screen.getByTestId("coverage-chip")).toHaveTextContent(
        "Model input coverage 120 of 205",
      );
    });
    expect(screen.queryByTestId("coverage-gated-panel")).not.toBeInTheDocument();
    expect(screen.getAllByText("11.20%").length).toBeGreaterThanOrEqual(1);
  });
});
