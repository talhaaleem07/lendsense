import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import axe from "axe-core";
import { describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { server } from "@/test/setup";
import { LoginView } from "@/components/LoginView";
import { ApplicationsListView } from "@/components/ApplicationsListView";
import { NewApplicationView } from "@/components/NewApplicationView";
import { ApplicationDetailView } from "@/components/ApplicationDetailView";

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
});
