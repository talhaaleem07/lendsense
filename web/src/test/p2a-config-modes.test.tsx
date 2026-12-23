import { describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { server } from "@/test/setup";
import { Banner } from "@/components/ui/Banner";
import { NewApplicationView } from "@/components/NewApplicationView";
import { ApplicationDetailView } from "@/components/ApplicationDetailView";
import { DEFAULT_PUBLIC_CONFIG } from "@/lib/public-config";
import type { PublicConfig } from "@/lib/schemas";

const PROD_CONFIG: PublicConfig = {
  ...DEFAULT_PUBLIC_CONFIG,
  deployment_mode: "production",
  demo_mode: false,
  samples_enabled: false,
  max_upload_bytes: 5 * 1024 * 1024,
  max_pdf_pages: 10,
};

describe("P2a Demo vs Production Mode UI", () => {
  it("renders demo banner & presets in demo mode, and advisory banner without presets in production", async () => {
    const { rerender } = render(<Banner configOverride={DEFAULT_PUBLIC_CONFIG} />);
    expect(screen.getByText(/Portfolio demo\./i)).toBeInTheDocument();

    rerender(<Banner configOverride={PROD_CONFIG} />);
    expect(screen.queryByText(/Portfolio demo\./i)).not.toBeInTheDocument();
    expect(screen.getByText(/Advisory only\./i)).toBeInTheDocument();

    render(<NewApplicationView configOverride={PROD_CONFIG} />);
    expect(screen.queryByText("Fictional Demo Presets")).not.toBeInTheDocument();
    expect(screen.getByText("Enter applicant and loan details for underwriting.")).toBeInTheDocument();
  });

  it("shows production upload limits (5 MB, 10 pages) without demo marker badge", async () => {
    server.use(
      http.get("*/api/bff/applications/APP-PROD1/audit", () =>
        HttpResponse.json({ application_id: "APP-PROD1", events: [] })
      ),
      http.get("*/api/bff/applications/APP-PROD1", () =>
        HttpResponse.json({
          application_id: "APP-PROD1",
          status: "document_uploaded",
          full_name: "Nadia Tahir",
          employer_name: "Northwind Engineering",
          designation: "Engineer",
          employment_years: 3.5,
          declared_monthly_income: 120000,
          requested_loan_amount: 450000,
          loan_term_months: 24,
          client_reference: null,
          created_by: "OFF-01",
          created_at: "2026-12-18T08:00:00Z",
          updated_at: "2026-12-18T08:05:00Z",
          model_inputs: {},
          latest_document: {
            document_id: "DOC-PROD1",
            application_id: "APP-PROD1",
            version: 1,
            original_filename: "salary_nov.pdf",
            content_type: "application/pdf",
            size_bytes: 102400,
            sha256: "a".repeat(64),
            page_count: 2,
            demo_marker_verified: false,
            uploaded_by: "OFF-01",
            uploaded_at: "2026-12-18T08:05:00Z",
          },
          latest_score: null,
          latest_decision: null,
          last_score_error: null,
        })
      )
    );

    render(
      <ApplicationDetailView
        applicationId="APP-PROD1"
        officerRole="officer"
        officerId="OFF-01"
        initialTab="document"
        configOverride={PROD_CONFIG}
      />
    );

    await screen.findByText("Salary Slip Upload");
    expect(screen.queryByText(/Demo Mode/i)).not.toBeInTheDocument();
    expect(screen.queryByText("Demo marker verified")).not.toBeInTheDocument();
    expect(screen.getByText(/Max 5 MB • 1–10 pages/i)).toBeInTheDocument();
  });
});
