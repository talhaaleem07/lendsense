import { describe, expect, it, vi } from "vitest";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import axe from "axe-core";
import { server } from "@/test/setup";
import { ApplicationsListView } from "@/components/ApplicationsListView";
import { NewApplicationView } from "@/components/NewApplicationView";
import { ApplicationDetailView } from "@/components/ApplicationDetailView";
import { matchBffRoute } from "@/lib/bff-security";
import { DEFAULT_PUBLIC_CONFIG } from "@/lib/public-config";

async function expectNoAxeViolations(container: HTMLElement) {
  const results = await axe.run(container, {
    rules: {
      "color-contrast": { enabled: false },
    },
  });
  expect(results.violations).toEqual([]);
}

describe("P5 ApplicationsListView, NewApplicationView, ApplicationDetailView & BFF streaming", () => {
  it("supports My queue, search q, status/zone filters, sort, pagination, no-results, and passes axe", async () => {
    const requestedUrls: string[] = [];
    server.use(
      http.get("*/api/bff/applications", ({ request }) => {
        requestedUrls.push(request.url);
        const url = new URL(request.url);
        const q = url.searchParams.get("q") ?? "";
        const zone = url.searchParams.get("zone") ?? "";
        if (q === "nobody") {
          return HttpResponse.json({ items: [], total: 0, limit: 20, offset: 0 });
        }
        return HttpResponse.json({
          items: [
            {
              application_id: "APP-P5-1",
              status: "pending_review",
              full_name: "Sanaullah Khan",
              employer_name: "Indus Power",
              designation: "Analyst",
              employment_years: 4,
              declared_monthly_income: 150000,
              requested_loan_amount: 600000,
              loan_term_months: 24,
              client_reference: "REF-INDUS-1",
              created_by: "OFF-01",
              created_at: "2026-12-20T10:00:00Z",
              updated_at: "2026-12-20T10:05:00Z",
              latest_document_version: 1,
              latest_zone: zone || "low",
              latest_recommendation: "approve",
              requires_second_review: false,
            },
          ],
          total: 25,
          limit: 20,
          offset: Number(url.searchParams.get("offset") ?? 0),
        });
      })
    );

    const { container } = render(<ApplicationsListView officerRole="officer" />);
    expect((await screen.findAllByText("Sanaullah Khan")).length).toBeGreaterThan(0);

    // My queue quick filter toggles my_queue=true
    fireEvent.click(screen.getByRole("button", { name: /My queue/i }));
    await waitFor(() => {
      expect(requestedUrls.some((u) => u.includes("my_queue=true"))).toBe(true);
    });

    // Zone & Sort filters
    fireEvent.change(screen.getByLabelText("Risk zone"), { target: { value: "medium" } });
    fireEvent.change(screen.getByLabelText("Sort by"), { target: { value: "amount" } });
    await waitFor(() => {
      expect(
        requestedUrls.some((u) => u.includes("zone=medium") && u.includes("sort=amount"))
      ).toBe(true);
    });

    // Pagination Next page -> offset=20
    fireEvent.click(screen.getByRole("button", { name: /Next/i }));
    await waitFor(() => {
      expect(requestedUrls.some((u) => u.includes("offset=20"))).toBe(true);
    });

    // Search q="nobody" -> empty no-results state
    const searchInput = screen.getByLabelText(/Search applicant or reference/i);
    fireEvent.change(searchInput, { target: { value: "nobody" } });
    fireEvent.submit(searchInput.closest("form")!);
    await screen.findByText("No matching applications");

    await expectNoAxeViolations(container);
  });

  it("navigates 4-step wizard (back/next/summary) without writing PII to browser storage and passes axe", async () => {
    const setItemSpy = vi.spyOn(Storage.prototype, "setItem");
    server.use(
      http.get("*/api/bff/demo/samples", () => HttpResponse.json([]))
    );

    const { container } = render(<NewApplicationView configOverride={DEFAULT_PUBLIC_CONFIG} />);

    // Step 1: Applicant
    fireEvent.change(screen.getByLabelText(/Full name/i), { target: { value: "Hina Qureshi" } });
    fireEvent.click(screen.getByRole("button", { name: "Continue" }));

    // Step 2: Loan
    const loanAmountInput = await screen.findByLabelText(/Requested loan amount/i);
    fireEvent.change(loanAmountInput, {
      target: { value: "450000" },
    });
    fireEvent.change(screen.getByLabelText(/Loan term/i), {
      target: { value: "24" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Continue" }));

    // Step 3: Employment & model inputs
    const employerInput = await screen.findByLabelText(/Employer name/i);
    fireEvent.change(employerInput, {
      target: { value: "Lahore Logistics" },
    });
    fireEvent.change(screen.getByLabelText(/Employment years/i), { target: { value: "5" } });
    fireEvent.change(screen.getByLabelText(/Declared monthly income/i), {
      target: { value: "160000" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Continue" }));

    // Step 4: Review & create -> Back works and preserves state
    await screen.findByRole("button", { name: "Create application" });
    expect(screen.getByText("Hina Qureshi")).toBeInTheDocument();
    expect(screen.getByText("Lahore Logistics")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Back" }));
    await screen.findByLabelText(/Employer name/i);

    expect(setItemSpy).not.toHaveBeenCalled();
    await expectNoAxeViolations(container);
    setItemSpy.mockRestore();
  });

  it("maps Document tab error codes, renders Open document link, and displays 5-step Assistant progress", async () => {
    let uploadAttempt = 0;
    const errorCodes = [
      "document_encrypted",
      "document_active_content",
      "document_no_text",
      "document_too_many_pages",
    ];

    server.use(
      http.get("*/api/bff/applications/APP-DOC-5/audit", () =>
        HttpResponse.json({ application_id: "APP-DOC-5", events: [] })
      ),
      http.get("*/api/bff/applications/APP-DOC-5", () =>
        HttpResponse.json({
          application_id: "APP-DOC-5",
          status: "document_uploaded",
          full_name: "Tariq Mehmood",
          employer_name: "Karachi Port",
          designation: "Supervisor",
          employment_years: 6,
          declared_monthly_income: 140000,
          requested_loan_amount: 400000,
          loan_term_months: 24,
          client_reference: "REF-KP-5",
          created_by: "OFF-01",
          created_at: "2026-12-20T09:00:00Z",
          updated_at: "2026-12-20T09:05:00Z",
          model_inputs: {},
          latest_document: {
            document_id: "DOC-5",
            application_id: "APP-DOC-5",
            version: 2,
            original_filename: "salary_v2.pdf",
            content_type: "application/pdf",
            size_bytes: 51200,
            sha256: "b".repeat(64),
            page_count: 1,
            demo_marker_verified: true,
            uploaded_by: "OFF-01",
            uploaded_at: "2026-12-20T09:05:00Z",
          },
          latest_score: null,
          latest_decision: null,
          last_score_error: null,
        })
      ),
      http.post("*/api/bff/applications/APP-DOC-5/documents", () => {
        const code = errorCodes[uploadAttempt++] ?? "demo_document_rejected";
        return HttpResponse.json(
          { error: { code, message: `Rejected: ${code}`, request_id: "req-p5-doc" } },
          { status: 422 }
        );
      }),
      http.post("*/api/bff/applications/APP-DOC-5/score", () =>
        HttpResponse.json(
          {
            error: {
              code: "daily_quota_reached",
              message: "The daily assistant quota is used up; try again tomorrow (UTC).",
              request_id: "req-p5-score",
            },
          },
          { status: 429 }
        )
      )
    );

    const { container } = render(
      <ApplicationDetailView
        applicationId="APP-DOC-5"
        officerRole="officer"
        officerId="OFF-01"
        initialTab="document"
        configOverride={DEFAULT_PUBLIC_CONFIG}
      />
    );

    const openDocLink = await screen.findByRole("link", { name: /Open document/i });
    expect(openDocLink).toHaveAttribute(
      "href",
      "/api/bff/applications/APP-DOC-5/documents/2/file"
    );

    const fileInput = screen.getByLabelText("Choose PDF salary slip file") as HTMLInputElement;
    const pdfFile = new File(["%PDF-1.4\ntest\n%%EOF"], "slip.pdf", { type: "application/pdf" });

    // Test all 4 P2a upload error code mappings
    const expectedSnippets = [
      /Encrypted or password-protected PDFs are not supported/i,
      /disallowed active content/i,
      /no selectable text/i,
      /exceeds the 3-page limit/i,
    ];
    for (const snippet of expectedSnippets) {
      await act(async () => {
        fireEvent.change(fileInput, { target: { files: [pdfFile] } });
      });
      expect(await screen.findByText(snippet)).toBeInTheDocument();
    }

    // 5-step Assistant panel & daily_quota_reached friendly error
    expect(screen.getByText("Queued")).toBeInTheDocument();
    expect(screen.getByText("Reading document")).toBeInTheDocument();
    expect(screen.getByText("Drafting memo")).toBeInTheDocument();

    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: /Run assistant/i }));
    });
    expect(await screen.findByText(/daily assistant quota is used up/i)).toBeInTheDocument();

    await expectNoAxeViolations(container);
  });

  it("matches BFF binary stream route for GET /applications/{id}/documents/{version}/file", () => {
    const matched = matchBffRoute("GET", ["applications", "APP-1", "documents", "2", "file"]);
    expect(matched).not.toBeNull();
    expect(matched?.isBinaryStream).toBe(true);
    expect(matched?.upstreamPath).toBe("/applications/APP-1/documents/2/file");

    const blocked = matchBffRoute("POST", ["applications", "APP-1", "documents", "2", "file"]);
    expect(blocked).toBeNull();
  });
});
