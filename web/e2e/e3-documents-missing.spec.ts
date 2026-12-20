import { expect, test } from "@playwright/test";
import {
  createFromSample,
  loginAndLand,
  logout,
  openTab,
  pdfWithoutDemoMarker,
  runAssistantUntilReady,
  submitDecision,
  uploadFile,
  uploadSlip,
} from "./helpers";

test("E3 upload error paths and missing-field request_documents", async ({ page }) => {
  await loginAndLand(page, "E2E_OFFICER1");
  await createFromSample(page, "APP-0024");

  const uploadAlert = page.getByRole("alert");

  // Non-PDF file.
  await uploadFile(page, { name: "notes.txt", mimeType: "text/plain", buffer: Buffer.from("plain text, not a PDF") });
  await expect(uploadAlert.filter({ hasText: /PDF/ }).first()).toBeVisible();

  // Oversized file (> 2 MB) with a PDF header.
  const big = Buffer.concat([Buffer.from("%PDF-1.4\n"), Buffer.alloc(2 * 1024 * 1024 + 10, 0x20)]);
  await uploadFile(page, { name: "big.pdf", mimeType: "application/pdf", buffer: big });
  await expect(uploadAlert.filter({ hasText: /2 MB/ }).first()).toBeVisible();

  // Valid PDF without the demo marker -> demo_document_rejected.
  await uploadFile(page, { name: "plain.pdf", mimeType: "application/pdf", buffer: pdfWithoutDemoMarker() });
  await expect(uploadAlert.filter({ hasText: "Only synthetic demo documents are accepted" }).first()).toBeVisible({ timeout: 30_000 });

  // The real fictional slip for the missing-field sample.
  await uploadSlip(page, "slip_024.pdf");
  await runAssistantUntilReady(page);
  await openTab(page, "Review");
  await expect(page.getByText(/request.?documents|Request documents/i).first()).toBeVisible({ timeout: 30_000 });
  await submitDecision(page, "Request documents");
  await expect(page.getByText(/documents.?requested|Documents requested/i).first()).toBeVisible({ timeout: 60_000 });
  await logout(page);
});
