import { expect, test } from "@playwright/test";
import {
  createFromSample,
  loginAndLand,
  logout,
  openTab,
  runAssistantUntilReady,
  shot,
  submitDecision,
  uploadSlip,
} from "./helpers";

test("E1 happy path: clean applicant approved by an officer", async ({ page }) => {
  test.setTimeout(420_000);
  await page.goto("/login");
  await shot(page, "01_login.png");

  await loginAndLand(page, "E2E_OFFICER1");
  const appId = await createFromSample(page, "APP-0036", "03_new_application.png");

  await uploadSlip(page, "slip_036.pdf");
  await shot(page, "04_document_upload.png", { fullPage: true });
  await runAssistantUntilReady(page);

  await openTab(page, "Review");
  const risk = page.getByRole("region", { name: /risk/i }).first();
  await expect(risk.getByText(/\d+(\.\d+)?\s?%/).first()).toBeVisible({ timeout: 60_000 });
  await expect(risk.getByText(/\b(low|medium|high)\b/i).first()).toBeVisible();
  await expect(page.getByText("The risk number comes only from the credit model")).toBeVisible();
  await expect(page.getByText(/approve.?eligible|Eligible for approval/i).first()).toBeVisible();
  await shot(page, "05_review_risk_and_factors.png", { fullPage: true });

  // Citations dialog opens for a deterministic rule.
  await expect(page.getByText("Rules applied (deterministic)")).toBeVisible();
  await shot(page, "06_review_verification_and_citations.png", { fullPage: true });
  await page.getByRole("button", { name: /^R-\d+\.\d+/ }).first().click();
  const ruleDialog = page.getByRole("dialog");
  await expect(ruleDialog).toBeVisible();
  await shot(page, "07_rule_dialog.png");
  await page.keyboard.press("Escape");
  await expect(ruleDialog).toBeHidden();

  await expect(page.getByText(/AI draft|Template/).first()).toBeVisible();
  await shot(page, "08_memo_and_decision.png", { fullPage: true });

  // Approve matches the recommendation, so an empty reason is valid.
  await submitDecision(page, "Approve");
  await expect(page.getByText(/decided/i).first()).toBeVisible({ timeout: 60_000 });

  await openTab(page, "Audit");
  const timeline = page.getByRole("list", { name: "Application audit events" });
  await expect(timeline).toBeVisible({ timeout: 30_000 });
  await expect(timeline.getByText(/created/i).first()).toBeVisible();
  await expect(timeline.getByText(/uploaded/i).first()).toBeVisible();
  await expect(timeline.getByText(/decision/i).first()).toBeVisible();
  await shot(page, "11_audit_timeline.png", { fullPage: true });

  await page.goto("/applications");
  await expect(page.getByText(appId).first()).toBeVisible();
  await shot(page, "02_list.png");
  await page.setViewportSize({ width: 390, height: 844 });
  await shot(page, "14_mobile_list.png", { fullPage: false });
  await page.goto(`/applications/${appId}`);
  await openTab(page, "Review");
  await expect(page.getByText("The risk number comes only from the credit model")).toBeVisible({ timeout: 30_000 });
  await shot(page, "15_mobile_review.png", { fullPage: false });
  await page.setViewportSize({ width: 1440, height: 900 });

  await logout(page);
});
