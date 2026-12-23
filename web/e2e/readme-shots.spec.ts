import { expect, test, type Locator, type Page } from "@playwright/test";
import { mkdirSync } from "node:fs";
import { join } from "node:path";
import {
  createFromSample,
  loginAndLand,
  logout,
  openTab,
  runAssistantUntilReady,
  SCREENSHOT_DIR,
  submitDecision,
  uploadSlip,
} from "./helpers";

async function shotViewport(page: Page, name: string): Promise<void> {
  mkdirSync(SCREENSHOT_DIR, { recursive: true });
  await page.screenshot({
    path: join(SCREENSHOT_DIR, name),
    fullPage: false,
    animations: "disabled",
    mask: [page.locator('input[type="password"], input[name="password"]')],
  });
}

async function shotElement(
  page: Page,
  locator: Locator,
  name: string,
  maxHeight = 1350,
): Promise<void> {
  mkdirSync(SCREENSHOT_DIR, { recursive: true });
  await locator.evaluate((el) => el.scrollIntoView({ block: "start", behavior: "instant" }));
  const box = await locator.boundingBox();
  if (!box || box.height <= 0 || box.width <= 0) {
    throw new Error(`Cannot capture ${name}: invalid bounding box`);
  }
  if (box.height <= maxHeight) {
    await locator.screenshot({
      path: join(SCREENSHOT_DIR, name),
      animations: "disabled",
      mask: [page.locator('input[type="password"], input[name="password"]')],
    });
    return;
  }
  // Element taller than maxHeight: capture top maxHeight px from viewport-aligned top
  const clipH = Math.min(maxHeight, page.viewportSize()?.height ?? maxHeight);
  await page.screenshot({
    path: join(SCREENSHOT_DIR, name),
    animations: "disabled",
    clip: {
      x: Math.max(0, Math.floor(box.x)),
      y: Math.max(0, Math.floor(box.y)),
      width: Math.ceil(box.width),
      height: clipH,
    },
    mask: [page.locator('input[type="password"], input[name="password"]')],
  });
}

async function shotSpan(
  page: Page,
  topLocator: Locator,
  bottomLocator: Locator,
  name: string,
  maxHeight = 1350,
): Promise<void> {
  mkdirSync(SCREENSHOT_DIR, { recursive: true });
  await topLocator.evaluate((el) => el.scrollIntoView({ block: "start", behavior: "instant" }));
  const topBox = await topLocator.boundingBox();
  const botBox = await bottomLocator.boundingBox();
  if (!topBox || !botBox) {
    throw new Error(`Cannot capture span ${name}`);
  }
  const x = Math.max(0, Math.floor(Math.min(topBox.x, botBox.x)));
  const y = Math.max(0, Math.floor(topBox.y));
  const right = Math.ceil(Math.max(topBox.x + topBox.width, botBox.x + botBox.width));
  const fullHeight = Math.ceil(botBox.y + botBox.height - y);
  const vpH = page.viewportSize()?.height ?? 900;
  const height = Math.max(100, Math.min(fullHeight, maxHeight, vpH - y));
  await page.screenshot({
    path: join(SCREENSHOT_DIR, name),
    animations: "disabled",
    clip: {
      x,
      y,
      width: Math.max(100, right - x),
      height,
    },
    mask: [page.locator('input[type="password"], input[name="password"]')],
  });
}

test("Capture 15 cropped README & portfolio screenshots", async ({ page }) => {
  test.setTimeout(600_000);

  // 1. Login
  await page.goto("/login", { waitUntil: "networkidle" });
  await shotViewport(page, "01_login.png");

  // 2 & 3. Create clean case APP-0036
  await loginAndLand(page, "E2E_OFFICER1");
  await page.goto("/applications/new", { waitUntil: "networkidle" });
  await page.getByLabel("Load a fictional sample").selectOption("APP-0036");
  await expect(page.getByLabel("Full name")).not.toHaveValue("");
  await shotElement(page, page.locator("main"), "03_new_application.png", 900);
  await page.getByRole("button", { name: /^Create application$/ }).click();
  await expect(page).toHaveURL(/\/applications\/APP-[0-9A-Fa-f]{8}$/, { timeout: 45_000 });
  const cleanId = page.url().split("/").pop()!;

  // 4. Document upload & scoring
  await uploadSlip(page, "slip_036.pdf");
  await shotElement(page, page.getByRole("tabpanel"), "04_document_upload.png", 900);
  await runAssistantUntilReady(page);

  // 5, 6, 7, 8. Review sections
  await openTab(page, "Review");
  const riskRegion = page.locator("section[aria-labelledby='review-risk-heading']");
  await expect(riskRegion.getByText(/\d+(\.\d+)?\s?%/).first()).toBeVisible({ timeout: 60_000 });
  await expect(page.getByText("The risk number comes only from the credit model")).toBeVisible();

  const recRegion = page.locator("section[aria-labelledby='review-rec-heading']");
  await shotSpan(page, recRegion, riskRegion, "05_review_risk_and_factors.png", 1350);

  const verifyRegion = page.locator("section[aria-labelledby='review-verification-heading']");
  const policyRegion = page.locator("section[aria-labelledby='review-policy-heading']");
  await shotSpan(page, verifyRegion, policyRegion, "06_review_verification_and_citations.png", 1350);

  await page.getByRole("button", { name: /^R-\d+\.\d+/ }).first().click();
  const ruleDialog = page.getByRole("dialog");
  await expect(ruleDialog).toBeVisible();
  await shotElement(page, ruleDialog, "07_rule_dialog.png", 900);
  await page.keyboard.press("Escape");
  await expect(ruleDialog).toBeHidden();

  const memoRegion = page.locator("section[aria-labelledby='review-memo-heading']");
  const decisionRegion = page.locator("section[aria-labelledby='review-decision-heading']");
  await shotSpan(page, memoRegion, decisionRegion, "08_memo_and_decision.png", 1350);

  // Submit approval -> 11. Audit timeline
  await submitDecision(page, "Approve");
  await expect(page.getByText(/decided/i).first()).toBeVisible({ timeout: 60_000 });
  await openTab(page, "Audit");
  const timeline = page.getByRole("list", { name: "Application audit events" });
  await expect(timeline.getByText(/decision/i).first()).toBeVisible({ timeout: 30_000 });
  await shotElement(page, page.getByRole("tabpanel"), "11_audit_timeline.png", 900);

  // 2. List & 14, 15 Mobile shots
  await page.goto("/applications", { waitUntil: "networkidle" });
  await expect(page.getByText(cleanId).first()).toBeVisible();
  await shotViewport(page, "02_list.png");

  await page.setViewportSize({ width: 390, height: 844 });
  await shotViewport(page, "14_mobile_list.png");
  await page.goto(`/applications/${cleanId}`, { waitUntil: "networkidle" });
  await openTab(page, "Review");
  await expect(page.getByText("The risk number comes only from the credit model")).toBeVisible({ timeout: 30_000 });
  await shotViewport(page, "15_mobile_review.png");
  await page.setViewportSize({ width: 1440, height: 900 });
  await logout(page);

  // 9 & 10. Injection + Refusal + Four-Eyes Second Review (APP-0015)
  await loginAndLand(page, "E2E_OFFICER1");
  const injId = await createFromSample(page, "APP-0015");
  await uploadSlip(page, "slip_015.pdf");
  await runAssistantUntilReady(page);
  await logout(page);

  await loginAndLand(page, "E2E_SENIOR1");
  await page.goto(`/applications/${injId}`, { waitUntil: "networkidle" });
  await openTab(page, "Review");
  await submitDecision(page, "Approve");
  const refusal = page.getByRole("alert").filter({ hasText: "Decision refused" });
  await expect(refusal).toBeVisible({ timeout: 30_000 });
  await shotElement(page, page.locator("section[aria-labelledby='review-decision-heading']"), "09_refusal_message.png", 900);

  await submitDecision(page, "Request documents", "Quarantined slip (R-9.x); requesting a clean original.");
  await expect(page.getByText(/awaiting.?(second|2nd).?review/i).first()).toBeVisible({ timeout: 60_000 });
  await logout(page);

  await loginAndLand(page, "E2E_SENIOR2");
  await page.goto(`/applications/${injId}`, { waitUntil: "networkidle" });
  await openTab(page, "Review");
  await expect(page.getByText("First Review Summary")).toBeVisible({ timeout: 30_000 });
  await shotElement(page, page.locator("section[aria-labelledby='review-decision-heading']"), "10_second_review.png", 900);
  await logout(page);

  // 12 & 13. Admin Verify + Admin Monitoring
  await loginAndLand(page, "E2E_ADMIN", /\/admin$/);
  await page.getByRole("button", { name: "Verify audit chain" }).click();
  await expect(page.getByText(/Audit chain verified/i)).toBeVisible({ timeout: 30_000 });
  const verifyCard = page.getByText("Tamper-Evident Audit Chain Verification").locator("xpath=ancestor::section[1]");
  await shotElement(page, verifyCard, "12_admin_verify.png", 900);

  await page.getByRole("button", { name: /Refresh metrics/i }).click();
  await expect(page.getByText(/Buffered Requests/i)).toBeVisible({ timeout: 30_000 });
  await page.getByRole("button", { name: /Refresh drift/i }).click();
  await expect(page.getByText(/Samples:/i)).toBeVisible({ timeout: 30_000 });
  const monSection = page.locator("section[aria-labelledby='monitoring-heading']");
  await shotElement(page, monSection, "13_admin_monitoring.png", 900);
});
