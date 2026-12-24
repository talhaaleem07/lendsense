import { expect, test } from "@playwright/test";
import { mkdirSync } from "node:fs";
import { join, resolve } from "node:path";
import {
  createFromSample,
  login,
  loginAndLand,
  logout,
  openTab,
  runAssistantUntilReady,
  submitDecision,
  uploadSlip,
} from "./helpers";

const OUT_DIR = resolve(__dirname, "..", "..", "reports", "ui_redesign");

test("part 1: review desktop/mobile, decision card, and audit timeline", async ({ page }) => {
  test.setTimeout(300_000);
  mkdirSync(OUT_DIR, { recursive: true });

  await page.setViewportSize({ width: 1280, height: 800 });
  await loginAndLand(page, "E2E_OFFICER1");
  await createFromSample(page, "APP-0036");
  await uploadSlip(page, "slip_036.pdf");
  await runAssistantUntilReady(page);
  await openTab(page, "Review");
  await expect(page.getByText("The risk number comes only from the credit model")).toBeVisible({
    timeout: 60_000,
  });
  await page.screenshot({ path: join(OUT_DIR, "p6-review-desktop.png"), fullPage: false });

  const decisionCard = page.getByRole("complementary", { name: /Human Underwriting Decision/i });
  await decisionCard.screenshot({ path: join(OUT_DIR, "p6-decision-card.png") });

  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({ path: join(OUT_DIR, "p6-review-mobile.png"), fullPage: false });
  await page.setViewportSize({ width: 1280, height: 800 });

  await submitDecision(page, "Approve");
  await expect(page.getByText(/decided/i).first()).toBeVisible({ timeout: 60_000 });
  await openTab(page, "Audit");
  const timeline = page.getByRole("list", { name: "Application audit events" });
  await expect(timeline).toBeVisible({ timeout: 30_000 });
  await page.screenshot({ path: join(OUT_DIR, "p6-audit-timeline.png"), fullPage: false });
  await logout(page);
});

test("part 2: refusal and second-review stepper", async ({ page }) => {
  test.setTimeout(300_000);
  mkdirSync(OUT_DIR, { recursive: true });

  await page.setViewportSize({ width: 1280, height: 800 });
  await loginAndLand(page, "E2E_OFFICER1");
  const app2 = await createFromSample(page, "APP-0015");
  await uploadSlip(page, "slip_015.pdf");
  await runAssistantUntilReady(page);
  await logout(page);

  await loginAndLand(page, "E2E_SENIOR1");
  await page.goto(`/applications/${app2}`);
  await openTab(page, "Review");
  await submitDecision(page, "Approve");
  const refusal = page.getByRole("alert").filter({ hasText: "Decision refused" });
  await expect(refusal).toBeVisible({ timeout: 30_000 });
  await refusal.screenshot({ path: join(OUT_DIR, "p6-refusal.png") });

  await submitDecision(
    page,
    "Request documents",
    "Quarantined slip (R-9.x); requesting a clean original."
  );
  await expect(page.getByText(/awaiting.?(second|2nd).?review/i).first()).toBeVisible({
    timeout: 60_000,
  });
  await logout(page);

  await loginAndLand(page, "E2E_SENIOR2");
  await page.goto(`/applications/${app2}`);
  await openTab(page, "Review");
  await expect(page.getByText("First Review Summary")).toBeVisible({ timeout: 30_000 });
  await page
    .getByRole("complementary", { name: /Human Underwriting Decision/i })
    .screenshot({ path: join(OUT_DIR, "p6-second-review-stepper.png") });
  await logout(page);
});

test("part 3: admin overview, monitoring, and users", async ({ page }) => {
  test.setTimeout(180_000);
  mkdirSync(OUT_DIR, { recursive: true });

  await page.setViewportSize({ width: 1280, height: 800 });
  await login(page, "E2E_ADMIN");
  await expect(page).toHaveURL(/\/admin$/, { timeout: 90_000 });
  await page.getByRole("button", { name: /^Verify audit chain$/ }).click();
  await expect(page.getByText("Audit chain verified — OK")).toBeVisible({ timeout: 30_000 });
  await page.screenshot({ path: join(OUT_DIR, "p6-admin-overview.png"), fullPage: false });

  await page.getByRole("tab", { name: "Monitoring" }).click();
  await page.getByRole("button", { name: /Refresh metrics/i }).click();
  await expect(page.getByText("/applications").first()).toBeVisible({ timeout: 30_000 });
  await page.screenshot({ path: join(OUT_DIR, "p6-admin-monitoring.png"), fullPage: false });

  await page.getByRole("tab", { name: "Users" }).click();
  await expect(page.getByRole("button", { name: /Invite staff user/i })).toBeVisible({
    timeout: 30_000,
  });
  await page.screenshot({ path: join(OUT_DIR, "p6-admin-users.png"), fullPage: false });
  await logout(page);
});
