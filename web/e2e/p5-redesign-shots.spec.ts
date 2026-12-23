import { expect, test } from "@playwright/test";
import { mkdirSync } from "node:fs";
import { join, resolve } from "node:path";
import { loginAndLand } from "./helpers";

const OUT_DIR = resolve(__dirname, "..", "..", "reports", "ui_redesign");
const SLIP_PATH = resolve(__dirname, "..", "..", "demo", "slips", "slip_036.pdf");

test("capture P5 redesign screenshots (wizard -> upload -> assistant -> list, desktop & 390px mobile)", async ({
  page,
}) => {
  mkdirSync(OUT_DIR, { recursive: true });

  // 1. Login and Applications List (desktop + mobile)
  await page.setViewportSize({ width: 1280, height: 800 });
  await loginAndLand(page, "E2E_OFFICER1", /\/applications$/);
  await expect(page.getByRole("heading", { name: /Loan Applications/i })).toBeVisible();
  await page.screenshot({ path: join(OUT_DIR, "p5-list-desktop.png"), fullPage: false });

  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({ path: join(OUT_DIR, "p5-list-mobile.png"), fullPage: false });

  // 2. New Application 4-step Wizard
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.goto("/applications/new");
  await expect(page.getByRole("heading", { name: /New Loan Application/i })).toBeVisible();

  const sampleSelect = page.getByLabel(/Load a fictional sample/i);
  await expect(sampleSelect).toBeVisible();
  await sampleSelect.selectOption("APP-0036");
  await page.screenshot({ path: join(OUT_DIR, "p5-wizard-step1-desktop.png"), fullPage: false });

  // Step 1 -> 2 -> 3 -> 4
  await page.getByRole("button", { name: "Continue" }).click();
  await expect(page.getByLabel(/Requested loan amount/i)).toBeVisible();
  await page.getByRole("button", { name: "Continue" }).click();
  await expect(page.getByLabel(/Employer name/i)).toBeVisible();
  await page.getByRole("button", { name: "Continue" }).click();
  await expect(page.getByRole("button", { name: "Create application" })).toBeVisible();
  await page.screenshot({ path: join(OUT_DIR, "p5-wizard-summary-desktop.png"), fullPage: false });

  // 3. Create Application -> Detail Summary
  await page.getByRole("button", { name: "Create application" }).click();
  await page.waitForURL(/\/applications\/APP-/);
  await expect(page.getByText("What happens next")).toBeVisible();
  await page.screenshot({ path: join(OUT_DIR, "p5-detail-summary-desktop.png"), fullPage: false });

  // 4. Document Tab -> Upload Slip -> Run Assistant
  const docTab = page.getByRole("tab", { name: /Document & Scoring/i });
  await docTab.click();
  await expect(docTab).toHaveAttribute("aria-selected", "true");
  const fileInput = page.getByLabel("Choose PDF salary slip file");
  await fileInput.setInputFiles(SLIP_PATH);
  await expect(page.getByRole("link", { name: /Open document/i })).toBeVisible({ timeout: 20_000 });
  await page.screenshot({ path: join(OUT_DIR, "p5-detail-document-desktop.png"), fullPage: false });

  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({ path: join(OUT_DIR, "p5-detail-document-mobile.png"), fullPage: false });

  await page.setViewportSize({ width: 1280, height: 800 });
  await page.getByRole("button", { name: /Run assistant/i }).click();
  await expect(page.getByText(/Ready for review/i).or(page.getByText(/Scoring/i).first())).toBeVisible({
    timeout: 20_000,
  });
  await page.screenshot({ path: join(OUT_DIR, "p5-detail-assistant-desktop.png"), fullPage: false });
});
