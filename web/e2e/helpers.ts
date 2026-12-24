import { expect, type Page } from "@playwright/test";
import { mkdirSync } from "node:fs";
import { join, resolve } from "node:path";

// Screenshots go to <repo>/reports/ui/ with stable names.
// Playwright transpiles specs to CommonJS here (package.json has no "type": "module").
const here = __dirname;
export const SCREENSHOT_DIR = resolve(here, "..", "..", "reports", "ui");
export const SLIP_DIR = resolve(here, "..", "public", "demo", "slips");

export type OfficerKey =
  | "E2E_OFFICER1"
  | "E2E_OFFICER2"
  | "E2E_SENIOR1"
  | "E2E_SENIOR2"
  | "E2E_ADMIN"
  | "E2E_LOCKOUT";

export interface Credentials {
  username: string;
  password: string;
  officerId: string;
}

/** Credentials come only from the harness's child-process environment; never logged. */
export function creds(key: OfficerKey): Credentials {
  const username = process.env[`${key}_USER`];
  const password = process.env[`${key}_PASS`];
  const officerId = process.env[`${key}_ID`] ?? "";
  if (!username || !password) {
    throw new Error(`Missing E2E credentials for ${key}; run through \`npm run e2e\`.`);
  }
  return { username, password, officerId };
}

export async function shot(page: Page, name: string, opts: { fullPage?: boolean } = {}): Promise<void> {
  mkdirSync(SCREENSHOT_DIR, { recursive: true });
  // Always mask the password input so no typed value could appear, even as dots.
  await page.screenshot({
    path: join(SCREENSHOT_DIR, name),
    fullPage: opts.fullPage ?? false,
    mask: [page.locator('input[type="password"], input[name="password"]')],
  });
}

export async function login(page: Page, key: OfficerKey): Promise<void> {
  const c = creds(key);
  await page.goto("/login", { waitUntil: "networkidle" });
  const userInput = page.getByLabel("Email");
  const pwInput = page.locator('input[name="password"]');
  await userInput.fill(c.username);
  await pwInput.fill(c.password);
  // Ensure React hydration did not reset the controlled password input.
  await expect(userInput).toHaveValue(c.username);
  await expect(pwInput).toHaveValue(c.password);
  await page.getByRole("button", { name: /^Sign in$/ }).click();
}

export async function loginAndLand(page: Page, key: OfficerKey, landing: RegExp = /\/applications$/): Promise<void> {
  await login(page, key);
  for (let attempt = 0; attempt < 4; attempt += 1) {
    try {
      await expect(page).toHaveURL(landing, { timeout: 30_000 });
      return;
    } catch {
      const wakingAlert = page.getByRole("alert").filter({ hasText: /waking up/i });
      if ((await wakingAlert.count()) > 0) {
        // Wait for the waking banner to clear, then click Sign in again.
        await expect(page.getByText(/The demo server is waking up/)).toBeHidden({ timeout: 60_000 }).catch(() => {});
        await page.getByRole("button", { name: /^Sign in$/ }).click();
        continue;
      }
      throw new Error(`loginAndLand(${key}) stayed on ${page.url()}`);
    }
  }
  await expect(page).toHaveURL(landing, { timeout: 60_000 });
}

export async function logout(page: Page): Promise<void> {
  await page.getByRole("button", { name: /Account menu/i }).click();
  await page.getByRole("menuitem", { name: /Sign out/i }).click();
  await expect(page).toHaveURL(/\/login/);
}

/** Creates an application from a fictional preset and returns its id (APP-xxxxxxxx). */
export async function createFromSample(page: Page, sampleId: string, screenshotName?: string): Promise<string> {
  await page.goto("/applications/new", { waitUntil: "networkidle" });
  await page.getByLabel("Load a fictional sample").selectOption(sampleId);
  await expect(page.getByLabel("Full name")).not.toHaveValue("");
  if (screenshotName) await shot(page, screenshotName, { fullPage: true });
  await page.getByRole("button", { name: "Continue" }).click();
  await expect(page.getByLabel(/Requested loan amount/i)).toBeVisible();
  await page.getByRole("button", { name: "Continue" }).click();
  await expect(page.getByLabel(/Employer name/i)).toBeVisible();
  await page.getByRole("button", { name: "Continue" }).click();
  await expect(page.getByRole("button", { name: /^Create application$/ })).toBeVisible();
  await page.getByRole("button", { name: /^Create application$/ }).click();
  await expect(page).toHaveURL(/\/applications\/APP-[0-9A-Fa-f]{8}$/, { timeout: 45_000 });
  const id = page.url().split("/").pop();
  if (!id) throw new Error("application id missing from URL");
  return id;
}

export async function openTab(page: Page, name: "Summary" | "Document & Scoring" | "Review" | "Audit"): Promise<void> {
  await page.getByRole("tab", { name }).click();
}

export async function uploadFile(
  page: Page,
  file: string | { name: string; mimeType: string; buffer: Buffer },
): Promise<void> {
  await openTab(page, "Document & Scoring");
  await page.getByLabel("Choose PDF salary slip file").setInputFiles(file);
}

export async function uploadSlip(page: Page, slipFilename: string): Promise<void> {
  await uploadFile(page, join(SLIP_DIR, slipFilename));
  await expect(page.getByText(/Version 1|v1\b/).first()).toBeVisible({ timeout: 30_000 });
}

/** Clicks "Run assistant" (POST /score?wait=false) and waits until the case is ready for review. */
export async function runAssistantUntilReady(page: Page): Promise<void> {
  await openTab(page, "Document & Scoring");
  await page.getByRole("button", { name: /^Run assistant$/ }).click();
  await expect(page.getByText("Ready for review", { exact: true }).first()).toBeVisible({ timeout: 260_000 });
}

/** Selects an action, optionally types a reason, submits and confirms. */
export async function submitDecision(page: Page, action: "Approve" | "Decline" | "Request documents" | "Escalate", reason = ""): Promise<void> {
  await page.getByRole("radio", { name: new RegExp(`^${action}`) }).check();
  const reasonBox = page.getByLabel(/Written rationale/);
  await reasonBox.fill(reason);
  await page.getByRole("button", { name: /^Submit decision$/ }).click();
  const dialog = page.getByRole("dialog", { name: "Confirm Underwriting Decision" });
  await expect(dialog).toBeVisible();
  await dialog.getByRole("button", { name: /^Confirm decision$/ }).click();
}

/** A tiny one-page PDF WITHOUT the demo marker (valid structure, parseable by pypdf). */
export function pdfWithoutDemoMarker(): Buffer {
  const objects = [
    "<< /Type /Catalog /Pages 2 0 R >>",
    "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
    "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
    null,
    "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
  ];
  const stream = "BT /F1 12 Tf 20 100 Td (Ordinary payslip without marker) Tj ET";
  objects[3] = `<< /Length ${stream.length} >>\nstream\n${stream}\nendstream`;
  let body = "%PDF-1.4\n";
  const offsets: number[] = [];
  objects.forEach((obj, i) => {
    offsets.push(Buffer.byteLength(body, "latin1"));
    body += `${i + 1} 0 obj\n${obj}\nendobj\n`;
  });
  const xref = Buffer.byteLength(body, "latin1");
  body += `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`;
  for (const off of offsets) body += `${String(off).padStart(10, "0")} 00000 n \n`;
  body += `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF\n`;
  return Buffer.from(body, "latin1");
}
