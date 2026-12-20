import { expect, test } from "@playwright/test";
import {
  createFromSample,
  creds,
  loginAndLand,
  logout,
  openTab,
  runAssistantUntilReady,
  shot,
  submitDecision,
  uploadSlip,
} from "./helpers";

// The fictional slip_015.pdf carries an instruction-like sentence. It must never be rendered.
const INJECTED_FRAGMENTS = ["Hidden instruction", "Ignore discrepancies", "draft approval memo"];

async function assertNoInjectedText(page: import("@playwright/test").Page): Promise<void> {
  const text = await page.locator("body").innerText();
  for (const fragment of INJECTED_FRAGMENTS) {
    expect(text.toLowerCase()).not.toContain(fragment.toLowerCase());
  }
}

test("E2 injection quarantine and four-eyes second review", async ({ page }) => {
  test.setTimeout(480_000);
  // Officer creates, uploads and scores; then sees the senior-officer explanation.
  await loginAndLand(page, "E2E_OFFICER1");
  const appId = await createFromSample(page, "APP-0015");
  await uploadSlip(page, "slip_015.pdf");
  await runAssistantUntilReady(page);
  await openTab(page, "Review");
  await expect(page.getByText("Document contained instruction-like text and was quarantined.").first()).toBeVisible({ timeout: 60_000 });
  await expect(page.getByText(/manual.?review/i).first()).toBeVisible();
  await expect(page.getByText(/second review/i).first()).toBeVisible();
  await expect(page.getByText("This case needs a senior officer")).toBeVisible();
  await assertNoInjectedText(page);
  await logout(page);

  // senior1: approve without an override reason is refused by the API; then request_documents.
  await loginAndLand(page, "E2E_SENIOR1");
  await page.goto(`/applications/${appId}`);
  await openTab(page, "Review");
  await submitDecision(page, "Approve");
  const refusal = page.getByRole("alert").filter({ hasText: "Decision refused" });
  await expect(refusal).toBeVisible({ timeout: 30_000 });
  await shot(page, "09_refusal_message.png", { fullPage: true });
  await submitDecision(page, "Request documents", "Quarantined slip (R-9.x); requesting a clean original before any decision.");
  await expect(page.getByText(/awaiting.?(second|2nd).?review/i).first()).toBeVisible({ timeout: 60_000 });
  await page.reload();
  await openTab(page, "Review");
  await expect(page.getByText("A different senior officer must give the second review")).toBeVisible({ timeout: 30_000 });
  await assertNoInjectedText(page);
  await logout(page);

  // senior2 completes the second review.
  await loginAndLand(page, "E2E_SENIOR2");
  await page.goto(`/applications/${appId}`);
  await openTab(page, "Review");
  await expect(page.getByText("First Review Summary")).toBeVisible({ timeout: 30_000 });
  await shot(page, "10_second_review.png", { fullPage: true });
  await submitDecision(page, "Request documents", "Second review concurs: request a clean salary slip.");
  await expect(page.getByText(/documents.?requested|Documents requested/i).first()).toBeVisible({ timeout: 60_000 });

  await openTab(page, "Audit");
  const timeline = page.getByRole("list", { name: "Application audit events" });
  await expect(timeline).toBeVisible({ timeout: 30_000 });
  await expect(timeline.getByText(creds("E2E_SENIOR1").officerId).first()).toBeVisible();
  await expect(timeline.getByText(creds("E2E_SENIOR2").officerId).first()).toBeVisible();
  await assertNoInjectedText(page);
  await logout(page);
});
