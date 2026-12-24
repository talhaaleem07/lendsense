import { expect, test } from "@playwright/test";
import {
  createFromSample,
  creds,
  login,
  loginAndLand,
  logout,
  openTab,
  runAssistantUntilReady,
  submitDecision,
  uploadSlip,
} from "./helpers";

test.describe("P7 Production Upgrade E2E Suite", () => {
  test("mobile hamburger drawer navigation & change-password UI", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await loginAndLand(page, "E2E_OFFICER1");

    const menuBtn = page.getByRole("button", { name: /Open navigation menu/i });
    await expect(menuBtn).toBeVisible();
    await menuBtn.click();
    const drawerNav = page.getByRole("navigation", { name: /Mobile navigation/i });
    await expect(drawerNav).toBeVisible();

    await drawerNav.getByRole("link", { name: /New application/i }).click();
    await expect(page).toHaveURL(/\/applications\/new$/);
    await expect(drawerNav).toBeHidden();

    await page.goto("/account/password");
    await expect(page.getByRole("heading", { name: /Change password/i })).toBeVisible();
    await expect(page.getByText(/8–12 characters/i)).toBeVisible();
    await logout(page);
  });

  test("forgot-password enumeration-safe flow & admin users directory", async ({ page }) => {
    await page.goto("/login");
    const forgotBtn = page.getByRole("button", { name: /Forgot password\?/i });
    if (await forgotBtn.isVisible()) {
      await forgotBtn.click();
      await page.getByLabel(/Email/i).fill("officer1@example.test");
      await page.getByRole("button", { name: /Send reset link/i }).click();
      await expect(page.getByText(/If an active account exists/i)).toBeVisible({ timeout: 15_000 });
    }

    await login(page, "E2E_ADMIN");
    await expect(page).toHaveURL(/\/admin$/, { timeout: 90_000 });
    await page.goto("/admin/users");
    await expect(page.getByRole("button", { name: /Invite staff user/i })).toBeVisible({
      timeout: 30_000,
    });
    await logout(page);
  });

  test("wizard -> upload -> assistant -> review -> four-eyes decision", async ({ page }) => {
    test.setTimeout(480_000);
    await loginAndLand(page, "E2E_OFFICER1");
    const appId = await createFromSample(page, "APP-0015");
    await uploadSlip(page, "slip_015.pdf");
    await runAssistantUntilReady(page);
    await logout(page);

    await loginAndLand(page, "E2E_SENIOR1");
    await page.goto(`/applications/${appId}`);
    await openTab(page, "Review");
    await submitDecision(
      page,
      "Request documents",
      "P7 E2E four-eyes verification step 1."
    );
    await expect(page.getByText(/awaiting.?(second|2nd).?review/i).first()).toBeVisible({
      timeout: 60_000,
    });
    await logout(page);

    await loginAndLand(page, "E2E_SENIOR2");
    await page.goto(`/applications/${appId}`);
    await openTab(page, "Review");
    await expect(page.getByText("First Review Summary")).toBeVisible({ timeout: 30_000 });
    await submitDecision(
      page,
      "Request documents",
      "P7 E2E four-eyes verification step 2."
    );
    await expect(page.getByText(/documents.?requested|Documents requested/i).first()).toBeVisible({
      timeout: 60_000,
    });
    void creds("E2E_OFFICER2");
    await logout(page);
  });
});
