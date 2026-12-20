import { expect, test } from "@playwright/test";
import { creds, login, loginAndLand, logout, shot } from "./helpers";

test("E4 auth failures, lockout countdown, role guard and admin audit verification", async ({ page }) => {
  // Wrong password -> generic error (uses the throwaway lockout account only).
  const lockUser = creds("E2E_LOCKOUT").username;
  const wrong = `wrong-${Date.now()}-password`;
  await page.goto("/login");
  await page.getByLabel("Username").fill(lockUser);
  await page.locator('input[name="password"]').fill(wrong);
  await page.getByRole("button", { name: /^Sign in$/ }).click();
  await expect(page.getByRole("alert").first()).toBeVisible();
  await expect(page.getByRole("alert").first()).not.toContainText(lockUser);

  // Repeated failures -> lockout with a live countdown and a disabled button.
  for (let i = 0; i < 5; i += 1) {
    await page.locator('input[name="password"]').fill(wrong);
    const submit = page.getByRole("button", { name: /^Sign in$/ });
    if (!(await submit.isEnabled())) break;
    await submit.click();
    await page.waitForTimeout(300);
  }
  await expect(page.getByText(/\d+\s*s(econds)?/).first()).toBeVisible({ timeout: 15_000 });

  // Officer cannot open /admin.
  await loginAndLand(page, "E2E_OFFICER1");
  await page.goto("/admin");
  await expect(page).not.toHaveURL(/\/admin$/);
  await logout(page);

  // Admin lands on /admin and verifies the chain.
  await login(page, "E2E_ADMIN");
  await expect(page).toHaveURL(/\/admin$/, { timeout: 90_000 });
  await expect(page.getByRole("link", { name: /Applications/ })).toHaveCount(0);
  await page.getByRole("button", { name: /^Verify audit chain$/ }).click();
  await expect(page.getByText("Audit chain verified — OK")).toBeVisible({ timeout: 30_000 });
  await shot(page, "12_admin_verify.png");

  // Logout; the old session no longer works.
  await logout(page);
  await page.goto("/admin");
  await expect(page).toHaveURL(/\/login/);
});
