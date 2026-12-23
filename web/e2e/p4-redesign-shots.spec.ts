import { expect, test } from "@playwright/test";
import { mkdirSync } from "node:fs";
import { join, resolve } from "node:path";
import { loginAndLand } from "./helpers";

const OUT_DIR = resolve(__dirname, "..", "..", "reports", "ui_redesign");

test("capture P4 redesign screenshots (login desktop, shell desktop, shell mobile drawer)", async ({
  page,
}) => {
  mkdirSync(OUT_DIR, { recursive: true });

  // 1. Login desktop (1280x800)
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.goto("/login");
  await expect(page.getByRole("heading", { name: /Credit underwriting built for human accountability/i })).toBeVisible();
  await page.screenshot({ path: join(OUT_DIR, "login-desktop.png"), fullPage: false });

  // 2. Shell desktop (1280x800)
  await loginAndLand(page, "E2E_OFFICER1", /\/applications$/);
  await expect(page.getByRole("navigation", { name: /Primary navigation/i })).toBeVisible();
  await page.screenshot({ path: join(OUT_DIR, "shell-desktop.png"), fullPage: false });

  // 3. Shell mobile with drawer open (390x844)
  await page.setViewportSize({ width: 390, height: 844 });
  const menuBtn = page.getByRole("button", { name: /Open navigation menu/i });
  await expect(menuBtn).toBeVisible();
  await menuBtn.click();
  await expect(page.getByRole("navigation", { name: /Mobile navigation/i })).toBeVisible();
  await page.screenshot({ path: join(OUT_DIR, "shell-mobile-drawer.png"), fullPage: false });
});
