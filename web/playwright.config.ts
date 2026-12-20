import { defineConfig, devices } from "@playwright/test";

// Run through `npm run e2e` (scripts/e2e.mjs), which starts the real stack on a
// temporary schema and provides E2E_BASE_URL plus per-officer credentials via env.
export default defineConfig({
  testDir: "./e2e",
  fullyParallel: false,
  workers: 1,
  retries: 0,
  timeout: 240_000,
  expect: { timeout: 15_000 },
  reporter: [["list"]],
  outputDir: "test-results",
  use: {
    baseURL: process.env.E2E_BASE_URL ?? "http://127.0.0.1:3000",
    viewport: { width: 1440, height: 900 },
    // Traces are OFF: a trace's action log would contain the text typed into the
    // password field. Videos and screenshots are kept only on failure (git-ignored under
    // test-results/); they show the password input masked (type=password).
    trace: "off",
    video: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"], viewport: { width: 1440, height: 900 } } }],
});
