import { defineConfig } from "@playwright/test";

// Use the browser already installed on Windows ("msedge" default; "chrome" allowed).
const rawChannel = (process.env.E2E_BROWSER_CHANNEL ?? "msedge").trim().toLowerCase();
if (rawChannel !== "msedge" && rawChannel !== "chrome") {
  throw new Error(`Unsupported E2E_BROWSER_CHANNEL="${rawChannel}"; expected "msedge" or "chrome".`);
}
const browserChannel: "msedge" | "chrome" = rawChannel;

// Run through `npm run e2e` (scripts/e2e.mjs), which starts the real stack on a
// temporary schema and provides E2E_BASE_URL plus per-officer credentials via env.
export default defineConfig({
  testDir: "./e2e",
  fullyParallel: false,
  workers: 1,
  retries: 0,
  timeout: 300_000,
  expect: { timeout: 20_000 },
  reporter: [["list"]],
  outputDir: "test-results",
  use: {
    baseURL: process.env.E2E_BASE_URL ?? "http://127.0.0.1:3000",
    channel: browserChannel,
    headless: true,
    viewport: { width: 1440, height: 900 },
    // Keep trace, video, and automatic screenshots OFF so typed passwords can never
    // be recorded. Screenshots are taken only through explicit masked `shot()` calls.
    trace: "off",
    video: "off",
    screenshot: "off",
  },
  projects: [
    {
      name: `desktop-${browserChannel}`,
      use: {
        channel: browserChannel,
        headless: true,
        viewport: { width: 1440, height: 900 },
      },
    },
  ],
});
