// Day 22b E2E entry point: `npm run e2e`.
// Pre-flight checks that the chosen E2E_BROWSER_CHANNEL ("msedge" default, or "chrome")
// executable exists locally on Windows (no Playwright browser download needed), then
// delegates stack orchestration to scripts/e2e_stack.py using the repo's .venv.
import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const CHANNEL_PATHS = {
  msedge: [
    "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
    "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe",
  ],
  chrome: [
    "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
    "C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe",
  ],
};

const channel = (process.env.E2E_BROWSER_CHANNEL ?? "msedge").trim().toLowerCase();
if (channel !== "msedge" && channel !== "chrome") {
  console.error(`[e2e] STOP: unsupported E2E_BROWSER_CHANNEL="${channel}". Use "msedge" or "chrome".`);
  process.exit(2);
}

const exe = CHANNEL_PATHS[channel].find((p) => existsSync(p));
if (!exe) {
  const alt = channel === "msedge" ? "chrome" : "msedge";
  console.error(
    `[e2e] STOP: browser executable for E2E_BROWSER_CHANNEL="${channel}" was not found. ` +
      `Try setting E2E_BROWSER_CHANNEL=${alt}. No schema was created.`,
  );
  process.exit(2);
}

const webRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const repoRoot = resolve(webRoot, "..");
const venvPython =
  process.platform === "win32"
    ? join(repoRoot, ".venv", "Scripts", "python.exe")
    : join(repoRoot, ".venv", "bin", "python");
const python = existsSync(venvPython) ? venvPython : "python";

const extraArgs = process.argv.slice(2).join(" ").trim();
const env = { ...process.env, E2E_BROWSER_CHANNEL: channel };
if (extraArgs) {
  env.E2E_PLAYWRIGHT_ARGS = extraArgs;
}

const result = spawnSync(python, [join(webRoot, "scripts", "e2e_stack.py")], {
  cwd: repoRoot,
  env,
  stdio: "inherit",
});
process.exit(result.status ?? 1);
