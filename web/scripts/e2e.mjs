// Day 22 E2E entry point: `npm run e2e`.
// Delegates orchestration (temporary schema, temporary officers, API + web startup,
// Playwright run and guaranteed cleanup) to scripts/e2e_stack.py using the repo's .venv.
// Prints only the helper's status lines; credentials never pass through this file.
import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const webRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const repoRoot = resolve(webRoot, "..");
const venvPython =
  process.platform === "win32"
    ? join(repoRoot, ".venv", "Scripts", "python.exe")
    : join(repoRoot, ".venv", "bin", "python");
const python = existsSync(venvPython) ? venvPython : "python";

const result = spawnSync(python, [join(webRoot, "scripts", "e2e_stack.py")], {
  cwd: repoRoot,
  stdio: "inherit",
});
process.exit(result.status ?? 1);
