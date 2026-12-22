"""Repository hygiene and dependency-audit check for LendSense CI and local runs.

Checks tracked git files (`git ls-files`) for:
  1. Forbidden paths (`data/`, `models/`, `mlruns/`, `.venv/`, `.env` secrets).
  2. Oversized tracked files (> 5 MB, explicitly allowing `artifacts/xgb_final.json`).
  3. Secret-like patterns (API keys, credentialed Postgres URLs, JWT Bearer tokens,
     private keys), excluding documented placeholder/test-only strings.
  4. UTF-8 BOM on `.gitignore`.
  5. Optional `pip-audit -r requirements-api.txt` (fails only when a known
     vulnerability has a fixed version available).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
MAX_TRACKED_BYTES = 5 * 1024 * 1024
ALLOWED_LARGE_FILES = frozenset({"artifacts/xgb_final.json"})
FORBIDDEN_PREFIXES = ("data/", "models/", "mlruns/", ".venv/")

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("google_api_key", re.compile(r"AIza[0-9A-Za-z_-]{35}")),
    ("postgres_credentials", re.compile(r"postgres(?:ql)?://[^:\s'\"`]+:[^@\s'\"`]+@[^\s'\"`]+")),
    ("bearer_jwt", re.compile(r"Bearer\s+eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+")),
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
)

ALLOWLIST_PATH = REPO_ROOT / "scripts" / "ci_hygiene_allowlist.txt"


def _load_allowlist() -> tuple[str, ...]:
    if not ALLOWLIST_PATH.exists():
        return ()
    return tuple(
        line.strip()
        for line in ALLOWLIST_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    )


def _git_tracked_files() -> list[str]:
    proc = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        check=True,
    )
    raw = proc.stdout.decode("utf-8", errors="replace")
    return [p for p in raw.split("\x00") if p]


def check_hygiene() -> list[str]:
    """Return a list of hygiene violation descriptions (empty when clean)."""
    errors: list[str] = []

    gitignore = REPO_ROOT / ".gitignore"
    if gitignore.exists() and gitignore.read_bytes().startswith(b"\xef\xbb\xbf"):
        errors.append(".gitignore starts with a UTF-8 BOM")

    for rel in _git_tracked_files():
        norm = rel.replace("\\", "/")
        if norm.startswith(FORBIDDEN_PREFIXES):
            errors.append(f"Forbidden tracked path: {norm}")
            continue
        base = Path(norm).name
        if (base == ".env" or base.startswith(".env.")) and base != ".env.example":
            errors.append(f"Forbidden tracked env file: {norm}")
            continue

        full = REPO_ROOT / norm
        if not full.is_file():
            continue

        size = full.stat().st_size
        if size > MAX_TRACKED_BYTES and norm not in ALLOWED_LARGE_FILES:
            errors.append(f"Tracked file exceeds 5 MB ({size} B): {norm}")

        if full.suffix.lower() in (".png", ".pdf", ".joblib", ".pt", ".sqlite", ".parquet", ".ico"):
            continue
        # Skip scanning xgb_final.json (~4.7 MB numeric tree JSON) for regex secrets.
        if norm == "artifacts/xgb_final.json":
            continue

        allowlist = _load_allowlist()
        text = full.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if any(tok in line for tok in allowlist):
                continue
            for label, pattern in SECRET_PATTERNS:
                if pattern.search(line):
                    errors.append(f"Potential {label} match in {norm}:{lineno}")

    return errors


def run_pip_audit(req_file: Path) -> list[str]:
    """Run `pip-audit -r <req_file> -f json` and return errors for fixable CVEs."""
    proc = subprocess.run(
        [sys.executable, "-m", "pip_audit", "-r", str(req_file), "-f", "json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
        print("[hygiene] pip-audit: 0 known vulnerabilities in", req_file.name)
        return []

    try:
        data = json.loads(proc.stdout)
    except Exception:
        return [f"pip-audit exited {proc.returncode}: {proc.stderr.strip()[:300]}"]

    fixable: list[str] = []
    for dep in data.get("dependencies", []):
        for vuln in dep.get("vulns", []):
            fixes = vuln.get("fix_versions") or []
            vid = vuln.get("id", "unknown")
            msg = f"{dep.get('name')}=={dep.get('version')} {vid} (fixes={fixes})"
            if fixes:
                fixable.append(f"Fixable vulnerability: {msg}")
            else:
                print(f"[hygiene] advisory (no fix version yet): {msg}")
    return fixable


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run LendSense CI hygiene checks.")
    parser.add_argument("--with-pip-audit", action="store_true", help="Also run pip-audit on requirements-api.txt.")
    args = parser.parse_args(argv)

    errors = check_hygiene()
    if args.with_pip_audit:
        errors.extend(run_pip_audit(REPO_ROOT / "requirements-api.txt"))

    if errors:
        for err in errors:
            print(f"[hygiene] FAIL: {err}")
        return 1
    print("[hygiene] OK: all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
