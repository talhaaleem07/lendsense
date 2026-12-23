"""Day 22 Playwright E2E harness (real stack on a TEMPORARY Postgres schema).

Invoked by ``npm run e2e`` (web/scripts/e2e.mjs). Steps:
  1. Pre-flight: the Playwright Chromium browser must be installed; otherwise stop
     BEFORE touching the database (no schema is created).
  2. Create a temporary schema ``test_<uuid>`` (never ``app``/``public``), run the
     migrations and the PostgresSaver setup, and create temporary officers
     (officer, officer2, senior1, senior2, admin, plus a throwaway lockout account)
     with random passwords generated here. Passwords are NEVER printed or written
     to disk; they reach Playwright only through the child-process environment.
  3. Start the API (single worker, postgres repository + checkpointer,
     DEMO_MODE=true, DOCS_ENABLED=false, temporary JWT secret) and the production
     build of the web app; wait for both to be healthy.
  4. Run ``npx playwright test``.
  5. ALWAYS (try/finally): stop both processes, drop the temporary schema, and
     report that no ``test_%``/``smoke_%`` schema and no child process is left.

Only status lines are printed (no secrets, no tokens, no passwords).
"""

from __future__ import annotations

from collections import deque
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid

WEB_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = WEB_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv  # noqa: E402
import httpx  # noqa: E402
import psycopg  # noqa: E402
from psycopg import sql  # noqa: E402

from api.config import DEFAULT_ENV_PATH  # noqa: E402
from api.db import create_app_pool  # noqa: E402
from api.manage import create_officer_account  # noqa: E402
from api.migrations_runner import run_migrations, validate_schema_name  # noqa: E402
from api.repository import PostgresRepository  # noqa: E402
from src.policy_store import load_database_url  # noqa: E402

# Officer roster: env prefix -> (email, full_name, role, officer id). Passwords generated at runtime.
ROSTER: dict[str, tuple[str, str, str, str]] = {
    "E2E_OFFICER1": ("e2e_officer1@example.test", "E2E Officer 1", "officer", "OFF-E2E1"),
    "E2E_OFFICER2": ("e2e_officer2@example.test", "E2E Officer 2", "officer", "OFF-E2E2"),
    "E2E_SENIOR1": ("e2e_senior1@example.test", "E2E Senior 1", "senior_officer", "SEN-E2E1"),
    "E2E_SENIOR2": ("e2e_senior2@example.test", "E2E Senior 2", "senior_officer", "SEN-E2E2"),
    "E2E_ADMIN": ("e2e_admin@example.test", "E2E Admin", "admin", "ADM-E2E1"),
    "E2E_LOCKOUT": ("e2e_lockout@example.test", "E2E Lockout", "officer", "LCK-E2E1"),
}


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _drain(proc: subprocess.Popen[str], buf: deque[str]) -> None:
    def run() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            buf.append(line.rstrip())

    threading.Thread(target=run, daemon=True).start()


def _kill(proc: subprocess.Popen[str] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    if os.name == "nt":
        # Kill the whole tree (next start spawns child node processes).
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, check=False)
    else:
        proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()


CHANNEL_EXECUTABLES: dict[str, tuple[Path, ...]] = {
    "msedge": (
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ),
    "chrome": (
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    ),
}


def _browser_executable(channel: str) -> Path | None:
    for candidate in CHANNEL_EXECUTABLES.get(channel, ()):
        if candidate.is_file():
            return candidate
    return None


def _wait(url: str, proc: subprocess.Popen[str], logs: deque[str], seconds: float, ok) -> None:
    deadline = time.monotonic() + seconds
    with httpx.Client(timeout=5.0, follow_redirects=False) as client:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError("process exited early: " + " | ".join(list(logs)[-8:]))
            try:
                if ok(client.get(url)):
                    return
            except httpx.RequestError:
                pass
            time.sleep(0.5)
    raise TimeoutError(f"timed out waiting for {url}")


def main() -> int:
    channel = os.environ.get("E2E_BROWSER_CHANNEL", "msedge").strip().lower()
    if channel not in CHANNEL_EXECUTABLES:
        print(f'[e2e] STOP: unsupported E2E_BROWSER_CHANNEL="{channel}". Use "msedge" or "chrome".')
        return 2
    exe = _browser_executable(channel)
    if exe is None:
        other = "chrome" if channel == "msedge" else "msedge"
        print(
            f'[e2e] STOP: browser executable for E2E_BROWSER_CHANNEL="{channel}" was not found. '
            f'Try E2E_BROWSER_CHANNEL={other}. No schema was created.'
        )
        return 2

    load_dotenv(DEFAULT_ENV_PATH, override=False)
    db_url = load_database_url()
    schema = validate_schema_name(f"smoke_{uuid.uuid4().hex[:12]}")
    if schema in ("app", "public"):
        raise SystemExit("refusing to use a real schema")

    passwords = {key: f"{secrets.token_hex(3)}A!9x" for key in ROSTER}
    api_port, web_port = _free_port(), _free_port()
    api_base, web_base = f"http://127.0.0.1:{api_port}", f"http://127.0.0.1:{web_port}"
    api_proc: subprocess.Popen[str] | None = None
    web_proc: subprocess.Popen[str] | None = None
    api_logs: deque[str] = deque(maxlen=60)
    web_logs: deque[str] = deque(maxlen=60)
    exit_code = 1
    started = time.perf_counter()
    print(f"[e2e] temporary schema {schema}")
    try:
        run_migrations(db_url=db_url, schema=schema, setup_checkpointer=True)
        pool = create_app_pool(db_url=db_url, min_size=1, max_size=2)
        pool.open(wait=True, timeout=15.0)
        try:
            repo = PostgresRepository(pool=pool, schema=schema, owns_pool=False)
            for key, (email, full_name, role, officer_id) in ROSTER.items():
                create_officer_account(
                    repo, email=email, full_name=full_name, password=passwords[key], role=role,
                    officer_id=officer_id, actor="day22_playwright_harness",
                )
        finally:
            pool.close()
        print(f"[e2e] migrated and created {len(ROSTER)} temporary officers")

        api_env = os.environ.copy()
        api_env.update({
            "DB_SCHEMA": schema,
            "REPOSITORY_BACKEND": "postgres",
            "CHECKPOINT_BACKEND": "postgres",
            "DEMO_MODE": "true",
            "DOCS_ENABLED": "false",
            "WEB_CONCURRENCY": "1",
            "JWT_SECRET": secrets.token_urlsafe(48),
            "CORS_ORIGINS": web_base,
            "UPLOAD_DIR": str(REPO_ROOT / "api_uploads"),
            # Generous per-IP limits: every browser request arrives from 127.0.0.1 via the BFF.
            "RATE_LIMIT_LOGIN_PER_MIN": "200",
            "RATE_LIMIT_UNAUTH_PER_MIN": "500",
            "RATE_LIMIT_AUTH_PER_MIN": "1000",
            "RATE_LIMIT_SCORE_PER_MIN": "60",
            "RATE_LIMIT_UPLOAD_PER_MIN": "60",
        })
        api_proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1",
             "--port", str(api_port), "--workers", "1"],
            cwd=str(REPO_ROOT), env=api_env, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        _drain(api_proc, api_logs)
        _wait(f"{api_base}/health", api_proc, api_logs, 90.0,
              lambda r: r.status_code == 200 and r.json().get("status") == "ok")
        print("[e2e] API healthy")

        web_env = os.environ.copy()
        web_env.update({"API_BASE_URL": api_base, "NODE_ENV": "production"})
        web_proc = subprocess.Popen(
            ["node", str(WEB_ROOT / "node_modules" / "next" / "dist" / "bin" / "next"),
             "start", "-H", "127.0.0.1", "-p", str(web_port)],
            cwd=str(WEB_ROOT), env=web_env, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        _drain(web_proc, web_logs)
        _wait(f"{web_base}/login", web_proc, web_logs, 60.0, lambda r: r.status_code == 200)
        print("[e2e] web app healthy")

        pw_env = os.environ.copy()
        for secret_name in ("DATABASE_URL", "JWT_SECRET", "GEMINI_API_KEY"):
            pw_env.pop(secret_name, None)
        pw_env["E2E_BASE_URL"] = web_base
        pw_env["E2E_BROWSER_CHANNEL"] = channel
        for key, (email, _full_name, _role, officer_id) in ROSTER.items():
            pw_env[f"{key}_USER"] = email
            pw_env[f"{key}_PASS"] = passwords[key]
            pw_env[f"{key}_ID"] = officer_id
        npx = shutil.which("npx.cmd" if os.name == "nt" else "npx") or "npx"
        extra_args = [a for a in os.environ.get("E2E_PLAYWRIGHT_ARGS", "").split() if a]
        result = subprocess.run([npx, "playwright", "test", *extra_args], cwd=str(WEB_ROOT), env=pw_env, check=False)
        exit_code = result.returncode
        print(f"[e2e] playwright exit code {exit_code}")
        if exit_code != 0:
            print("[e2e] last API log lines:")
            for line in list(api_logs)[-25:]:
                print("   ", line)
    except Exception as exc:  # noqa: BLE001 - report a safe summary, never secrets
        print(f"[e2e] harness error: {type(exc).__name__}")
        print("[e2e] last API log lines:")
        for line in list(api_logs)[-10:]:
            print("   ", line)
        exit_code = 1
    finally:
        _kill(web_proc)
        _kill(api_proc)
        with psycopg.connect(db_url, autocommit=True) as conn:
            conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema)))
            left = conn.execute(
                "SELECT schema_name FROM information_schema.schemata "
                "WHERE schema_name LIKE 'test\\_%' OR schema_name LIKE 'smoke\\_%'"
            ).fetchall()
        alive = [p.pid for p in (api_proc, web_proc) if p is not None and p.poll() is None]
        print(f"[e2e] cleanup: schema dropped; leftover temp schemas={len(left)}; live child processes={len(alive)}")
        print(f"[e2e] total {time.perf_counter() - started:.1f} s")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
