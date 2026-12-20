"""Local single-worker development API launcher (`python -m api.dev`)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import sys
from typing import Any, Callable, Sequence

from dotenv import load_dotenv

from api.config import DEFAULT_ENV_PATH, Settings, load_settings, validate_startup_config
from api.errors import scrub_sensitive_text


@dataclass(frozen=True)
class DevLaunchPlan:
    """Validated non-secret startup plan for local single-worker development."""

    settings: Settings
    host: str
    port: int
    workers: int
    database_configured: bool


def prepare_dev_launch(
    *,
    env_path: Path | None = None,
    load_env: bool = True,
    overrides: dict[str, Any] | None = None,
    port: int | None = None,
) -> DevLaunchPlan:
    """Load .env, validate runtime config identically to the app, and prepare safe metadata."""
    resolved_env = DEFAULT_ENV_PATH if env_path is None else env_path
    if load_env and resolved_env.exists():
        load_dotenv(resolved_env, override=False)

    ov = dict(overrides or {})
    if port is not None:
        ov["API_PORT"] = int(port)

    settings = load_settings(env_path=resolved_env, load_env=load_env, overrides=ov)
    validate_startup_config(settings)

    raw_db = ov.get("DATABASE_URL") if "DATABASE_URL" in ov else (os.getenv("DATABASE_URL", "") if load_env else "")
    has_db_url = bool(str(raw_db or "").strip())

    # Guard local dev launcher strictly on loopback single-worker execution.
    return DevLaunchPlan(
        settings=settings,
        host="127.0.0.1",
        port=int(settings.port),
        workers=1,
        database_configured=has_db_url,
    )


def format_dev_startup_summary(plan: DevLaunchPlan) -> list[str]:
    """Return human-readable non-secret configuration lines (never exposing secrets or URLs)."""
    s = plan.settings
    return [
        "LendSense local API dev server configuration:",
        f"  bind               : http://{plan.host}:{plan.port} (workers={plan.workers})",
        f"  database_url       : {'configured' if plan.database_configured else 'not configured'}",
        f"  repository_backend : {s.repository_backend}",
        f"  checkpoint_backend : {s.checkpoint_backend}",
        f"  db_schema          : {s.db_schema}",
        f"  demo_mode          : {s.demo_mode}",
        f"  docs_enabled       : {s.docs_enabled}",
        f"  cors_origins       : {', '.join(s.cors_origins)}",
        "  jwt_secret         : configured (length >= 32)",
    ]


def main(
    argv: Sequence[str] | None = None,
    *,
    runner: Callable[..., Any] | None = None,
) -> int:
    """Validate configuration, print non-secret summary, and launch uvicorn single-worker."""
    parser = argparse.ArgumentParser(description="Start LendSense FastAPI locally (127.0.0.1:8000, 1 worker).")
    parser.add_argument("--port", type=int, default=None, help="Port to bind on 127.0.0.1 (default: 8000).")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate environment configuration and print non-secret summary without launching uvicorn.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        plan = prepare_dev_launch(port=args.port)
    except Exception as exc:
        safe_msg = scrub_sensitive_text(str(exc))
        print(f"Configuration error: {safe_msg}", file=sys.stderr)
        print(
            "Ensure .env sets a strong JWT_SECRET (>= 32 chars) and valid settings before running `python -m api.dev`.",
            file=sys.stderr,
        )
        return 2

    for line in format_dev_startup_summary(plan):
        print(line)

    if args.check:
        return 0

    if runner is None:
        import uvicorn

        uvicorn.run(
            "api.main:app",
            host=plan.host,
            port=plan.port,
            workers=plan.workers,
            log_level=plan.settings.log_level.lower(),
        )
    else:
        runner(
            "api.main:app",
            host=plan.host,
            port=plan.port,
            workers=plan.workers,
            log_level=plan.settings.log_level.lower(),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
