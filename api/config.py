"""Environment configuration and startup validation for the LendSense FastAPI service."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}
_VALID_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
_FORBIDDEN_UPLOAD_ROOTS = (
    (PROJECT_ROOT / "data").resolve(),
    (PROJECT_ROOT / "models").resolve(),
)


def _parse_bool(raw: Any, *, name: str, default: bool) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    text = str(raw).strip().lower()
    if not text:
        return default
    if text in _TRUE_VALUES:
        return True
    if text in _FALSE_VALUES:
        return False
    raise ValueError(f"Invalid boolean for {name}: {raw!r}")


def _parse_int(raw: Any, *, name: str, default: int, min_value: int | None = None) -> int:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        val = default
    elif isinstance(raw, bool):
        raise ValueError(f"Invalid integer for {name}: {raw!r}")
    else:
        try:
            val = int(str(raw).strip())
        except ValueError as exc:
            raise ValueError(f"Invalid integer for {name}: {raw!r}") from exc
    if min_value is not None and val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {val}")
    return val


def _parse_float(raw: Any, *, name: str, default: float, min_value: float | None = None) -> float:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        val = default
    elif isinstance(raw, bool):
        raise ValueError(f"Invalid number for {name}: {raw!r}")
    else:
        try:
            val = float(str(raw).strip())
        except ValueError as exc:
            raise ValueError(f"Invalid number for {name}: {raw!r}") from exc
    if min_value is not None and val <= min_value:
        raise ValueError(f"{name} must be > {min_value}, got {val}")
    return val


def _parse_cors_origins(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ("http://localhost:3000",)
    if isinstance(raw, (list, tuple)):
        origins = tuple(str(item).strip().rstrip("/") for item in raw if str(item).strip())
    else:
        text = str(raw).strip()
        if not text:
            return ("http://localhost:3000",)
        origins = tuple(part.strip().rstrip("/") for part in text.split(",") if part.strip())
    for origin in origins:
        if origin == "*":
            raise ValueError("CORS_ORIGINS cannot contain wildcard '*'.")
    return origins


def _resolve_path(raw: Any, default: Path) -> Path:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return default.resolve()
    p = Path(str(raw).strip())
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return p.resolve()


@dataclass(frozen=True)
class Settings:
    """Validated runtime settings for the Day 19 FastAPI service."""

    demo_mode: bool = True
    upload_dir: Path = (PROJECT_ROOT / "api_uploads").resolve()
    checkpoint_backend: Literal["sqlite", "postgres"] = "sqlite"
    checkpoint_db_path: Path = (PROJECT_ROOT / "models" / "agent_checkpoints.sqlite").resolve()
    api_db_path: Path = (PROJECT_ROOT / "models" / "api.sqlite").resolve()
    audit_dir: Path = (PROJECT_ROOT / "models" / "agent_runs").resolve()
    frozen_hashes_path: Path = (PROJECT_ROOT / "models" / "frozen_hashes.json").resolve()
    xgb_model_path: Path = (PROJECT_ROOT / "models" / "xgb_final.json").resolve()
    calibrator_path: Path = (PROJECT_ROOT / "models" / "calibrator_isotonic.joblib").resolve()
    thresholds_path: Path = (PROJECT_ROOT / "models" / "policy_thresholds.json").resolve()
    meta_path: Path = (PROJECT_ROOT / "models" / "final_model_meta.json").resolve()
    categories_path: Path = (PROJECT_ROOT / "models" / "categories.json").resolve()
    policy_md_path: Path = (PROJECT_ROOT / "policy" / "lending_policy.md").resolve()
    cors_origins: tuple[str, ...] = ("http://localhost:3000",)
    docs_enabled: bool = True
    max_upload_bytes: int = 2 * 1024 * 1024
    max_concurrent_scoring: int = 2
    score_timeout_seconds: float = 120.0
    log_level: str = "INFO"
    allow_degraded: bool = False
    host: str = "127.0.0.1"
    port: int = 8000
    web_concurrency: int = 1

    def __repr__(self) -> str:
        return (
            f"Settings(demo_mode={self.demo_mode}, checkpoint_backend={self.checkpoint_backend!r}, "
            f"docs_enabled={self.docs_enabled}, max_concurrent_scoring={self.max_concurrent_scoring}, "
            f"allow_degraded={self.allow_degraded})"
        )

    __str__ = __repr__


def validate_startup_config(settings: Settings) -> Settings:
    """Validate configuration invariants and fail fast on unsafe or unsupported settings."""
    backend = str(settings.checkpoint_backend).strip().lower()
    if backend == "postgres":
        raise NotImplementedError(
            "CHECKPOINT_BACKEND='postgres' is reserved for Day 20 and is not implemented yet. "
            "Use CHECKPOINT_BACKEND=sqlite and run with --workers 1."
        )
    if backend != "sqlite":
        raise ValueError(f"Unsupported CHECKPOINT_BACKEND: {settings.checkpoint_backend!r}")

    if settings.web_concurrency > 1:
        raise RuntimeError(
            f"CHECKPOINT_BACKEND='sqlite' is only safe in a single worker process "
            f"(detected workers={settings.web_concurrency}). Run with --workers 1 and keep "
            f"WEB_CONCURRENCY / UVICORN_WORKERS <= 1."
        )

    upload_resolved = Path(settings.upload_dir).resolve()
    project_resolved = PROJECT_ROOT.resolve()
    if upload_resolved == project_resolved or project_resolved.is_relative_to(upload_resolved):
        raise ValueError("UPLOAD_DIR cannot be the repository root or an ancestor directory.")
    for forbidden in _FORBIDDEN_UPLOAD_ROOTS:
        if (
            upload_resolved == forbidden
            or upload_resolved.is_relative_to(forbidden)
            or forbidden.is_relative_to(upload_resolved)
        ):
            raise ValueError(f"UPLOAD_DIR cannot reside under or enclose forbidden path: {forbidden.name}/")

    data_root = (PROJECT_ROOT / "data").resolve()
    for p_name, p_val in (
        ("api_db_path", settings.api_db_path),
        ("checkpoint_db_path", settings.checkpoint_db_path),
        ("audit_dir", settings.audit_dir),
    ):
        resolved = Path(p_val).resolve()
        if resolved == data_root or resolved.is_relative_to(data_root):
            raise ValueError(f"{p_name} must never reside under data/.")

    if any(origin == "*" for origin in settings.cors_origins):
        raise ValueError("CORS_ORIGINS cannot include wildcard '*'.")
    if settings.max_upload_bytes <= 0:
        raise ValueError("MAX_UPLOAD_BYTES must be positive.")
    if settings.max_concurrent_scoring < 1:
        raise ValueError("MAX_CONCURRENT_SCORING must be >= 1.")
    if settings.score_timeout_seconds <= 0:
        raise ValueError("SCORE_TIMEOUT_SECONDS must be > 0.")
    if settings.log_level.upper() not in _VALID_LOG_LEVELS:
        raise ValueError(f"Invalid LOG_LEVEL: {settings.log_level!r}")
    return settings


def load_settings(
    env_path: Path | None = DEFAULT_ENV_PATH,
    *,
    load_env: bool = True,
    overrides: dict[str, Any] | None = None,
) -> Settings:
    """Load, validate, and return Settings from environment variables and optional overrides."""
    if load_env and env_path is not None and env_path.exists():
        load_dotenv(env_path, override=False)

    ov = dict(overrides or {})

    def _get(key: str, default: Any = None) -> Any:
        if key in ov:
            return ov[key]
        return os.getenv(key, default)

    web_workers = _parse_int(_get("WEB_CONCURRENCY"), name="WEB_CONCURRENCY", default=1, min_value=1)
    uvicorn_workers = _parse_int(_get("UVICORN_WORKERS"), name="UVICORN_WORKERS", default=1, min_value=1)
    effective_workers = max(web_workers, uvicorn_workers)
    if "web_concurrency" in ov:
        effective_workers = _parse_int(ov["web_concurrency"], name="web_concurrency", default=1, min_value=1)

    backend_raw = str(_get("CHECKPOINT_BACKEND", "sqlite")).strip().lower() or "sqlite"

    settings = Settings(
        demo_mode=_parse_bool(_get("DEMO_MODE"), name="DEMO_MODE", default=True),
        upload_dir=_resolve_path(_get("UPLOAD_DIR"), PROJECT_ROOT / "api_uploads"),
        checkpoint_backend=backend_raw,  # type: ignore[arg-type]
        checkpoint_db_path=_resolve_path(
            _get("CHECKPOINT_DB_PATH"), PROJECT_ROOT / "models" / "agent_checkpoints.sqlite"
        ),
        api_db_path=_resolve_path(_get("API_DB_PATH"), PROJECT_ROOT / "models" / "api.sqlite"),
        audit_dir=_resolve_path(_get("AUDIT_DIR"), PROJECT_ROOT / "models" / "agent_runs"),
        frozen_hashes_path=_resolve_path(
            _get("FROZEN_HASHES_PATH"), PROJECT_ROOT / "models" / "frozen_hashes.json"
        ),
        xgb_model_path=_resolve_path(_get("XGB_MODEL_PATH"), PROJECT_ROOT / "models" / "xgb_final.json"),
        calibrator_path=_resolve_path(
            _get("CALIBRATOR_PATH"), PROJECT_ROOT / "models" / "calibrator_isotonic.joblib"
        ),
        thresholds_path=_resolve_path(
            _get("POLICY_THRESHOLDS_PATH"), PROJECT_ROOT / "models" / "policy_thresholds.json"
        ),
        meta_path=_resolve_path(_get("FINAL_META_PATH"), PROJECT_ROOT / "models" / "final_model_meta.json"),
        categories_path=_resolve_path(_get("CATEGORIES_PATH"), PROJECT_ROOT / "models" / "categories.json"),
        policy_md_path=_resolve_path(_get("POLICY_MD_PATH"), PROJECT_ROOT / "policy" / "lending_policy.md"),
        cors_origins=_parse_cors_origins(_get("CORS_ORIGINS")),
        docs_enabled=_parse_bool(_get("DOCS_ENABLED"), name="DOCS_ENABLED", default=True),
        max_upload_bytes=_parse_int(
            _get("MAX_UPLOAD_BYTES"), name="MAX_UPLOAD_BYTES", default=2 * 1024 * 1024, min_value=1
        ),
        max_concurrent_scoring=_parse_int(
            _get("MAX_CONCURRENT_SCORING"), name="MAX_CONCURRENT_SCORING", default=2, min_value=1
        ),
        score_timeout_seconds=_parse_float(
            _get("SCORE_TIMEOUT_SECONDS"), name="SCORE_TIMEOUT_SECONDS", default=120.0, min_value=0.0
        ),
        log_level=str(_get("LOG_LEVEL", "INFO")).strip().upper() or "INFO",
        allow_degraded=_parse_bool(_get("ALLOW_DEGRADED"), name="ALLOW_DEGRADED", default=False),
        host=str(_get("API_HOST", "127.0.0.1")).strip() or "127.0.0.1",
        port=_parse_int(_get("API_PORT"), name="API_PORT", default=8000, min_value=1),
        web_concurrency=effective_workers,
    )
    return validate_startup_config(settings)
