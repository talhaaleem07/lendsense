"""Environment configuration and startup validation for the LendSense FastAPI service."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv

from api.crypto import parse_encryption_keyring
from api.migrations_runner import validate_schema_name

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}
_VALID_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
_FORBIDDEN_UPLOAD_ROOTS = (
    (PROJECT_ROOT / "data").resolve(),
    (PROJECT_ROOT / "models").resolve(),
    (PROJECT_ROOT / "mlruns").resolve(),
)
PRODUCTION_ACK_LLM_DATA_VALUE = "I_CONFIRM_PAID_NO_TRAINING_LLM"
PRODUCTION_ACK_PII_VALUE = "I_CONFIRM_PII_CONTROLS"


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
    """Validated runtime settings for the Day 20 FastAPI service."""

    deployment_mode: Literal["demo", "production"] = "demo"
    demo_mode: bool = True
    samples_enabled: bool = True
    demo_login_hint: bool = False
    production_ack_llm_data: str = ""
    production_ack_pii: str = ""
    upload_dir: Path = (PROJECT_ROOT / "api_uploads").resolve()
    db_schema: str = "app"
    repository_backend: Literal["postgres", "sqlite", "memory"] = "sqlite"
    checkpoint_backend: Literal["postgres", "sqlite", "memory"] = "sqlite"
    checkpoint_db_path: Path = (PROJECT_ROOT / "models" / "agent_checkpoints.sqlite").resolve()
    api_db_path: Path = (PROJECT_ROOT / "models" / "api.sqlite").resolve()
    audit_dir: Path = (PROJECT_ROOT / "models" / "agent_runs").resolve()
    model_dir: Path | None = None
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
    max_pdf_pages: int = 3
    min_pdf_text_chars: int = 30
    max_documents_per_app: int = 20
    max_app_storage_bytes: int = 50 * 1024 * 1024
    antivirus_command: str = ""
    max_concurrent_scoring: int = 2
    score_timeout_seconds: float = 120.0
    score_stale_minutes: float = 10.0
    log_level: str = "INFO"
    allow_degraded: bool = False
    host: str = "127.0.0.1"
    port: int = 8000
    web_concurrency: int = 1
    jwt_secret: str = ""
    jwt_ttl_minutes: int = 30
    trust_proxy: bool = False
    rate_limit_login_per_min: int = 5
    rate_limit_unauth_per_min: int = 30
    rate_limit_auth_per_min: int = 120
    rate_limit_score_per_min: int = 6
    rate_limit_upload_per_min: int = 10
    account_lockout_max_failures: int = 5
    account_lockout_minutes: int = 15
    artifacts_source: str = ""
    artifacts_github_repo: str = ""
    artifacts_release_tag: str = "v1"
    artifacts_github_token: str = ""
    artifacts_dir: Path = Path("/tmp/artifacts")
    artifacts_max_bytes: int = 50 * 1024 * 1024
    require_gateway_key: bool = False
    api_gateway_key: str = ""
    daily_score_limit: int = 100
    drift_min_samples: int = 30
    password_min_length: int = 8
    password_max_length: int = 12
    password_require_uppercase: bool = True
    password_require_special: bool = True
    password_denylist_enabled: bool = True
    audit_pii_key: str = ""
    document_encryption_key: str = ""
    document_encryption_key_id: str = "k1"
    document_encryption_keyring: str = ""
    document_retention_days: int = 0
    visibility_scope: Literal["all", "own_and_assigned"] = "all"
    min_input_coverage: float = 0.0
    redact_pii_before_llm: bool = True
    email_sender: Literal["console", "smtp"] = "console"
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_username: str = ""
    smtp_password: str = ""
    smtp_from: str = "no-reply@lendsense.example.test"
    web_base_url: str = "http://localhost:3000"
    invite_ttl_hours: int = 72
    reset_ttl_minutes: int = 60
    rate_limit_forgot_password_per_min: int = 5

    def __repr__(self) -> str:
        return (
            f"Settings(deployment_mode={self.deployment_mode!r}, demo_mode={self.demo_mode}, "
            f"db_schema={self.db_schema!r}, "
            f"repository_backend={self.repository_backend!r}, "
            f"checkpoint_backend={self.checkpoint_backend!r}, "
            f"docs_enabled={self.docs_enabled}, allow_degraded={self.allow_degraded})"
        )

    __str__ = __repr__


def validate_startup_config(settings: Settings) -> Settings:
    """Validate configuration invariants and fail fast on missing secrets or unsafe settings."""
    validate_schema_name(settings.db_schema)

    if len(settings.jwt_secret.strip()) < 32:
        raise ValueError(
            "JWT_SECRET must be set and at least 32 characters long before starting the API."
        )
    if settings.jwt_ttl_minutes < 1:
        raise ValueError("JWT_TTL_MINUTES must be >= 1.")

    if settings.require_gateway_key and len(settings.api_gateway_key.strip()) < 32:
        raise ValueError(
            "API_GATEWAY_KEY must be set and at least 32 characters long when REQUIRE_GATEWAY_KEY=true."
        )
    art_src = str(settings.artifacts_source).strip().lower()
    if art_src not in ("", "github_release"):
        raise ValueError(f"Unsupported ARTIFACTS_SOURCE: {settings.artifacts_source!r}")
    if settings.email_sender not in ("console", "smtp"):
        raise ValueError(f"Unsupported EMAIL_SENDER: {settings.email_sender!r}. Must be 'console' or 'smtp'.")
    if settings.email_sender == "smtp":
        if not settings.smtp_host.strip():
            raise ValueError("SMTP_HOST must be set when EMAIL_SENDER=smtp.")
        if not settings.smtp_from.strip():
            raise ValueError("SMTP_FROM must be set when EMAIL_SENDER=smtp.")
    if not (settings.web_base_url.startswith("http://") or settings.web_base_url.startswith("https://")):
        raise ValueError("WEB_BASE_URL must start with http:// or https://.")
    if settings.invite_ttl_hours < 1 or settings.reset_ttl_minutes < 1:
        raise ValueError("INVITE_TTL_HOURS and RESET_TTL_MINUTES must be >= 1.")
    if settings.artifacts_max_bytes < 1:
        raise ValueError("ARTIFACTS_MAX_BYTES must be >= 1.")
    if settings.daily_score_limit < 0:
        raise ValueError("DAILY_SCORE_LIMIT must be >= 0.")
    if settings.drift_min_samples < 1:
        raise ValueError("DRIFT_MIN_SAMPLES must be >= 1.")
    if settings.password_min_length < 1:
        raise ValueError("PASSWORD_MIN_LENGTH must be >= 1.")
    if settings.password_max_length < settings.password_min_length:
        raise ValueError("PASSWORD_MAX_LENGTH must be >= PASSWORD_MIN_LENGTH.")
    if settings.password_max_length > 128:
        raise ValueError("PASSWORD_MAX_LENGTH must be <= 128.")

    repo_backend = str(settings.repository_backend).strip().lower()
    if repo_backend not in ("postgres", "sqlite", "memory"):
        raise ValueError(f"Unsupported REPOSITORY_BACKEND: {settings.repository_backend!r}")

    cp_backend = str(settings.checkpoint_backend).strip().lower()
    if cp_backend not in ("postgres", "sqlite", "memory"):
        raise ValueError(f"Unsupported CHECKPOINT_BACKEND: {settings.checkpoint_backend!r}")

    if cp_backend == "sqlite" and settings.web_concurrency > 1:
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

    if settings.deployment_mode not in ("demo", "production"):
        raise ValueError(f"Unsupported DEPLOYMENT_MODE: {settings.deployment_mode!r}")
    if settings.demo_mode != (settings.deployment_mode == "demo"):
        raise ValueError("demo_mode must match deployment_mode == 'demo'.")
    if settings.deployment_mode == "production":
        if settings.production_ack_llm_data != PRODUCTION_ACK_LLM_DATA_VALUE:
            raise ValueError(
                "Refusing production startup: PRODUCTION_ACK_LLM_DATA must equal "
                f"{PRODUCTION_ACK_LLM_DATA_VALUE!r}."
            )
        if settings.production_ack_pii != PRODUCTION_ACK_PII_VALUE:
            raise ValueError(
                "Refusing production startup: PRODUCTION_ACK_PII must equal "
                f"{PRODUCTION_ACK_PII_VALUE!r}."
            )
        if settings.demo_login_hint:
            raise ValueError("Refusing production startup: DEMO_LOGIN_HINT must be false in production.")
        if settings.samples_enabled:
            raise ValueError("Refusing production startup: SAMPLES_ENABLED must be false in production.")
        if not settings.document_encryption_key.strip():
            raise ValueError("Refusing production startup: DOCUMENT_ENCRYPTION_KEY is required in production.")

    if settings.document_encryption_key.strip() or settings.document_encryption_keyring.strip():
        parse_encryption_keyring(
            primary_key_b64=settings.document_encryption_key,
            primary_key_id=settings.document_encryption_key_id,
            retired_keyring_raw=settings.document_encryption_keyring,
        )
    if settings.document_retention_days < 0:
        raise ValueError("DOCUMENT_RETENTION_DAYS must be >= 0.")
    if settings.visibility_scope not in ("all", "own_and_assigned"):
        raise ValueError(f"Unsupported VISIBILITY_SCOPE: {settings.visibility_scope!r}")
    if not (0.0 <= settings.min_input_coverage <= 1.0):
        raise ValueError("MIN_INPUT_COVERAGE must be between 0.0 and 1.0.")

    if any(origin == "*" for origin in settings.cors_origins):
        raise ValueError("CORS_ORIGINS cannot include wildcard '*'.")
    if settings.max_upload_bytes <= 0:
        raise ValueError("MAX_UPLOAD_BYTES must be positive.")
    if settings.max_pdf_pages < 1:
        raise ValueError("MAX_PDF_PAGES must be >= 1.")
    if settings.min_pdf_text_chars < 1:
        raise ValueError("MIN_PDF_TEXT_CHARS must be >= 1.")
    if settings.max_documents_per_app < 1:
        raise ValueError("MAX_DOCUMENTS_PER_APP must be >= 1.")
    if settings.max_app_storage_bytes < settings.max_upload_bytes:
        raise ValueError("MAX_APP_STORAGE_BYTES must be >= MAX_UPLOAD_BYTES.")
    if settings.max_concurrent_scoring < 1:
        raise ValueError("MAX_CONCURRENT_SCORING must be >= 1.")
    if settings.score_timeout_seconds <= 0:
        raise ValueError("SCORE_TIMEOUT_SECONDS must be > 0.")
    if settings.score_stale_minutes <= 0:
        raise ValueError("SCORE_STALE_MINUTES must be > 0.")
    if settings.log_level.upper() not in _VALID_LOG_LEVELS:
        raise ValueError(f"Invalid LOG_LEVEL: {settings.log_level!r}")
    for rl_name, rl_val in (
        ("RATE_LIMIT_LOGIN_PER_MIN", settings.rate_limit_login_per_min),
        ("RATE_LIMIT_UNAUTH_PER_MIN", settings.rate_limit_unauth_per_min),
        ("RATE_LIMIT_AUTH_PER_MIN", settings.rate_limit_auth_per_min),
        ("RATE_LIMIT_SCORE_PER_MIN", settings.rate_limit_score_per_min),
        ("RATE_LIMIT_UPLOAD_PER_MIN", settings.rate_limit_upload_per_min),
    ):
        if rl_val < 1:
            raise ValueError(f"{rl_name} must be >= 1.")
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
        if not load_env:
            return default
        return os.getenv(key, default)

    web_workers = _parse_int(_get("WEB_CONCURRENCY"), name="WEB_CONCURRENCY", default=1, min_value=1)
    uvicorn_workers = _parse_int(_get("UVICORN_WORKERS"), name="UVICORN_WORKERS", default=1, min_value=1)
    effective_workers = max(web_workers, uvicorn_workers)
    if "web_concurrency" in ov:
        effective_workers = _parse_int(ov["web_concurrency"], name="web_concurrency", default=1, min_value=1)

    has_db_url = bool(os.getenv("DATABASE_URL", "").strip()) if load_env else False
    default_backend = "postgres" if has_db_url else "sqlite"

    raw_artifacts_source = str(_get("ARTIFACTS_SOURCE") or "").strip().lower()
    raw_artifacts_dir = str(_get("ARTIFACTS_DIR") or "").strip()
    resolved_artifacts_dir = (
        _resolve_path(raw_artifacts_dir, Path("/tmp/artifacts"))
        if raw_artifacts_dir
        else Path("/tmp/artifacts")
    )

    raw_model_dir = str(_get("MODEL_DIR") or "").strip()
    if raw_model_dir:
        resolved_model_dir: Path | None = _resolve_path(raw_model_dir, PROJECT_ROOT / "models")
    elif raw_artifacts_source == "github_release":
        resolved_model_dir = resolved_artifacts_dir
    else:
        resolved_model_dir = None

    artifact_base = resolved_model_dir if resolved_model_dir is not None else (PROJECT_ROOT / "models")
    if raw_artifacts_source == "github_release":
        # Manifest of record is ALWAYS the committed artifacts/manifest.json shipped in the image.
        default_hashes_path = (PROJECT_ROOT / "artifacts" / "manifest.json").resolve()
    elif resolved_model_dir is not None:
        default_hashes_path = (resolved_model_dir / "manifest.json").resolve()
    else:
        default_hashes_path = (PROJECT_ROOT / "models" / "frozen_hashes.json").resolve()

    repo_backend_raw = str(_get("REPOSITORY_BACKEND") or default_backend).strip().lower()
    cp_backend_raw = str(_get("CHECKPOINT_BACKEND") or default_backend).strip().lower()
    db_schema_raw = str(_get("DB_SCHEMA") or "app").strip()
    jwt_secret_raw = str(_get("JWT_SECRET") or "")

    raw_dep_mode = str(_get("DEPLOYMENT_MODE") or "").strip().lower()
    raw_demo_mode = _get("DEMO_MODE")
    has_demo_mode = raw_demo_mode is not None and str(raw_demo_mode).strip() != ""
    if raw_dep_mode:
        if raw_dep_mode not in ("demo", "production"):
            raise ValueError(f"Invalid DEPLOYMENT_MODE: {raw_dep_mode!r}; expected 'demo' or 'production'.")
        deployment_mode: Literal["demo", "production"] = raw_dep_mode  # type: ignore[assignment]
        if has_demo_mode:
            alias_demo = _parse_bool(raw_demo_mode, name="DEMO_MODE", default=True)
            if alias_demo != (deployment_mode == "demo"):
                raise ValueError("DEPLOYMENT_MODE and DEMO_MODE conflict; set DEPLOYMENT_MODE only.")
    elif has_demo_mode:
        alias_demo = _parse_bool(raw_demo_mode, name="DEMO_MODE", default=True)
        deployment_mode = "demo" if alias_demo else "production"
    else:
        deployment_mode = "demo"

    is_demo = deployment_mode == "demo"
    default_max_upload_bytes = 2 * 1024 * 1024 if is_demo else 5 * 1024 * 1024
    default_max_pdf_pages = 3 if is_demo else 10

    settings = Settings(
        deployment_mode=deployment_mode,
        demo_mode=is_demo,
        samples_enabled=_parse_bool(_get("SAMPLES_ENABLED"), name="SAMPLES_ENABLED", default=is_demo),
        demo_login_hint=_parse_bool(_get("DEMO_LOGIN_HINT"), name="DEMO_LOGIN_HINT", default=False),
        production_ack_llm_data=str(_get("PRODUCTION_ACK_LLM_DATA") or "").strip(),
        production_ack_pii=str(_get("PRODUCTION_ACK_PII") or "").strip(),
        upload_dir=_resolve_path(_get("UPLOAD_DIR"), PROJECT_ROOT / "api_uploads"),
        db_schema=db_schema_raw,
        repository_backend=repo_backend_raw,  # type: ignore[arg-type]
        checkpoint_backend=cp_backend_raw,  # type: ignore[arg-type]
        checkpoint_db_path=_resolve_path(
            _get("CHECKPOINT_DB_PATH"), PROJECT_ROOT / "models" / "agent_checkpoints.sqlite"
        ),
        api_db_path=_resolve_path(_get("API_DB_PATH"), PROJECT_ROOT / "models" / "api.sqlite"),
        audit_dir=_resolve_path(_get("AUDIT_DIR"), PROJECT_ROOT / "models" / "agent_runs"),
        model_dir=resolved_model_dir,
        frozen_hashes_path=_resolve_path(
            _get("FROZEN_HASHES_PATH"), default_hashes_path
        ),
        xgb_model_path=_resolve_path(_get("XGB_MODEL_PATH"), artifact_base / "xgb_final.json"),
        calibrator_path=_resolve_path(
            _get("CALIBRATOR_PATH"), artifact_base / "calibrator_isotonic.joblib"
        ),
        thresholds_path=_resolve_path(
            _get("POLICY_THRESHOLDS_PATH"), artifact_base / "policy_thresholds.json"
        ),
        meta_path=_resolve_path(_get("FINAL_META_PATH"), artifact_base / "final_model_meta.json"),
        categories_path=_resolve_path(_get("CATEGORIES_PATH"), artifact_base / "categories.json"),
        policy_md_path=_resolve_path(_get("POLICY_MD_PATH"), PROJECT_ROOT / "policy" / "lending_policy.md"),
        cors_origins=_parse_cors_origins(_get("CORS_ORIGINS")),
        docs_enabled=_parse_bool(_get("DOCS_ENABLED"), name="DOCS_ENABLED", default=True),
        max_upload_bytes=_parse_int(
            _get("MAX_UPLOAD_BYTES"), name="MAX_UPLOAD_BYTES", default=default_max_upload_bytes, min_value=1
        ),
        max_pdf_pages=_parse_int(
            _get("MAX_PDF_PAGES"), name="MAX_PDF_PAGES", default=default_max_pdf_pages, min_value=1
        ),
        min_pdf_text_chars=_parse_int(
            _get("MIN_PDF_TEXT_CHARS"), name="MIN_PDF_TEXT_CHARS", default=30, min_value=1
        ),
        max_documents_per_app=_parse_int(
            _get("MAX_DOCUMENTS_PER_APP"), name="MAX_DOCUMENTS_PER_APP", default=20, min_value=1
        ),
        max_app_storage_bytes=_parse_int(
            _get("MAX_APP_STORAGE_BYTES"),
            name="MAX_APP_STORAGE_BYTES",
            default=50 * 1024 * 1024,
            min_value=1,
        ),
        antivirus_command=str(_get("ANTIVIRUS_COMMAND") or "").strip(),
        max_concurrent_scoring=_parse_int(
            _get("MAX_CONCURRENT_SCORING"), name="MAX_CONCURRENT_SCORING", default=2, min_value=1
        ),
        score_timeout_seconds=_parse_float(
            _get("SCORE_TIMEOUT_SECONDS"), name="SCORE_TIMEOUT_SECONDS", default=120.0, min_value=0.0
        ),
        score_stale_minutes=_parse_float(
            _get("SCORE_STALE_MINUTES"), name="SCORE_STALE_MINUTES", default=10.0, min_value=0.0
        ),
        log_level=str(_get("LOG_LEVEL") or "INFO").strip().upper() or "INFO",
        allow_degraded=_parse_bool(_get("ALLOW_DEGRADED"), name="ALLOW_DEGRADED", default=False),
        host=str(_get("API_HOST") or "127.0.0.1").strip() or "127.0.0.1",
        port=_parse_int(_get("API_PORT"), name="API_PORT", default=8000, min_value=1),
        web_concurrency=effective_workers,
        jwt_secret=jwt_secret_raw,
        jwt_ttl_minutes=_parse_int(
            _get("JWT_TTL_MINUTES"), name="JWT_TTL_MINUTES", default=30, min_value=1
        ),
        trust_proxy=_parse_bool(_get("TRUST_PROXY"), name="TRUST_PROXY", default=False),
        rate_limit_login_per_min=_parse_int(
            _get("RATE_LIMIT_LOGIN_PER_MIN"), name="RATE_LIMIT_LOGIN_PER_MIN", default=5, min_value=1
        ),
        rate_limit_unauth_per_min=_parse_int(
            _get("RATE_LIMIT_UNAUTH_PER_MIN"), name="RATE_LIMIT_UNAUTH_PER_MIN", default=30, min_value=1
        ),
        rate_limit_auth_per_min=_parse_int(
            _get("RATE_LIMIT_AUTH_PER_MIN"), name="RATE_LIMIT_AUTH_PER_MIN", default=120, min_value=1
        ),
        rate_limit_score_per_min=_parse_int(
            _get("RATE_LIMIT_SCORE_PER_MIN"), name="RATE_LIMIT_SCORE_PER_MIN", default=6, min_value=1
        ),
        rate_limit_upload_per_min=_parse_int(
            _get("RATE_LIMIT_UPLOAD_PER_MIN"), name="RATE_LIMIT_UPLOAD_PER_MIN", default=10, min_value=1
        ),
        artifacts_source=raw_artifacts_source,
        artifacts_github_repo=str(_get("ARTIFACTS_GITHUB_REPO") or "").strip(),
        artifacts_release_tag=str(_get("ARTIFACTS_RELEASE_TAG") or "v1").strip() or "v1",
        artifacts_github_token=str(_get("ARTIFACTS_GITHUB_TOKEN") or ""),
        artifacts_dir=resolved_artifacts_dir,
        artifacts_max_bytes=_parse_int(
            _get("ARTIFACTS_MAX_BYTES"),
            name="ARTIFACTS_MAX_BYTES",
            default=50 * 1024 * 1024,
            min_value=1,
        ),
        require_gateway_key=_parse_bool(
            _get("REQUIRE_GATEWAY_KEY"), name="REQUIRE_GATEWAY_KEY", default=False
        ),
        api_gateway_key=str(_get("API_GATEWAY_KEY") or ""),
        daily_score_limit=_parse_int(
            _get("DAILY_SCORE_LIMIT"), name="DAILY_SCORE_LIMIT", default=100, min_value=0
        ),
        drift_min_samples=_parse_int(
            _get("DRIFT_MIN_SAMPLES"), name="DRIFT_MIN_SAMPLES", default=30, min_value=1
        ),
        password_min_length=_parse_int(
            _get("PASSWORD_MIN_LENGTH"), name="PASSWORD_MIN_LENGTH", default=8, min_value=1
        ),
        password_max_length=_parse_int(
            _get("PASSWORD_MAX_LENGTH"), name="PASSWORD_MAX_LENGTH", default=12, min_value=1
        ),
        password_require_uppercase=_parse_bool(
            _get("PASSWORD_REQUIRE_UPPERCASE"), name="PASSWORD_REQUIRE_UPPERCASE", default=True
        ),
        password_require_special=_parse_bool(
            _get("PASSWORD_REQUIRE_SPECIAL"), name="PASSWORD_REQUIRE_SPECIAL", default=True
        ),
        password_denylist_enabled=_parse_bool(
            _get("PASSWORD_DENYLIST_ENABLED"), name="PASSWORD_DENYLIST_ENABLED", default=True
        ),
        audit_pii_key=str(_get("AUDIT_PII_KEY") or ""),
        document_encryption_key=str(_get("DOCUMENT_ENCRYPTION_KEY") or ""),
        document_encryption_key_id=str(_get("DOCUMENT_ENCRYPTION_KEY_ID") or "k1").strip() or "k1",
        document_encryption_keyring=str(_get("DOCUMENT_ENCRYPTION_KEYRING") or ""),
        document_retention_days=_parse_int(
            _get("DOCUMENT_RETENTION_DAYS"),
            name="DOCUMENT_RETENTION_DAYS",
            default=0 if is_demo else 90,
            min_value=0,
        ),
        visibility_scope=str(
            _get("VISIBILITY_SCOPE") or ("all" if is_demo else "own_and_assigned")
        ).strip().lower(),  # type: ignore[arg-type]
        min_input_coverage=float(
            str(_get("MIN_INPUT_COVERAGE") if _get("MIN_INPUT_COVERAGE") not in (None, "") else (0.0 if is_demo else 0.5)).strip()
        ),
        redact_pii_before_llm=_parse_bool(
            _get("REDACT_PII_BEFORE_LLM"), name="REDACT_PII_BEFORE_LLM", default=True
        ),
        email_sender=str(_get("EMAIL_SENDER") or "console").strip().lower(),  # type: ignore[arg-type]
        smtp_host=str(_get("SMTP_HOST") or "").strip(),
        smtp_port=_parse_int(_get("SMTP_PORT"), name="SMTP_PORT", default=587, min_value=1),
        smtp_username=str(_get("SMTP_USERNAME") or "").strip(),
        smtp_password=str(_get("SMTP_PASSWORD") or ""),
        smtp_from=str(_get("SMTP_FROM") or "no-reply@lendsense.example.test").strip(),
        web_base_url=str(_get("WEB_BASE_URL") or "http://localhost:3000").strip().rstrip("/"),
        invite_ttl_hours=_parse_int(_get("INVITE_TTL_HOURS"), name="INVITE_TTL_HOURS", default=72, min_value=1),
        reset_ttl_minutes=_parse_int(_get("RESET_TTL_MINUTES"), name="RESET_TTL_MINUTES", default=60, min_value=1),
        rate_limit_forgot_password_per_min=_parse_int(
            _get("RATE_LIMIT_FORGOT_PASSWORD_PER_MIN"),
            name="RATE_LIMIT_FORGOT_PASSWORD_PER_MIN",
            default=5,
            min_value=1,
        ),
    )
    return validate_startup_config(settings)
