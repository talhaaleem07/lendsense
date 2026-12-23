"""FastAPI dependency wiring, JWT verification, startup checks, and lifecycle."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Callable

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from langgraph.checkpoint.memory import MemorySaver
from psycopg_pool import ConnectionPool

from agent.graph import build_agent_graph, open_sqlite_checkpointer
from agent.nodes import AgentRuntime
from agent.params import PolicyParams, load_policy_params
from api.artifacts_fetch import ArtifactFetchError, ensure_artifacts_from_github_release
from api.config import PROJECT_ROOT, Settings, validate_startup_config
from api.crypto import DocumentKeyring, parse_encryption_keyring
from api.email import ConsoleEmailSender, EmailSender, SmtpEmailSender
from api.db import (
    PooledPolicyStore,
    SchemaPostgresSaver,
    create_app_pool,
    create_checkpoint_pool,
    create_neon_pool,
)
from api.errors import (
    API_LOGGER_NAME,
    RateLimitError,
    ServiceUnavailableError,
    get_current_request_id,
    scrub_sensitive_text,
)
from api.monitoring import LatencyRingBuffer, load_drift_reference
from api.ratelimit import SlidingWindowRateLimiter, extract_client_ip
from api.repository import (
    InMemoryRepository,
    PostgresRepository,
    Repository,
    SqliteRepository,
    _as_utc_dt,
)
from api.security import (
    AuthenticatedOfficer,
    RevocationCache,
    UnauthorizedError,
    decode_access_token,
    require_officer_roles,
)
from api.storage import (
    CommandDocumentScanner,
    DocumentScanner,
    NullDocumentScanner,
    sweep_stale_temp_pdfs,
)
from src.extract import register_allowed_slip_dir
from src.llm import LLMClient
from src.policy_docs import parse_rules
from src.policy_store import EmbeddingClient, PolicyVectorStore

_CORE_ARTIFACT_KEYS: tuple[str, ...] = (
    "xgb_final",
    "final_model_meta",
    "calibrator_isotonic",
    "policy_thresholds",
    "categories",
)

bearer_scheme = HTTPBearer(
    auto_error=False,
    description="Bearer HS256 JWT issued by POST /auth/login.",
)


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_frozen_artifacts(settings: Settings) -> tuple[bool, list[str], str]:
    """Verify frozen model/calibrator/threshold artifacts against models/frozen_hashes.json."""
    problems: list[str] = []
    hashes_path = Path(settings.frozen_hashes_path)
    if not hashes_path.exists():
        return False, [f"Missing frozen hashes manifest: {hashes_path.name}"], ""

    try:
        manifest = json.loads(hashes_path.read_text(encoding="utf-8"))
        artifacts_map = manifest.get("artifacts")
        if not isinstance(artifacts_map, dict):
            return False, ["Invalid frozen_hashes.json structure (missing artifacts map)."], ""
    except Exception as exc:
        return False, [f"Failed reading frozen_hashes.json ({type(exc).__name__})."], ""

    configured_paths: dict[str, Path] = {
        "xgb_final": Path(settings.xgb_model_path),
        "final_model_meta": Path(settings.meta_path),
        "calibrator_isotonic": Path(settings.calibrator_path),
        "policy_thresholds": Path(settings.thresholds_path),
        "categories": Path(settings.categories_path),
    }

    for key in _CORE_ARTIFACT_KEYS:
        if key not in artifacts_map:
            problems.append(f"Artifact key {key!r} missing from frozen_hashes.json.")

    base_dir = hashes_path.resolve().parent.parent
    xgb_hash = ""
    for key, entry in artifacts_map.items():
        if not isinstance(entry, dict) or "sha256" not in entry:
            problems.append(f"Malformed frozen_hashes entry for {key!r}.")
            continue
        expected_sha = str(entry["sha256"]).lower()
        target_path = configured_paths.get(key)
        if target_path is None:
            rel = entry.get("relative_path")
            if not rel:
                problems.append(f"Missing relative_path for {key!r} in frozen_hashes.json.")
                continue
            target_path = (base_dir / str(rel)).resolve()
        if not target_path.exists():
            if key == "drift_reference":
                continue
            problems.append(f"Missing frozen artifact for {key!r}.")
            continue
        actual_sha = file_sha256(target_path).lower()
        if actual_sha != expected_sha:
            problems.append(f"SHA-256 mismatch for frozen artifact {key!r}.")
        elif key == "xgb_final":
            xgb_hash = actual_sha

    return len(problems) == 0, problems, xgb_hash


@dataclass
class ServiceOverrides:
    """Optional injected dependencies for offline testing or custom runtime wiring."""

    repository: Repository | None = None
    llm_client: LLMClient | None = None
    embedder: EmbeddingClient | None = None
    policy_store: PolicyVectorStore | None = None
    fake_scorer: Callable[[Any], dict[str, Any]] | None = None
    checkpointer: Any = None
    enable_rag_answer: bool = True
    use_db_pool: bool | None = None
    rate_limiter: SlidingWindowRateLimiter | None = None
    clock: Callable[[], float] | None = None
    mono_clock: Callable[[], float] | None = None
    document_scanner: DocumentScanner | None = None
    keyring: DocumentKeyring | None = None
    email_sender: EmailSender | None = None


@dataclass
class AppServices:
    """Initialized runtime resources managed over the FastAPI application lifespan."""

    settings: Settings
    repo: Repository
    runtime: AgentRuntime
    graph: Any
    checkpointer: Any
    scoring_semaphore: asyncio.Semaphore
    rate_limiter: SlidingWindowRateLimiter
    revocation_cache: RevocationCache
    clock: Callable[[], float]
    artifacts_verified: bool
    model_loaded: bool
    model_hash: str
    policy_version: str
    model_version: str
    calibrator_version: str
    generation_model_name: str
    embedding_model_name: str
    artifact_problems: list[str] = field(default_factory=list)
    policy_rules_list: tuple[dict[str, Any], ...] = ()
    policy_rules_by_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    t_low_percent: float = 13.2
    t_high_percent: float = 29.0
    background_tasks: set[asyncio.Task[Any]] = field(default_factory=set)
    checkpointer_conn: sqlite3.Connection | None = None
    db_pool: ConnectionPool | None = None
    app_pool: ConnectionPool | None = None
    cp_pool: ConnectionPool | None = None
    runtime_init_lock: threading.Lock = field(default_factory=threading.Lock)
    latency_metrics: LatencyRingBuffer = field(default_factory=LatencyRingBuffer)
    mono_clock: Callable[[], float] = time.monotonic
    process_started_mono: float = field(default_factory=time.monotonic)
    drift_reference: dict[str, Any] | None = None
    document_scanner: DocumentScanner = field(default_factory=NullDocumentScanner)
    keyring: DocumentKeyring = field(default_factory=lambda: DocumentKeyring(active_key_id="k1", keys={}))
    email_sender: EmailSender = field(default_factory=ConsoleEmailSender)

    def now_dt(self) -> datetime:
        return datetime.fromtimestamp(float(self.clock()), tz=timezone.utc)

    def close(self) -> None:
        """Close SQLite/Postgres checkpointer, API repository, and connection pools cleanly."""
        if self.db_pool is not None:
            self.db_pool.close()
        if self.cp_pool is not None:
            self.cp_pool.close()
        if self.app_pool is not None:
            self.app_pool.close()
        if self.checkpointer_conn is not None:
            self.checkpointer_conn.close()
        self.repo.close()


def _load_policy_rules(policy_md_path: Path) -> tuple[list[dict[str, Any]], str]:
    text = Path(policy_md_path).read_text(encoding="utf-8")
    rules = parse_rules(text)
    version = str(rules[0]["policy_version"]) if rules else "unknown"
    return rules, version


def build_app_services(
    settings: Settings,
    overrides: ServiceOverrides | None = None,
) -> AppServices:
    """Validate config, register upload dir, verify frozen artifacts, open pools, and compile graph."""
    validate_startup_config(settings)
    ov = overrides or ServiceOverrides()
    logger = logging.getLogger(API_LOGGER_NAME)
    wall_clock = ov.clock or time.time
    mono_clock = ov.mono_clock or time.monotonic

    if settings.checkpoint_backend == "postgres" and settings.web_concurrency > 1:
        logger.warning(
            "Multi-worker mode (%d workers) enabled with CHECKPOINT_BACKEND=postgres: "
            "rate limiting and MAX_CONCURRENT_SCORING semaphore are enforced per-process.",
            settings.web_concurrency,
        )

    # Register upload_dir in BOTH demo and production modes (P2a path guard fix)
    register_allowed_slip_dir(settings.upload_dir)
    swept = sweep_stale_temp_pdfs(settings.upload_dir)
    if swept:
        logger.info("swept_stale_temp_pdfs count=%d", swept)

    scanner: DocumentScanner = (
        ov.document_scanner
        if ov.document_scanner is not None
        else (
            CommandDocumentScanner(settings.antivirus_command)
            if settings.antivirus_command
            else NullDocumentScanner()
        )
    )

    if ov.keyring is not None:
        keyring = ov.keyring
    else:
        active_kid, key_map = parse_encryption_keyring(
            primary_key_b64=settings.document_encryption_key,
            primary_key_id=settings.document_encryption_key_id,
            retired_keyring_raw=settings.document_encryption_keyring,
        )
        keyring = DocumentKeyring(active_key_id=active_kid, keys=key_map)

    if ov.email_sender is not None:
        email_sender: EmailSender = ov.email_sender
    elif settings.email_sender == "smtp":
        email_sender = SmtpEmailSender(
            host=settings.smtp_host,
            port=settings.smtp_port,
            username=settings.smtp_username,
            password=settings.smtp_password,
            from_addr=settings.smtp_from,
        )
    else:
        email_sender = ConsoleEmailSender(
            logger_name=API_LOGGER_NAME,
            unmask_in_dev=settings.deployment_mode == "demo",
        )

    if settings.artifacts_source == "github_release":
        fetch_target = settings.model_dir or settings.artifacts_dir
        committed_manifest = (PROJECT_ROOT / "artifacts" / "manifest.json").resolve()
        try:
            fetch_res = ensure_artifacts_from_github_release(
                manifest_path=committed_manifest,
                target_dir=fetch_target,
                github_repo=settings.artifacts_github_repo,
                release_tag=settings.artifacts_release_tag,
                github_token=settings.artifacts_github_token,
                max_total_bytes=settings.artifacts_max_bytes,
            )
            logger.info(
                "artifacts_ready downloaded=%d skipped_valid=%d missing_optional=%d",
                len(fetch_res.downloaded),
                len(fetch_res.skipped_valid),
                len(fetch_res.missing_optional),
            )
        except ArtifactFetchError as exc:
            if not settings.allow_degraded:
                raise RuntimeError(f"Startup aborted: artifact fetch failed: {exc}") from None
            logger.warning("artifacts_fetch_degraded: %s", exc)

    artifacts_verified, artifact_problems, model_hash = verify_frozen_artifacts(settings)
    if not artifacts_verified and not settings.allow_degraded:
        raise RuntimeError(
            "Startup aborted: frozen artifact verification failed: "
            + "; ".join(artifact_problems)
        )

    policy_rules, policy_version = _load_policy_rules(settings.policy_md_path)
    params = (
        load_policy_params(settings.thresholds_path)
        if artifacts_verified and Path(settings.thresholds_path).exists()
        else PolicyParams()
    )

    db_pool: ConnectionPool | None = None
    policy_store: PolicyVectorStore | None = ov.policy_store
    if policy_store is None:
        should_pool = (
            ov.use_db_pool
            if ov.use_db_pool is not None
            else bool(os.getenv("DATABASE_URL", "").strip())
        )
        if should_pool:
            try:
                db_pool = create_neon_pool(min_size=1, max_size=4)
                db_pool.open(wait=True, timeout=15.0)
                policy_store = PooledPolicyStore(pool=db_pool)
            except Exception as exc:
                if db_pool is not None:
                    db_pool.close()
                    db_pool = None
                safe_msg = scrub_sensitive_text(str(exc))
                if not settings.allow_degraded:
                    raise RuntimeError(f"Failed to initialize Neon pool: {safe_msg}") from None
                logger.warning("neon_pool_degraded: %s", safe_msg)

    app_pool: ConnectionPool | None = None
    repo: Repository
    if ov.repository is not None:
        repo = ov.repository
    elif settings.repository_backend == "postgres":
        app_pool = create_app_pool(min_size=1, max_size=6)
        app_pool.open(wait=True, timeout=15.0)
        repo = PostgresRepository(pool=app_pool, schema=settings.db_schema)
    elif settings.repository_backend == "memory":
        repo = InMemoryRepository()
    else:
        repo = SqliteRepository(settings.api_db_path)

    now_dt = datetime.fromtimestamp(float(wall_clock()), tz=timezone.utc)
    # Purge expired token revocations & stale claims at startup (ignore only if degraded & unmigrated)
    try:
        repo.purge_expired_revocations(now=now_dt)
        repo.recover_stale_scoring_claims(
            stale_before=now_dt - timedelta(minutes=settings.score_stale_minutes),
            now=now_dt,
        )
    except Exception as exc:
        if app_pool is not None and not settings.allow_degraded:
            if db_pool is not None:
                db_pool.close()
            app_pool.close()
            safe_msg = scrub_sensitive_text(str(exc))
            raise RuntimeError(
                f"Database schema '{settings.db_schema}' is not ready (run python -m api.manage migrate): {safe_msg}"
            ) from None

    runtime = AgentRuntime(
        params=params,
        policy_rules=policy_rules,
        llm_client=ov.llm_client,
        embedder=ov.embedder,
        policy_store=policy_store,
        enable_rag_answer=ov.enable_rag_answer,
        audit_dir=settings.audit_dir,
        thresholds_path=settings.thresholds_path,
        meta_path=settings.meta_path,
        categories_path=settings.categories_path,
        xgb_model_path=settings.xgb_model_path,
        calibrator_path=settings.calibrator_path,
        fake_scorer=ov.fake_scorer,
        redact_pii_before_llm=settings.redact_pii_before_llm,
        min_input_coverage=settings.min_input_coverage,
        disable_llm_disk_cache=settings.deployment_mode == "production",
    )
    runtime.get_tfidf_index()

    model_loaded = False
    model_version = "unavailable"
    calibrator_version = "unavailable"
    t_low_val = float(params.t_low)
    t_high_val = float(params.t_high)
    if artifacts_verified:
        try:
            meta, _cats = runtime.get_meta_and_categories()
            thresholds = runtime.get_thresholds()
            if "t_low" in thresholds:
                t_low_val = float(thresholds["t_low"])
            if "t_high" in thresholds:
                t_high_val = float(thresholds["t_high"])
            if ov.fake_scorer is None:
                runtime.get_booster_and_calibrator()
            model_loaded = True
            model_version = str(meta.get("model_name", "xgboost_tuned_final"))
            calibrator_version = Path(
                str(thresholds.get("calibrator_file", "calibrator_isotonic.joblib"))
            ).stem
        except Exception as exc:
            artifact_problems.append(f"Model load failed ({type(exc).__name__}).")
            if not settings.allow_degraded:
                if db_pool is not None:
                    db_pool.close()
                if app_pool is not None:
                    app_pool.close()
                raise RuntimeError(
                    f"Startup aborted: failed to load frozen model artifacts ({type(exc).__name__})."
                ) from None

    cp_pool: ConnectionPool | None = None
    checkpointer_conn: sqlite3.Connection | None = None
    if ov.checkpointer is not None:
        checkpointer = ov.checkpointer
    elif settings.checkpoint_backend == "postgres":
        cp_pool = create_checkpoint_pool(schema=settings.db_schema, min_size=1, max_size=4)
        cp_pool.open(wait=True, timeout=15.0)
        checkpointer = SchemaPostgresSaver(cp_pool, schema=settings.db_schema)
    elif settings.checkpoint_backend == "memory":
        checkpointer = MemorySaver()
    else:
        checkpointer_conn, checkpointer = open_sqlite_checkpointer(settings.checkpoint_db_path)

    graph = build_agent_graph(runtime=runtime, checkpointer=checkpointer)

    gen_name = (
        ov.llm_client.model_name
        if ov.llm_client is not None
        else (os.getenv("GEMINI_MODEL", "").strip() or "auto-select")
    )
    emb_name = (
        ov.embedder.model_name
        if ov.embedder is not None
        else (os.getenv("GEMINI_EMBEDDING_MODEL", "").strip() or "auto-select")
    )

    limiter = ov.rate_limiter or SlidingWindowRateLimiter(clock=mono_clock)
    rev_cache = RevocationCache(clock=wall_clock)
    cached_rules = tuple(
        {
            "rule_id": str(r["rule_id"]),
            "section_number": int(r["section_number"]),
            "section_title": str(r["section_title"]),
            "title": str(r["title"]),
            "body": str(r["body"]),
            "tags": [str(t) for t in (r.get("tags") or [])],
        }
        for r in policy_rules
    )
    rules_index = {r["rule_id"]: r for r in cached_rules}

    return AppServices(
        settings=settings,
        repo=repo,
        runtime=runtime,
        graph=graph,
        checkpointer=checkpointer,
        scoring_semaphore=asyncio.Semaphore(settings.max_concurrent_scoring),
        rate_limiter=limiter,
        revocation_cache=rev_cache,
        clock=wall_clock,
        artifacts_verified=artifacts_verified,
        model_loaded=model_loaded,
        model_hash=model_hash,
        policy_version=policy_version,
        model_version=model_version,
        calibrator_version=calibrator_version,
        generation_model_name=gen_name,
        embedding_model_name=emb_name,
        artifact_problems=artifact_problems,
        policy_rules_list=cached_rules,
        policy_rules_by_id=rules_index,
        t_low_percent=round(t_low_val * 100.0, 1),
        t_high_percent=round(t_high_val * 100.0, 1),
        checkpointer_conn=checkpointer_conn,
        db_pool=db_pool,
        app_pool=app_pool,
        cp_pool=cp_pool,
        latency_metrics=LatencyRingBuffer(),
        mono_clock=mono_clock,
        process_started_mono=float(mono_clock()),
        drift_reference=load_drift_reference(settings.model_dir, PROJECT_ROOT),
        document_scanner=scanner,
        keyring=keyring,
        email_sender=email_sender,
    )


def get_services(request: Request) -> AppServices:
    """FastAPI dependency returning initialized AppServices."""
    services = getattr(request.app.state, "services", None)
    if services is None:
        raise ServiceUnavailableError("Service runtime is not initialized.")
    return services


def get_repository(services: AppServices = Depends(get_services)) -> Repository:
    """FastAPI dependency returning the configured application repository."""
    return services.repo


def get_settings_dep(services: AppServices = Depends(get_services)) -> Settings:
    """FastAPI dependency returning active Settings."""
    return services.settings


def _enforce_unauth_rate_limit(request: Request, svc: AppServices) -> None:
    ip = extract_client_ip(
        request,
        trust_proxy=svc.settings.trust_proxy,
        gateway_verified=bool(getattr(request.state, "gateway_verified", False)),
    )
    decision = svc.rate_limiter.check_and_hit(
        f"unauth:{ip}",
        limit=svc.settings.rate_limit_unauth_per_min,
        window_seconds=60.0,
    )
    if not decision.allowed:
        svc.repo.append_audit_event(
            actor="anonymous",
            action="rate_limit_hit",
            entity="rate_limit",
            entity_id="unauth",
            request_id=get_current_request_id(),
            payload={"bucket": "unauth", "limit": decision.limit},
            ts=svc.now_dt(),
        )
        raise RateLimitError(
            "Too many unauthenticated requests. Try again later.",
            retry_after=decision.retry_after_seconds,
        )


def _record_token_rejected(svc: AppServices, reason: str) -> None:
    svc.repo.append_audit_event(
        actor="anonymous",
        action="token_rejected",
        entity="auth",
        entity_id="bearer",
        request_id=get_current_request_id(),
        payload={"reason": reason},
        ts=svc.now_dt(),
    )


def get_current_officer(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    svc: AppServices = Depends(get_services),
) -> AuthenticatedOfficer:
    """Validate Bearer HS256 JWT, revocation status, active officer flag, and per-officer rate limit."""
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        _enforce_unauth_rate_limit(request, svc)
        _record_token_rejected(svc, "missing_bearer_token")
        raise UnauthorizedError("Missing Bearer authentication token.", reason="missing_bearer_token")

    try:
        claims = decode_access_token(
            credentials.credentials,
            secret=svc.settings.jwt_secret,
            clock=svc.clock,
        )
    except UnauthorizedError as exc:
        _enforce_unauth_rate_limit(request, svc)
        _record_token_rejected(svc, exc.reason)
        raise

    if svc.revocation_cache.is_cached_revoked(claims.jti) or svc.repo.is_token_revoked(claims.jti):
        svc.revocation_cache.mark_revoked(claims.jti, float(claims.exp))
        _enforce_unauth_rate_limit(request, svc)
        _record_token_rejected(svc, "token_revoked")
        raise UnauthorizedError("Authentication token has been revoked.", reason="token_revoked")

    officer = svc.repo.get_officer_by_id(claims.sub)
    if officer is None or not officer.active or officer.status != "active":
        _enforce_unauth_rate_limit(request, svc)
        _record_token_rejected(svc, "inactive_or_unknown_officer")
        raise UnauthorizedError("Authentication credentials are no longer active.", reason="inactive_officer")

    if officer.password_changed_at:
        pw_dt = _as_utc_dt(officer.password_changed_at)
        if pw_dt is not None and claims.iat < int(pw_dt.timestamp()):
            _enforce_unauth_rate_limit(request, svc)
            _record_token_rejected(svc, "token_revoked")
            raise UnauthorizedError("Authentication token has been revoked.", reason="token_revoked")

    if officer.role != claims.role:
        _enforce_unauth_rate_limit(request, svc)
        _record_token_rejected(svc, "role_claim_mismatch")
        raise UnauthorizedError("Authentication token role mismatch.", reason="role_claim_mismatch")

    rl = svc.rate_limiter.check_and_hit(
        f"auth:{officer.id}",
        limit=svc.settings.rate_limit_auth_per_min,
        window_seconds=60.0,
    )
    if not rl.allowed:
        svc.repo.append_audit_event(
            actor=officer.id,
            action="rate_limit_hit",
            entity="rate_limit",
            entity_id=officer.id,
            request_id=get_current_request_id(),
            payload={"bucket": "authenticated", "limit": rl.limit},
            ts=svc.now_dt(),
        )
        raise RateLimitError(
            "Authenticated request rate limit exceeded.",
            retry_after=rl.retry_after_seconds,
        )

    request.state.officer_role = officer.role
    return AuthenticatedOfficer(
        officer_id=officer.id,
        email=officer.email,
        full_name=officer.full_name,
        role=officer.role,
        jti=claims.jti,
        exp=claims.exp,
    )


def require_underwriter(
    officer: AuthenticatedOfficer = Depends(get_current_officer),
) -> AuthenticatedOfficer:
    """Restrict underwriting endpoints to officer and senior_officer roles."""
    return require_officer_roles(officer, ("officer", "senior_officer"))


def require_senior_officer(
    officer: AuthenticatedOfficer = Depends(get_current_officer),
) -> AuthenticatedOfficer:
    """Restrict senior underwriting endpoints strictly to senior_officer role."""
    return require_officer_roles(officer, ("senior_officer",))


def require_admin(
    officer: AuthenticatedOfficer = Depends(get_current_officer),
) -> AuthenticatedOfficer:
    """Restrict admin endpoints strictly to admin role."""
    return require_officer_roles(officer, ("admin",))


# Preserve backwards-compatible symbol alias for Day 19 imports
authenticated_officer = get_current_officer
