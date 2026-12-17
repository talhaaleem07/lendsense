"""FastAPI dependency wiring, startup artifact verification, and service lifecycle."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import hashlib
import json
import logging
import os
from pathlib import Path
import sqlite3
import threading
from typing import Any, Callable

from fastapi import Depends, Request
from psycopg_pool import ConnectionPool

from agent.graph import build_agent_graph, open_sqlite_checkpointer
from agent.nodes import AgentRuntime
from agent.params import PolicyParams, load_policy_params
from api.config import Settings, validate_startup_config
from api.db import PooledPolicyStore, create_neon_pool
from api.errors import API_LOGGER_NAME, ServiceUnavailableError, scrub_sensitive_text
from api.repository import Repository, SqliteRepository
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


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file without loading unnecessary copies."""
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


@dataclass
class AppServices:
    """Initialized runtime resources managed over the FastAPI application lifespan."""

    settings: Settings
    repo: Repository
    runtime: AgentRuntime
    graph: Any
    scoring_semaphore: asyncio.Semaphore
    artifacts_verified: bool
    model_loaded: bool
    model_hash: str
    policy_version: str
    model_version: str
    calibrator_version: str
    generation_model_name: str
    embedding_model_name: str
    artifact_problems: list[str] = field(default_factory=list)
    checkpointer_conn: sqlite3.Connection | None = None
    db_pool: ConnectionPool | None = None
    runtime_init_lock: threading.Lock = field(default_factory=threading.Lock)

    def close(self) -> None:
        """Close SQLite checkpointer, API repository, and Neon connection pool cleanly."""
        if self.db_pool is not None:
            self.db_pool.close()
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
    """Validate config, register demo upload dir, verify/load frozen artifacts, and compile graph."""
    validate_startup_config(settings)
    ov = overrides or ServiceOverrides()
    logger = logging.getLogger(API_LOGGER_NAME)

    if settings.demo_mode:
        register_allowed_slip_dir(settings.upload_dir)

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
    )
    runtime.get_tfidf_index()

    model_loaded = False
    model_version = "unavailable"
    calibrator_version = "unavailable"
    if artifacts_verified:
        try:
            meta, _cats = runtime.get_meta_and_categories()
            thresholds = runtime.get_thresholds()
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
                raise RuntimeError(
                    f"Startup aborted: failed to load frozen model artifacts ({type(exc).__name__})."
                ) from None

    checkpointer_conn: sqlite3.Connection | None = None
    if ov.checkpointer is not None:
        checkpointer = ov.checkpointer
    else:
        checkpointer_conn, checkpointer = open_sqlite_checkpointer(settings.checkpoint_db_path)

    graph = build_agent_graph(runtime=runtime, checkpointer=checkpointer)
    repo: Repository = (
        ov.repository if ov.repository is not None else SqliteRepository(settings.api_db_path)
    )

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

    return AppServices(
        settings=settings,
        repo=repo,
        runtime=runtime,
        graph=graph,
        scoring_semaphore=asyncio.Semaphore(settings.max_concurrent_scoring),
        artifacts_verified=artifacts_verified,
        model_loaded=model_loaded,
        model_hash=model_hash,
        policy_version=policy_version,
        model_version=model_version,
        calibrator_version=calibrator_version,
        generation_model_name=gen_name,
        embedding_model_name=emb_name,
        artifact_problems=artifact_problems,
        checkpointer_conn=checkpointer_conn,
        db_pool=db_pool,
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


def authenticated_officer() -> str | None:
    """Day 20 authentication hook returning the verified officer identity (None in Day 19)."""
    return None
