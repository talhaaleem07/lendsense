"""FastAPI service exposing the LendSense LangGraph underwriting workflow."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import hashlib
import io
from pathlib import Path
import re
import threading
import time
from typing import Any
import uuid

from fastapi import Depends, FastAPI, File, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from langgraph.types import Command
from pypdf import PdfReader

from agent.nodes import VALID_HUMAN_ACTIONS
from agent.params import DEFAULT_APPLICATION_DATE
from api import API_VERSION
from api.config import Settings, load_settings
from api.deps import (
    AppServices,
    ServiceOverrides,
    authenticated_officer,
    build_app_services,
    get_repository,
    get_services,
)
from api.errors import (
    ConflictError,
    DecisionRefusedError,
    DemoDocumentRejectedError,
    InvalidStateError,
    NotFoundError,
    PayloadTooLargeError,
    RequestIDLoggingMiddleware,
    ScoringTimeoutError,
    ServiceUnavailableError,
    UnsupportedMediaTypeError,
    ValidationAPIError,
    configure_api_logging,
    register_exception_handlers,
    scrub_sensitive_text,
)
from api.repository import (
    ApplicationRecord,
    DecisionRecord,
    DocumentRecord,
    Repository,
    ScoreRecord,
    utc_now_iso,
)
from api.schemas import (
    ApplicationCreate,
    ApplicationDetail,
    ApplicationListResponse,
    ApplicationStatus,
    ApplicationSummary,
    DecisionRequest,
    DecisionResult,
    DocumentMetadata,
    ErrorResponse,
    FirstReviewSummary,
    FlagSummary,
    HealthResponse,
    HumanAction,
    ReviewPacket,
    RiskFactor,
    ScoreResult,
    SupportingRule,
    sanitize_string,
)
from src.llm import GeminiAuthError

DEMO_MARKER = "SYNTHETIC DOCUMENT - DEMO ONLY"
_ALLOWED_PDF_CONTENT_TYPES = frozenset(
    {
        "",
        "application/pdf",
        "application/x-pdf",
        "application/octet-stream",
        "binary/octet-stream",
    }
)
_SAFE_FILENAME_CHARS_RE = re.compile(r"[^A-Za-z0-9._ -]+")

OPENAPI_DESCRIPTION = (
    "LendSense Underwriting Prototype API (Day 19).\n\n"
    "**WARNING — NO AUTHENTICATION / DO NOT DEPLOY:** This local prototype binds to "
    "`127.0.0.1` with no login, JWT verification, or rate limiting (planned for Day 20).\n\n"
    "**DEMO MODE ONLY:** Uploaded documents must be 1-3 page synthetic PDFs (<= 2 MB) "
    "containing the exact marker `SYNTHETIC DOCUMENT - DEMO ONLY`.\n\n"
    "**ADVISORY OUTPUT ONLY:** Model default probabilities and system recommendations are "
    "strictly advisory (`R-1.3`, `R-1.4`). Final lending authority stays with human loan officers.\n\n"
    "**SINGLE WORKER REQUIRED:** Run with `uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1`."
)

_ACTION_TO_STATUS: dict[str, ApplicationStatus] = {
    "approve": "decided",
    "decline": "decided",
    "request_documents": "documents_requested",
    "escalate": "escalated",
}


def _sanitize_upload_filename(raw_name: str | None) -> str:
    if not raw_name:
        return "upload.pdf"
    base = Path(str(raw_name).replace("\\", "/")).name
    try:
        cleaned = sanitize_string(base, field_name="filename", min_length=1, max_length=120)
    except ValueError:
        cleaned = "upload.pdf"
    cleaned = _SAFE_FILENAME_CHARS_RE.sub("_", cleaned).strip(" .")
    if not cleaned:
        return "upload.pdf"
    return cleaned[:120]


async def _read_upload_bounded(upload: UploadFile, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    chunk_size = 65536
    while True:
        chunk = await upload.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise PayloadTooLargeError(
                f"Uploaded file exceeds maximum allowed size of {max_bytes} bytes."
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _validate_and_store_pdf(
    raw_bytes: bytes,
    *,
    filename: str | None,
    content_type: str | None,
    application_id: str,
    settings: Settings,
) -> DocumentRecord:
    if len(raw_bytes) == 0:
        raise DemoDocumentRejectedError("Uploaded file is empty.")
    if len(raw_bytes) > settings.max_upload_bytes:
        raise PayloadTooLargeError(
            f"Uploaded file exceeds maximum allowed size of {settings.max_upload_bytes} bytes."
        )

    mime = (content_type or "").split(";")[0].strip().lower()
    if mime not in _ALLOWED_PDF_CONTENT_TYPES:
        raise UnsupportedMediaTypeError(
            f"Unsupported media type {mime!r}; expected application/pdf."
        )

    if not raw_bytes.startswith(b"%PDF-"):
        raise UnsupportedMediaTypeError("Uploaded file does not have valid %PDF- magic bytes.")

    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
        page_count = len(reader.pages)
        extracted_text = "\n".join((page.extract_text() or "") for page in reader.pages)
    except Exception:
        raise UnsupportedMediaTypeError("Uploaded file could not be parsed as a valid PDF.") from None

    if page_count < 1 or page_count > 3:
        raise DemoDocumentRejectedError(
            f"Uploaded PDF must have between 1 and 3 pages (received {page_count})."
        )

    collapsed_text = " ".join(extracted_text.split())
    has_marker = (DEMO_MARKER in extracted_text) or (DEMO_MARKER in collapsed_text)
    if settings.demo_mode and not has_marker:
        raise DemoDocumentRejectedError(
            f"Demo mode rejected PDF: missing required marker {DEMO_MARKER!r}."
        )

    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest_path = (upload_dir / f"{uuid.uuid4()}.pdf").resolve()
    dest_path.write_bytes(raw_bytes)

    return DocumentRecord(
        document_id=f"DOC-{uuid.uuid4().hex[:12].upper()}",
        application_id=application_id,
        version=0,  # Assigned atomically by repository.add_document
        original_filename=_sanitize_upload_filename(filename),
        stored_path=str(dest_path),
        content_type="application/pdf",
        size_bytes=len(raw_bytes),
        sha256=hashlib.sha256(raw_bytes).hexdigest(),
        page_count=page_count,
        demo_marker_verified=has_marker,
        uploaded_at=utc_now_iso(),
    )


def _doc_to_schema(doc: DocumentRecord | None) -> DocumentMetadata | None:
    if doc is None:
        return None
    return DocumentMetadata(
        document_id=doc.document_id,
        application_id=doc.application_id,
        version=doc.version,
        original_filename=doc.original_filename,
        content_type=doc.content_type,
        size_bytes=doc.size_bytes,
        sha256=doc.sha256,
        page_count=doc.page_count,
        demo_marker_verified=doc.demo_marker_verified,
        uploaded_at=doc.uploaded_at,
    )


def _decision_to_schema(dec: DecisionRecord | None) -> DecisionResult | None:
    if dec is None:
        return None
    return DecisionResult(
        application_id=dec.application_id,
        status=dec.status,  # type: ignore[arg-type]
        action=dec.action,  # type: ignore[arg-type]
        reason=dec.reason,
        officer_id=dec.officer_id,
        requires_second_review=dec.requires_second_review,
        pending_stage=dec.pending_stage,
        final_action=dec.final_action,  # type: ignore[arg-type]
        first_review=FirstReviewSummary(**dec.first_review) if dec.first_review else None,
        second_review=FirstReviewSummary(**dec.second_review) if dec.second_review else None,
        audit_id=dec.audit_id,
        decided_at=dec.decided_at,
    )


def _app_to_summary(app: ApplicationRecord) -> ApplicationSummary:
    return ApplicationSummary(
        application_id=app.application_id,
        status=app.status,  # type: ignore[arg-type]
        full_name=app.full_name,
        employer_name=app.employer_name,
        designation=app.designation,
        employment_years=app.employment_years,
        declared_monthly_income=app.declared_monthly_income,
        requested_loan_amount=app.requested_loan_amount,
        loan_term_months=app.loan_term_months,
        client_reference=app.client_reference,
        created_at=app.created_at,
        updated_at=app.updated_at,
    )


def _build_score_result_dict(
    *,
    app: ApplicationRecord,
    doc: DocumentRecord,
    graph_result: dict[str, Any],
    services: AppServices,
) -> dict[str, Any]:
    """Assemble ScoreResult payload without modifying model raw/calibrated probabilities."""
    verification = graph_result.get("verification") or {}
    score = graph_result.get("score") or {}
    explanation = graph_result.get("explanation") or {}
    policy = graph_result.get("policy") or {}
    memo = graph_result.get("memo") or {}

    # Pass model probabilities straight through without altering or re-computing them.
    raw_prob = score.get("raw_probability")
    cal_prob = score.get("calibrated_probability")
    risk_display = f"{cal_prob * 100.0:.2f}%" if cal_prob is not None else "N/A"

    flags = [
        FlagSummary(
            flag=str(f.get("flag", "")),
            severity=str(f.get("severity", "")),
            rule_ids=[str(r) for r in (f.get("rule_ids") or [])],
            summary=str(f.get("summary", "")),
        ).model_dump()
        for f in (verification.get("flags") or [])
    ]

    top_factors = [
        RiskFactor(
            feature=str(fac.get("feature", "")),
            friendly_name=str(fac.get("friendly_name", fac.get("feature", ""))),
            value=fac.get("value"),
            contribution=float(fac.get("contribution", 0.0)),
            abs_contribution=float(fac.get("abs_contribution", 0.0)),
            direction=str(fac.get("direction", "")),
        ).model_dump()
        for fac in (explanation.get("top_factors") or [])[:5]
    ]

    supporting_rules = [
        SupportingRule(
            rule_id=str(sr.get("rule_id", "")),
            title=str(sr.get("title", "")),
            score=float(sr.get("score", 0.0)),
            snippet=str(sr.get("snippet", "")),
        ).model_dump()
        for sr in (policy.get("supporting_rules") or [])
    ]

    interrupts = graph_result.get("__interrupt__") or []
    pending_stage = None
    if interrupts:
        iv = interrupts[0].value
        if isinstance(iv, dict):
            pending_stage = iv.get("stage")

    safe_errors = [scrub_sensitive_text(str(e)) for e in (graph_result.get("errors") or [])]

    return ScoreResult(
        application_id=app.application_id,
        document_version=doc.version,
        document_sha256=doc.sha256,
        flags=[FlagSummary(**f) for f in flags],
        verified_net_salary=verification.get("verified_net_salary"),
        raw_probability=raw_prob,
        calibrated_probability=cal_prob,
        calibrated_risk_display=risk_display,
        zone=str(score.get("zone", "unavailable")),
        top_factors=[RiskFactor(**tf) for tf in top_factors],
        top_factors_note=str(
            explanation.get(
                "note",
                "Contributions reflect statistical associations in the raw XGBoost model's log-odds margin, not causal claims.",
            )
        ),
        recommendation=str(policy.get("recommendation", "manual_review")),
        applicable_rule_ids=[str(r) for r in (policy.get("applicable_rule_ids") or [])],
        supporting_rules=[SupportingRule(**sr) for sr in supporting_rules],
        memo_text=str(memo.get("text", "")),
        memo_source=str(memo.get("source", "template")),
        requires_second_review=bool(policy.get("requires_second_review", False)),
        pending_stage=pending_stage or "human_approval",
        model_version=str(score.get("model_version") or services.model_version),
        calibrator_version=str(score.get("calibrator_version") or services.calibrator_version),
        policy_version=services.policy_version,
        model_hash=services.model_hash,
        scored_at=utc_now_iso(),
        errors=safe_errors,
    ).model_dump()


def _invoke_graph_score(
    services: AppServices,
    *,
    app: ApplicationRecord,
    doc: DocumentRecord,
    thread_id: str,
    cancel_event: threading.Event,
) -> dict[str, Any]:
    if cancel_event.is_set():
        raise TimeoutError("Scoring aborted prior to execution.")

    # Ensure lazy Gemini clients (when not injected) initialize under a lock once.
    with services.runtime_init_lock:
        if services.runtime.llm_client is None:
            try:
                services.runtime.get_llm_client()
            except GeminiAuthError:
                raise
            except Exception:
                pass
        if services.runtime.embedder is None:
            try:
                services.runtime.get_embedder()
            except GeminiAuthError:
                raise
            except Exception:
                pass

    app_input = {
        "application_id": app.application_id,
        "application_date": DEFAULT_APPLICATION_DATE,
        "form": {
            "full_name": app.full_name,
            "employer_name": app.employer_name,
            "designation": app.designation,
            "employment_years": app.employment_years,
            "declared_monthly_income": app.declared_monthly_income,
            "requested_loan_amount": app.requested_loan_amount,
            "loan_term_months": app.loan_term_months,
        },
        "model_inputs": dict(app.model_inputs),
        "slip_path": doc.stored_path,
    }
    config = {"configurable": {"thread_id": thread_id}}
    return services.graph.invoke(app_input, config)


def _get_pending_interrupt(services: AppServices, thread_id: str) -> tuple[str | None, dict[str, Any] | None]:
    snap = services.graph.get_state({"configurable": {"thread_id": thread_id}})
    if not snap.next:
        return None, None
    stage = str(snap.next[0])
    payload: dict[str, Any] | None = None
    tasks = getattr(snap, "tasks", None) or ()
    for t in tasks:
        interrupts = getattr(t, "interrupts", None) or ()
        if interrupts:
            val = getattr(interrupts[0], "value", None)
            if isinstance(val, dict):
                payload = val
                break
    return stage, payload


def create_app(
    settings: Settings | None = None,
    services: ServiceOverrides | None = None,
) -> FastAPI:
    """Create and configure the LendSense FastAPI application."""
    cfg = settings if settings is not None else load_settings()
    configure_api_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        app_services = build_app_services(cfg, overrides=services)
        app_instance.state.services = app_services
        try:
            yield
        finally:
            app_services.close()

    docs_url = "/docs" if cfg.docs_enabled else None
    redoc_url = "/redoc" if cfg.docs_enabled else None
    openapi_url = "/openapi.json" if cfg.docs_enabled else None

    app_instance = FastAPI(
        title="LendSense Underwriting API (Day 19 Prototype)",
        version=API_VERSION,
        description=OPENAPI_DESCRIPTION,
        docs_url=docs_url,
        redoc_url=redoc_url,
        openapi_url=openapi_url,
        lifespan=lifespan,
        responses={
            404: {"model": ErrorResponse},
            409: {"model": ErrorResponse},
            413: {"model": ErrorResponse},
            415: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
            504: {"model": ErrorResponse},
        },
    )

    app_instance.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-Request-ID", "Authorization"],
        expose_headers=["X-Request-ID", "X-Cache"],
    )
    app_instance.add_middleware(RequestIDLoggingMiddleware)
    register_exception_handlers(app_instance)

    @app_instance.get("/health", response_model=HealthResponse, tags=["System"])
    async def health(svc: AppServices = Depends(get_services)) -> HealthResponse:
        status = "ok" if (svc.model_loaded and svc.artifacts_verified) else "degraded"
        gen_model = (
            svc.runtime.llm_client.model_name
            if svc.runtime.llm_client is not None
            else svc.generation_model_name
        )
        emb_model = (
            svc.runtime.embedder.model_name
            if svc.runtime.embedder is not None
            else svc.embedding_model_name
        )
        return HealthResponse(
            status=status,
            model_loaded=svc.model_loaded,
            artifacts_verified=svc.artifacts_verified,
            demo_mode=svc.settings.demo_mode,
            checkpoint_backend=svc.settings.checkpoint_backend,
            policy_version=svc.policy_version,
            model_version=svc.model_version,
            calibrator_version=svc.calibrator_version,
            generation_model=gen_model,
            embedding_model=emb_model,
        )

    @app_instance.post(
        "/applications",
        response_model=ApplicationDetail,
        status_code=201,
        tags=["Applications"],
    )
    async def create_application(
        payload: ApplicationCreate,
        repo: Repository = Depends(get_repository),
    ) -> ApplicationDetail:
        now = utc_now_iso()
        app_id = f"APP-{uuid.uuid4().hex[:8].upper()}"
        record = ApplicationRecord(
            application_id=app_id,
            status="received",
            full_name=payload.full_name,
            employer_name=payload.employer_name,
            designation=payload.designation,
            employment_years=payload.employment_years,
            declared_monthly_income=payload.declared_monthly_income,
            requested_loan_amount=payload.requested_loan_amount,
            loan_term_months=payload.loan_term_months,
            model_inputs=dict(payload.model_inputs),
            client_reference=payload.client_reference,
            created_at=now,
            updated_at=now,
        )
        created = repo.create_application(record)
        return ApplicationDetail(
            **_app_to_summary(created).model_dump(),
            model_inputs=dict(created.model_inputs),
            latest_document=None,
            latest_score=None,
            latest_decision=None,
        )

    @app_instance.get(
        "/applications",
        response_model=ApplicationListResponse,
        tags=["Applications"],
    )
    async def list_applications(
        status: ApplicationStatus | None = Query(default=None),
        limit: int = Query(default=20, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
        repo: Repository = Depends(get_repository),
    ) -> ApplicationListResponse:
        items, total = repo.list_applications(status=status, limit=limit, offset=offset)
        return ApplicationListResponse(
            items=[_app_to_summary(item) for item in items],
            total=total,
            limit=limit,
            offset=offset,
        )

    @app_instance.get(
        "/applications/{application_id}",
        response_model=ApplicationDetail,
        tags=["Applications"],
    )
    async def get_application(
        application_id: str,
        repo: Repository = Depends(get_repository),
    ) -> ApplicationDetail:
        app_rec = repo.get_application(application_id)
        if app_rec is None:
            raise NotFoundError(f"Application {application_id!r} not found.")
        doc = repo.get_latest_document(application_id)
        score_rec = repo.get_score_result(application_id)
        dec_rec = repo.get_latest_decision(application_id)
        return ApplicationDetail(
            **_app_to_summary(app_rec).model_dump(),
            model_inputs=dict(app_rec.model_inputs),
            latest_document=_doc_to_schema(doc),
            latest_score=ScoreResult(**score_rec.payload) if score_rec else None,
            latest_decision=_decision_to_schema(dec_rec),
        )

    @app_instance.post(
        "/applications/{application_id}/documents",
        response_model=DocumentMetadata,
        status_code=201,
        tags=["Documents"],
    )
    async def upload_document(
        application_id: str,
        file: UploadFile = File(...),
        svc: AppServices = Depends(get_services),
        repo: Repository = Depends(get_repository),
    ) -> DocumentMetadata:
        app_rec = repo.get_application(application_id)
        if app_rec is None:
            raise NotFoundError(f"Application {application_id!r} not found.")
        if app_rec.status not in ("received", "document_uploaded", "pending_review", "documents_requested"):
            raise InvalidStateError(
                f"Cannot upload document while application is in status {app_rec.status!r}.",
                details={
                    "current_status": app_rec.status,
                    "attempted_status": "document_uploaded",
                },
            )

        raw_bytes = await _read_upload_bounded(file, svc.settings.max_upload_bytes)
        doc_rec = _validate_and_store_pdf(
            raw_bytes,
            filename=file.filename,
            content_type=file.content_type,
            application_id=application_id,
            settings=svc.settings,
        )
        try:
            saved = repo.add_document(application_id, doc_rec)
        except Exception:
            Path(doc_rec.stored_path).unlink(missing_ok=True)
            raise
        meta = _doc_to_schema(saved)
        assert meta is not None
        return meta

    @app_instance.post(
        "/applications/{application_id}/score",
        response_model=ScoreResult,
        tags=["Scoring"],
    )
    async def score_application(
        application_id: str,
        response: Response,
        force: bool = Query(default=False),
        svc: AppServices = Depends(get_services),
        repo: Repository = Depends(get_repository),
    ) -> ScoreResult:
        if not (svc.model_loaded and svc.artifacts_verified):
            raise ServiceUnavailableError(
                "Scoring service unavailable because model artifacts are missing or unverified."
            )

        app_rec = repo.get_application(application_id)
        if app_rec is None:
            raise NotFoundError(f"Application {application_id!r} not found.")
        if app_rec.status == "scoring":
            raise ConflictError(
                "Application is already being scored.",
                details={"current_status": "scoring"},
            )

        latest_doc = repo.get_latest_document(application_id)
        if latest_doc is None:
            raise InvalidStateError(
                "Cannot score application before a salary slip document is uploaded.",
                details={"current_status": app_rec.status, "allowed_next_states": ["document_uploaded"]},
            )

        # Idempotent cache check for identical document, policy version, and model hash.
        if not force and app_rec.status == "pending_review":
            existing_score = repo.get_score_result(application_id)
            if (
                existing_score is not None
                and existing_score.document_sha256 == latest_doc.sha256
                and existing_score.policy_version == svc.policy_version
                and existing_score.model_hash == svc.model_hash
            ):
                response.headers["X-Cache"] = "hit"
                return ScoreResult(**existing_score.payload)

        claimed_app, prev_status = repo.claim_for_scoring(
            application_id, allow_rescore=force
        )
        cancel_event = threading.Event()
        thread_id = (
            f"{application_id}:v{latest_doc.version}:{uuid.uuid4().hex[:8]}"
            if force
            else f"{application_id}:v{latest_doc.version}"
        )

        try:
            async def _run_under_limits() -> dict[str, Any]:
                async with svc.scoring_semaphore:
                    return await asyncio.to_thread(
                        _invoke_graph_score,
                        svc,
                        app=claimed_app,
                        doc=latest_doc,
                        thread_id=thread_id,
                        cancel_event=cancel_event,
                    )

            graph_result = await asyncio.wait_for(
                _run_under_limits(),
                timeout=svc.settings.score_timeout_seconds,
            )
        except asyncio.TimeoutError:
            cancel_event.set()
            repo.release_scoring_claim(application_id, prev_status)
            raise ScoringTimeoutError(
                f"Scoring timed out after {svc.settings.score_timeout_seconds} seconds."
            ) from None
        except GeminiAuthError:
            cancel_event.set()
            repo.release_scoring_claim(application_id, prev_status)
            raise ServiceUnavailableError(
                "External LLM authentication failed; contact the system administrator."
            ) from None
        except Exception:
            cancel_event.set()
            repo.release_scoring_claim(application_id, prev_status)
            raise

        payload_dict = _build_score_result_dict(
            app=claimed_app,
            doc=latest_doc,
            graph_result=graph_result,
            services=svc,
        )
        score_rec = ScoreRecord(
            score_id=f"SCR-{uuid.uuid4().hex[:12].upper()}",
            application_id=application_id,
            document_version=latest_doc.version,
            document_sha256=latest_doc.sha256,
            graph_thread_id=thread_id,
            is_current=True,
            payload=payload_dict,
            model_hash=svc.model_hash,
            policy_version=svc.policy_version,
            scored_at=payload_dict["scored_at"],
        )
        repo.save_score_result(application_id, score_rec, new_status="pending_review")
        response.headers["X-Cache"] = "miss"
        return ScoreResult(**payload_dict)

    @app_instance.get(
        "/applications/{application_id}/review",
        response_model=ReviewPacket,
        tags=["Review"],
    )
    async def get_review_packet(
        application_id: str,
        svc: AppServices = Depends(get_services),
        repo: Repository = Depends(get_repository),
    ) -> ReviewPacket:
        app_rec = repo.get_application(application_id)
        if app_rec is None:
            raise NotFoundError(f"Application {application_id!r} not found.")
        score_rec = repo.get_score_result(application_id)
        if score_rec is None or app_rec.status in ("received", "document_uploaded", "scoring"):
            raise InvalidStateError(
                "Application has not been scored yet.",
                details={
                    "current_status": app_rec.status,
                    "allowed_next_states": ["document_uploaded"]
                    if app_rec.status == "received"
                    else ["scoring"],
                },
            )

        stage, interrupt_payload = _get_pending_interrupt(svc, score_rec.graph_thread_id)
        score_obj = ScoreResult(**score_rec.payload)

        first_review: FirstReviewSummary | None = None
        validation_error: str | None = None
        if isinstance(interrupt_payload, dict):
            validation_error = interrupt_payload.get("validation_error")
            if stage == "second_review" and interrupt_payload.get("first_officer_id"):
                latest_dec = repo.get_latest_decision(application_id)
                first_review = FirstReviewSummary(
                    officer_id=str(interrupt_payload["first_officer_id"]),
                    action=str(interrupt_payload.get("first_action", "escalate")),  # type: ignore[arg-type]
                    reason=str(interrupt_payload.get("first_reason", "")),
                    decided_at=latest_dec.decided_at if latest_dec else None,
                )

        allowed_actions: list[HumanAction] = (
            list(VALID_HUMAN_ACTIONS)  # type: ignore[arg-type]
            if stage in ("human_approval", "second_review")
            else []
        )

        return ReviewPacket(
            application_id=app_rec.application_id,
            status=app_rec.status,  # type: ignore[arg-type]
            flags=score_obj.flags,
            declared_monthly_income=app_rec.declared_monthly_income,
            verified_net_salary=score_obj.verified_net_salary,
            raw_probability=score_obj.raw_probability,
            calibrated_probability=score_obj.calibrated_probability,
            calibrated_risk_display=score_obj.calibrated_risk_display,
            zone=score_obj.zone,
            top_factors=score_obj.top_factors,
            top_factors_note=score_obj.top_factors_note,
            recommendation=score_obj.recommendation,
            applicable_rule_ids=score_obj.applicable_rule_ids,
            supporting_rules=score_obj.supporting_rules,
            memo_text=score_obj.memo_text,
            memo_source=score_obj.memo_source,
            requires_second_review=score_obj.requires_second_review,
            pending_stage=stage,
            allowed_actions=allowed_actions,
            first_review=first_review,
            validation_error=validation_error,
            advisory_notice="AI output is strictly advisory only; final lending decision rests with a human loan officer (R-1.3, R-1.4).",
        )

    @app_instance.post(
        "/applications/{application_id}/decision",
        response_model=DecisionResult,
        tags=["Review"],
    )
    async def submit_decision(
        application_id: str,
        payload: DecisionRequest,
        svc: AppServices = Depends(get_services),
        repo: Repository = Depends(get_repository),
        auth_officer: str | None = Depends(authenticated_officer),
    ) -> DecisionResult:
        app_rec = repo.get_application(application_id)
        if app_rec is None:
            raise NotFoundError(f"Application {application_id!r} not found.")
        if app_rec.status not in ("pending_review", "awaiting_second_review"):
            raise InvalidStateError(
                f"Cannot record decision while application is in status {app_rec.status!r}.",
                details={
                    "current_status": app_rec.status,
                    "allowed_next_states": [],
                },
            )

        effective_officer = auth_officer or payload.officer_id
        if not effective_officer:
            raise ValidationAPIError(
                "officer_id is required when no authenticated officer identity is supplied.",
                details=[{"field": "body.officer_id", "type": "missing", "message": "Field required."}],
            )

        score_rec = repo.get_score_result(application_id)
        if score_rec is None:
            raise InvalidStateError(
                "No active score found for this application.",
                details={"current_status": app_rec.status},
            )

        stage, _ = _get_pending_interrupt(svc, score_rec.graph_thread_id)
        if stage not in ("human_approval", "second_review"):
            raise InvalidStateError(
                f"Application thread is not paused at a human review stage (stage={stage!r}).",
                details={"current_status": app_rec.status},
            )

        if stage == "human_approval":
            resume_payload = {
                "action": payload.action,
                "reason": payload.reason,
                "officer_id": effective_officer,
            }
        else:
            resume_payload = {
                "second_officer_id": effective_officer,
                "action": payload.action,
                "reason": payload.reason,
            }

        config = {"configurable": {"thread_id": score_rec.graph_thread_id}}
        res = await asyncio.to_thread(
            svc.graph.invoke,
            Command(resume=resume_payload),
            config,
        )

        interrupts = res.get("__interrupt__") or []
        if interrupts:
            iv = interrupts[0].value if isinstance(interrupts[0].value, dict) else {}
            validation_err = iv.get("validation_error")
            if validation_err:
                raise DecisionRefusedError(
                    str(validation_err),
                    details={
                        "stage": iv.get("stage"),
                        "attempt": iv.get("attempt"),
                        "recommendation": iv.get("recommendation"),
                    },
                )
            if iv.get("stage") == "second_review":
                human_state = res.get("human") or {}
                first_rev = FirstReviewSummary(
                    officer_id=str(human_state.get("officer_id", effective_officer)),
                    action=str(human_state.get("action", payload.action)),  # type: ignore[arg-type]
                    reason=str(human_state.get("reason", payload.reason)),
                    decided_at=human_state.get("decided_at"),
                )
                dec_rec = DecisionRecord(
                    decision_id=f"DEC-{uuid.uuid4().hex[:12].upper()}",
                    application_id=application_id,
                    graph_thread_id=score_rec.graph_thread_id,
                    status="awaiting_second_review",
                    action=first_rev.action,
                    reason=first_rev.reason,
                    officer_id=first_rev.officer_id,
                    requires_second_review=True,
                    pending_stage="second_review",
                    final_action=None,
                    first_review=first_rev.model_dump(),
                    second_review=None,
                    audit_id=None,
                    decided_at=str(human_state.get("decided_at") or utc_now_iso()),
                )
                saved = repo.save_decision(
                    application_id, dec_rec, new_status="awaiting_second_review"
                )
                out = _decision_to_schema(saved)
                assert out is not None
                return out

        human_state = res.get("human") or {}
        final_action = str(human_state.get("final_action") or human_state.get("action") or payload.action)
        new_status = _ACTION_TO_STATUS.get(final_action, "escalated")
        audit_id = f"AUD-{uuid.uuid4().hex[:12].upper()}"

        first_rev_obj = FirstReviewSummary(
            officer_id=str(human_state.get("officer_id", effective_officer)),
            action=str(human_state.get("action", final_action)),  # type: ignore[arg-type]
            reason=str(human_state.get("reason", payload.reason)),
            decided_at=human_state.get("decided_at"),
        )
        second_raw = human_state.get("second_review")
        second_rev_obj = (
            FirstReviewSummary(
                officer_id=str(second_raw.get("officer_id", "")),
                action=str(second_raw.get("action", final_action)),  # type: ignore[arg-type]
                reason=str(second_raw.get("reason", "")),
                decided_at=second_raw.get("decided_at"),
            )
            if isinstance(second_raw, dict)
            else None
        )
        dec_rec = DecisionRecord(
            decision_id=f"DEC-{uuid.uuid4().hex[:12].upper()}",
            application_id=application_id,
            graph_thread_id=score_rec.graph_thread_id,
            status=new_status,
            action=final_action,
            reason=second_rev_obj.reason if second_rev_obj else first_rev_obj.reason,
            officer_id=second_rev_obj.officer_id if second_rev_obj else first_rev_obj.officer_id,
            requires_second_review=bool((res.get("policy") or {}).get("requires_second_review", False)),
            pending_stage=None,
            final_action=final_action,
            first_review=first_rev_obj.model_dump(),
            second_review=second_rev_obj.model_dump() if second_rev_obj else None,
            audit_id=audit_id,
            decided_at=str(
                (second_rev_obj.decided_at if second_rev_obj else None)
                or first_rev_obj.decided_at
                or utc_now_iso()
            ),
        )
        saved = repo.save_decision(application_id, dec_rec, new_status=new_status)
        out = _decision_to_schema(saved)
        assert out is not None
        return out

    return app_instance


app = create_app()
