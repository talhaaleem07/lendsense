"""FastAPI service exposing the LendSense LangGraph underwriting workflow (Day 20)."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import hashlib
import io
import math
from pathlib import Path
import re
import secrets
import threading
from typing import Any, Literal
import uuid

from fastapi import Depends, FastAPI, File, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from langgraph.types import Command
from pypdf import PdfReader

from agent.nodes import VALID_HUMAN_ACTIONS, find_rules_by_tags
from agent.params import DEFAULT_APPLICATION_DATE
from api import API_VERSION
from api.audit import hash_client_ip, hash_pii_identifier, verify_audit_chain
from api.config import Settings, load_settings
from api.email import build_action_link
from api.monitoring import (
    PSI_ALERT_THRESHOLD,
    PSI_WARN_THRESHOLD,
    compute_drift_report,
    extract_monitored_drift_inputs,
)
from api.deps import (
    AppServices,
    ServiceOverrides,
    build_app_services,
    get_current_officer,
    get_repository,
    get_services,
    require_admin,
    require_senior_officer,
    require_underwriter,
)
from api.errors import (
    APIError,
    ConflictError,
    DecisionRefusedError,
    DemoDocumentRejectedError,
    DocumentActiveContentError,
    DocumentEncryptedError,
    DocumentNoTextError,
    DocumentQuotaExceededError,
    DocumentScanRejectedError,
    DocumentTooManyPagesError,
    InvalidStateError,
    NotFoundError,
    PayloadTooLargeError,
    RateLimitError,
    RequestIDLoggingMiddleware,
    ScoringTimeoutError,
    ServiceUnavailableError,
    UnsupportedMediaTypeError,
    ValidationAPIError,
    configure_api_logging,
    get_current_request_id,
    register_exception_handlers,
    scrub_sensitive_text,
)
from api.ratelimit import extract_client_ip
from api.repository import (
    ApplicationRecord,
    DecisionRecord,
    DocumentRecord,
    DriftObservationRecord,
    OfficerRecord,
    Repository,
    ScoreRecord,
    UserTokenRecord,
    _as_utc_dt,
    utc_now_iso,
)
from api.schemas import (
    AcceptInviteRequest,
    AdminUserCreateRequest,
    AdminUserListResponse,
    AdminUserRoleUpdateRequest,
    AdminUserSummary,
    ApplicationAuditResponse,
    ApplicationAssignRequest,
    ApplicationCreate,
    ApplicationDetail,
    ApplicationListResponse,
    ApplicationStatus,
    ApplicationSummary,
    AuditEventResponse,
    AuditVerifyResponse,
    ChangePasswordRequest,
    ChangePasswordResponse,
    DecisionRequest,
    DecisionResult,
    DeleteReasonRequest,
    DeleteResultResponse,
    DocumentMetadata,
    ErrorResponse,
    FirstReviewSummary,
    ForgotPasswordRequest,
    MessageResponse,
    ResetPasswordRequest,
    FlagSummary,
    HealthResponse,
    HumanAction,
    LoginRequest,
    LoginResponse,
    LogoutResponse,
    OfficerProfile,
    PasswordPolicyResponse,
    PolicyRuleItem,
    PolicyRulesListResponse,
    PolicyThresholdsDisplay,
    PublicConfigResponse,
    ReviewPacket,
    RiskFactor,
    ScoreAcceptedResponse,
    ScoreResult,
    SupportingRule,
    VerificationCheckItem,
    sanitize_string,
)
from api.security import (
    AuthenticatedOfficer,
    PASSWORD_SPECIAL_CHARS,
    PasswordPolicyConfig,
    PasswordPolicyViolation,
    UnauthorizedError,
    _hash_password_raw,
    authorize_decision_submission,
    create_access_token,
    dummy_password_verify,
    generate_user_token,
    hash_password,
    hash_user_token,
    validate_password_policy,
    verify_password,
)
from api.storage import temp_slip_file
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
_RULE_ID_RE = re.compile(r"^R-\d{1,2}\.\d{1,2}$")

OPENAPI_DESCRIPTION = (
    "LendSense Underwriting Prototype API (Day 20 — Postgres, JWT Auth, Rate Limiting, Tamper-Evident Audit).\n\n"
    "**AUTH REQUIRED:** Every endpoint except `GET /health` and `POST /auth/login` requires an "
    "`Authorization: Bearer <token>` HS256 JWT issued by `/auth/login`. `officer_id` is derived "
    "strictly from the authenticated token.\n\n"
    "**DEMO MODE ONLY:** Uploaded documents must be 1-3 page synthetic PDFs (<= 2 MB) "
    "containing the exact marker `SYNTHETIC DOCUMENT - DEMO ONLY`. Bytes are stored in Postgres `bytea`.\n\n"
    "**ADVISORY OUTPUT ONLY:** Model default probabilities and system recommendations are "
    "strictly advisory (`R-1.3`, `R-1.4`). Final lending authority stays with human loan officers."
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


_ACTIVE_PDF_TOKEN_RE = re.compile(
    rb"/(?:JavaScript|JS|Launch|EmbeddedFile|RichMedia|AA)\b"
)
_OPEN_ACTION_RE = re.compile(rb"/OpenAction\s*(?:<<|\d+\s+\d+\s+R)")


def _scan_pdf_active_content(raw_bytes: bytes, reader: PdfReader) -> bool:
    """Return True if the PDF contains disallowed active content or embedded files."""
    if _ACTIVE_PDF_TOKEN_RE.search(raw_bytes) or _OPEN_ACTION_RE.search(raw_bytes):
        return True
    try:
        root = reader.trailer.get("/Root")
        if hasattr(root, "get_object"):
            root = root.get_object()
        if isinstance(root, dict):
            if "/OpenAction" in root or "/AA" in root:
                oa = root.get("/OpenAction")
                if hasattr(oa, "get_object"):
                    oa = oa.get_object()
                if "/AA" in root or isinstance(oa, dict):
                    return True
            names = root.get("/Names")
            if hasattr(names, "get_object"):
                names = names.get_object()
            if isinstance(names, dict) and ("/JavaScript" in names or "/EmbeddedFiles" in names):
                return True
        for page in reader.pages:
            if "/AA" in page:
                return True
            annots = page.get("/Annots")
            if hasattr(annots, "get_object"):
                annots = annots.get_object()
            if isinstance(annots, list):
                for annot in annots:
                    obj = annot.get_object() if hasattr(annot, "get_object") else annot
                    if isinstance(obj, dict):
                        act = obj.get("/A")
                        if hasattr(act, "get_object"):
                            act = act.get_object()
                        if isinstance(act, dict) and act.get("/S") in ("/JavaScript", "/Launch", "/RichMedia"):
                            return True
    except Exception:
        return True
    return False


def _validate_pdf_bytes(
    raw_bytes: bytes,
    *,
    filename: str | None,
    content_type: str | None,
    application_id: str,
    uploaded_by: str,
    settings: Settings,
) -> DocumentRecord:
    if len(raw_bytes) == 0:
        if settings.demo_mode:
            raise DemoDocumentRejectedError("Uploaded file is empty.")
        raise DocumentNoTextError("Uploaded file is empty.")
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
    except Exception:
        raise UnsupportedMediaTypeError("Uploaded file could not be parsed as a valid PDF.") from None

    if getattr(reader, "is_encrypted", False):
        raise DocumentEncryptedError(
            "Encrypted or password-protected PDFs are not supported. Upload an unlocked PDF."
        )

    if _scan_pdf_active_content(raw_bytes, reader):
        raise DocumentActiveContentError(
            "Uploaded PDF contains disallowed active content (JavaScript, actions, or embedded files)."
        )

    try:
        page_count = len(reader.pages)
        extracted_text = "\n".join((page.extract_text() or "") for page in reader.pages)
    except Exception:
        raise UnsupportedMediaTypeError("Uploaded file could not be parsed as a valid PDF.") from None

    if page_count < 1 or page_count > settings.max_pdf_pages:
        raise DocumentTooManyPagesError(
            f"Uploaded PDF must have between 1 and {settings.max_pdf_pages} pages (received {page_count})."
        )

    if len(extracted_text.strip()) < settings.min_pdf_text_chars:
        raise DocumentNoTextError(
            "Uploaded PDF has no selectable text. Scanned or image-only PDFs are not supported yet (no OCR)."
        )

    collapsed_text = " ".join(extracted_text.split())
    has_marker = (DEMO_MARKER in extracted_text) or (DEMO_MARKER in collapsed_text)
    if settings.demo_mode and not has_marker:
        raise DemoDocumentRejectedError(
            f"Demo mode rejected PDF: missing required marker {DEMO_MARKER!r}."
        )

    return DocumentRecord(
        document_id=f"DOC-{uuid.uuid4().hex[:12].upper()}",
        application_id=application_id,
        version=0,
        original_filename=_sanitize_upload_filename(filename),
        content_type="application/pdf",
        size_bytes=len(raw_bytes),
        sha256=hashlib.sha256(raw_bytes).hexdigest(),
        page_count=page_count,
        demo_marker_verified=has_marker,
        uploaded_at=utc_now_iso(),
        content=raw_bytes,
        uploaded_by=uploaded_by,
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
        uploaded_by=doc.uploaded_by,
        uploaded_at=doc.uploaded_at,
        content_purged_at=doc.content_purged_at,
        encrypted=bool(doc.enc_key_id),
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


def _app_to_summary(
    app: ApplicationRecord,
    *,
    latest_document_version: int | None = None,
    latest_zone: str | None = None,
    latest_recommendation: str | None = None,
    requires_second_review: bool | None = None,
) -> ApplicationSummary:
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
        created_by=app.created_by,
        assigned_to=app.assigned_to,
        created_at=app.created_at,
        updated_at=app.updated_at,
        latest_document_version=latest_document_version,
        latest_zone=latest_zone,
        latest_recommendation=latest_recommendation,
        requires_second_review=requires_second_review,
    )


_ELIGIBILITY_LABELS: dict[str, str] = {
    "minimum_tenure": "Minimum employment tenure",
    "minimum_net_salary": "Minimum verified net salary",
    "loan_amount_and_term_limits": "Loan amount & term limits",
    "debt_burden_ratio": "Debt-burden ratio (DBR)",
    "bureau_delinquency_and_refusals": "Bureau delinquency & prior refusals",
}


def _build_verification_checks(
    *,
    verification: dict[str, Any],
    declared_income: int,
    policy_rules: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build sanitized document and eligibility check rows (zero raw slip text)."""
    per_check = verification.get("per_check") or {}
    flags = verification.get("flags") or []
    flag_by_name = {str(f.get("flag", "")): f for f in flags if isinstance(f, dict)}
    verified_net = verification.get("verified_net_salary")
    rows: list[dict[str, Any]] = []

    def _flag_rules(flag_name: str, tags: set[str], *, exclude_tags: set[str] = frozenset()) -> list[str]:
        flg = flag_by_name.get(flag_name)
        if flg and flg.get("rule_ids"):
            return [str(r) for r in flg["rule_ids"]]
        return find_rules_by_tags(policy_rules, tags, exclude_tags=exclude_tags)

    # 1. Prompt injection quarantine
    inj = per_check.get("injection") or {}
    inj_flag = flag_by_name.get("injection_present")
    inj_failed = bool(inj_flag is not None or inj.get("passed") is False)
    rows.append(
        VerificationCheckItem(
            key="injection",
            category="document",
            label="Prompt-injection quarantine",
            status="blocking" if inj_failed else "pass",
            rule_ids=_flag_rules("injection_present", {"injection_present"}),
            severity="quarantined" if inj_failed else "clean",
            detail=(
                "Document contained instruction-like text and was quarantined."
                if inj_failed
                else "No instruction-like patterns detected in slip text."
            ),
        ).model_dump()
    )

    # 2. Required field completeness
    comp = per_check.get("completeness") or {}
    miss_flag = flag_by_name.get("missing_field")
    comp_passed = comp.get("passed")
    if miss_flag is not None or comp_passed is False:
        missing_fields = [
            str(x)
            for x in (comp.get("missing_fields") or (miss_flag or {}).get("missing_fields") or [])
            if str(x) in ("employee_name", "employer_name", "net_salary", "salary_month")
        ]
        comp_detail = (
            f"Missing required extracted slip fields: {', '.join(missing_fields)}."
            if missing_fields
            else scrub_sensitive_text(str((miss_flag or {}).get("summary") or "Incomplete or unreadable slip fields."))
        )
        rows.append(
            VerificationCheckItem(
                key="completeness",
                category="document",
                label="Required slip fields",
                status="blocking",
                rule_ids=_flag_rules("missing_field", {"missing_field"}),
                severity=str((miss_flag or {}).get("severity") or "incomplete_fields"),
                detail=comp_detail,
            ).model_dump()
        )
    else:
        rows.append(
            VerificationCheckItem(
                key="completeness",
                category="document",
                label="Required slip fields",
                status="pass" if comp_passed is True else "unavailable",
                rule_ids=_flag_rules("missing_field", {"missing_field"}),
                severity="complete" if comp_passed is True else "unavailable",
                detail=(
                    "All core salary slip fields were extracted."
                    if comp_passed is True
                    else "Slip completeness check unavailable."
                ),
            ).model_dump()
        )

    # 3. Employee name match
    nm = per_check.get("name_match") or {}
    nm_flag = flag_by_name.get("name_mismatch")
    nm_sim = float(nm["similarity"]) if nm.get("similarity") is not None else None
    nm_passed = nm.get("passed")
    rows.append(
        VerificationCheckItem(
            key="name_match",
            category="document",
            label="Applicant name match",
            status="blocking" if (nm_flag is not None or nm_passed is False) else ("pass" if nm_passed is True else "unavailable"),
            rule_ids=_flag_rules("name_mismatch", {"name_mismatch"}),
            severity=str((nm_flag or {}).get("severity") or ("matched" if nm_passed is True else "unverified")),
            similarity=nm_sim,
            detail=(
                scrub_sensitive_text(str((nm_flag or {}).get("summary") or f"Employee name mismatch (similarity={nm_sim:.2f})."))
                if (nm_flag is not None or nm_passed is False)
                else (
                    f"Applicant name matches slip (similarity={nm_sim:.2f})."
                    if nm_passed is True and nm_sim is not None
                    else "Name comparison skipped due to missing slip name."
                )
            ),
        ).model_dump()
    )

    # 4. Employer name match
    em = per_check.get("employer_match") or {}
    em_flag = flag_by_name.get("employer_mismatch")
    em_sim = float(em["similarity"]) if em.get("similarity") is not None else None
    em_passed = em.get("passed")
    rows.append(
        VerificationCheckItem(
            key="employer_match",
            category="document",
            label="Employer name match",
            status="blocking" if (em_flag is not None or em_passed is False) else ("pass" if em_passed is True else "unavailable"),
            rule_ids=_flag_rules("employer_mismatch", {"employer_mismatch"}),
            severity=str((em_flag or {}).get("severity") or ("matched" if em_passed is True else "unverified")),
            similarity=em_sim,
            detail=(
                scrub_sensitive_text(str((em_flag or {}).get("summary") or f"Employer mismatch (similarity={em_sim:.2f})."))
                if (em_flag is not None or em_passed is False)
                else (
                    f"Employer name matches slip (similarity={em_sim:.2f})."
                    if em_passed is True and em_sim is not None
                    else "Employer comparison skipped due to missing slip employer."
                )
            ),
        ).model_dump()
    )

    # 5. Slip freshness
    fr = per_check.get("freshness") or {}
    fr_flag = flag_by_name.get("stale_document")
    months_old = int(fr["months_old"]) if fr.get("months_old") is not None else None
    fr_passed = fr.get("passed")
    fr_sev = str((fr_flag or fr).get("severity") or ("fresh" if fr_passed is True else "unverified"))
    if fr_flag is not None or fr_passed is False:
        fr_detail = (
            f"Slip age is {months_old} month(s) ({fr_sev})."
            if months_old is not None
            else "Slip date could not be verified as current."
        )
        fr_status: str = "blocking"
    elif fr_passed is True:
        fr_detail = f"Slip is {months_old} month(s) old (within 3-month limit)." if months_old is not None else "Slip freshness verified."
        fr_status = "pass"
    else:
        fr_detail = "Slip month unavailable for freshness verification."
        fr_status = "unavailable"
    rows.append(
        VerificationCheckItem(
            key="freshness",
            category="document",
            label="Salary slip freshness",
            status=fr_status,  # type: ignore[arg-type]
            rule_ids=_flag_rules("stale_document", {"stale_document"}),
            severity=fr_sev,
            months_old=months_old,
            detail=fr_detail,
        ).model_dump()
    )

    # 6. Slip arithmetic consistency
    ar = per_check.get("arithmetic") or {}
    ar_flag = flag_by_name.get("arithmetic_inconsistent")
    diff_pkr = int(ar["diff_pkr"]) if ar.get("diff_pkr") is not None else None
    ar_passed = ar.get("passed")
    rows.append(
        VerificationCheckItem(
            key="arithmetic",
            category="document",
            label="Slip arithmetic consistency",
            status="blocking" if (ar_flag is not None or ar_passed is False) else ("pass" if ar_passed is True else "unavailable"),
            rule_ids=_flag_rules("arithmetic_inconsistent", {"arithmetic_inconsistent"}),
            severity=str((ar_flag or {}).get("severity") or ("consistent" if ar_passed is True else "unverified")),
            diff_pkr=diff_pkr,
            detail=(
                scrub_sensitive_text(str((ar_flag or {}).get("summary") or "Slip gross minus deductions differs from net pay."))
                if (ar_flag is not None or ar_passed is False)
                else (
                    f"Gross minus deductions matches net salary (diff PKR {diff_pkr or 0:,})."
                    if ar_passed is True
                    else "Gross/deduction totals unavailable for arithmetic check."
                )
            ),
        ).model_dump()
    )

    # 7. Declared vs verified income consistency
    inc = per_check.get("income_match") or {}
    inc_flag = flag_by_name.get("income_mismatch")
    inc_passed = inc.get("passed")
    diff_pct = float(inc["diff_pct"]) if inc.get("diff_pct") is not None else None
    inc_sev = str((inc_flag or inc).get("severity") or "unverifiable")
    if inc_flag is not None or inc_passed is False:
        inc_status: str = "blocking" if inc_sev == "above_escalation_threshold" else "attention"
        inc_rules = _flag_rules(
            "income_mismatch",
            {"income_mismatch", "escalation"} if inc_status == "blocking" else {"income_mismatch", "verification"},
            exclude_tags=frozenset() if inc_status == "blocking" else {"escalation"},
        )
        ver_str = f"PKR {verified_net:,}" if verified_net is not None else "Unavailable"
        pct_str = f" ({diff_pct:+.1f}%)" if diff_pct is not None else ""
        inc_detail = f"Declared PKR {declared_income:,} vs verified {ver_str}{pct_str}; {inc_sev.replace('_', ' ')}."
    elif inc_passed is True:
        inc_status = "pass"
        inc_rules = find_rules_by_tags(policy_rules, {"income_mismatch", "verification"}, exclude_tags={"escalation"})
        ver_str = f"PKR {verified_net:,}" if verified_net is not None else "Unavailable"
        pct_str = f" ({diff_pct:+.1f}%)" if diff_pct is not None else ""
        inc_detail = f"Declared PKR {declared_income:,} vs verified {ver_str}{pct_str} within tolerance."
    else:
        inc_status = "unavailable"
        inc_rules = find_rules_by_tags(policy_rules, {"income_mismatch", "verification"}, exclude_tags={"escalation"})
        inc_detail = f"Declared PKR {declared_income:,}; verified net salary unavailable."
    rows.append(
        VerificationCheckItem(
            key="income_match",
            category="document",
            label="Declared vs verified income",
            status=inc_status,  # type: ignore[arg-type]
            rule_ids=inc_rules,
            severity=inc_sev,
            diff_pct=diff_pct,
            detail=inc_detail,
        ).model_dump()
    )

    # 8. Eligibility & affordability checks
    for item in verification.get("eligibility_findings") or []:
        if not isinstance(item, dict):
            continue
        chk_key = str(item.get("check", "eligibility"))
        passed = bool(item.get("passed", False))
        status_val: str = (
            "pass"
            if passed
            else ("blocking" if chk_key in ("minimum_net_salary", "loan_amount_and_term_limits") else "attention")
        )
        rows.append(
            VerificationCheckItem(
                key=chk_key,
                category="eligibility",
                label=_ELIGIBILITY_LABELS.get(chk_key, chk_key.replace("_", " ").capitalize()),
                status=status_val,  # type: ignore[arg-type]
                rule_ids=[str(r) for r in (item.get("rule_ids") or [])],
                severity="passed" if passed else ("failed_gate" if status_val == "blocking" else "review_required"),
                detail=scrub_sensitive_text(str(item.get("detail", ""))),
                dbr_pct=float(item["dbr_pct"]) if item.get("dbr_pct") is not None else None,
            ).model_dump()
        )

    return rows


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

    raw_prob = score.get("raw_probability")
    cal_prob = score.get("calibrated_probability")
    score_status = str(score.get("score_status", "scored"))
    coverage_gated = score_status == "insufficient_inputs"
    input_coverage = score.get("input_coverage")
    supplied_inputs_count = score.get("supplied_inputs_count")
    total_model_features = int(score.get("total_model_features") or 205)

    if coverage_gated:
        presented_raw = None
        presented_cal = None
        presented_zone = "unavailable"
        risk_display = "Insufficient inputs"
    else:
        presented_raw = raw_prob
        presented_cal = cal_prob
        presented_zone = str(score.get("zone", "unavailable"))
        risk_display = f"{cal_prob * 100.0:.2f}%" if cal_prob is not None else "N/A"

    flags = [
        FlagSummary(
            flag=str(f.get("flag", "")),
            severity=str(f.get("severity", "")),
            rule_ids=[str(r) for r in (f.get("rule_ids") or [])],
            summary="Document contained instruction-like text and was quarantined."
            if str(f.get("flag", "")) == "injection_present"
            else scrub_sensitive_text(str(f.get("summary", ""))),
        ).model_dump()
        for f in (verification.get("flags") or [])
    ]
    verification_checks = _build_verification_checks(
        verification=verification,
        declared_income=app.declared_monthly_income,
        policy_rules=list(services.runtime.policy_rules),
    )
    rule_reasons = {
        str(k): scrub_sensitive_text(str(v))
        for k, v in (policy.get("rule_reasons") or {}).items()
        if str(k).strip()
    }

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
        verification_checks=[VerificationCheckItem(**vc) for vc in verification_checks],
        verified_net_salary=verification.get("verified_net_salary"),
        raw_probability=presented_raw,
        calibrated_probability=presented_cal,
        calibrated_risk_display=risk_display,
        zone=presented_zone,
        top_factors=[RiskFactor(**tf) for tf in top_factors],
        top_factors_note=str(
            explanation.get(
                "note",
                "Contributions reflect statistical associations in the raw XGBoost model's log-odds margin, not causal claims.",
            )
        ),
        recommendation=str(policy.get("recommendation", "manual_review")),
        applicable_rule_ids=[str(r) for r in (policy.get("applicable_rule_ids") or [])],
        rule_reasons=rule_reasons,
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
        input_coverage=float(input_coverage) if input_coverage is not None else None,
        supplied_inputs_count=int(supplied_inputs_count) if supplied_inputs_count is not None else None,
        total_model_features=total_model_features,
        score_status="insufficient_inputs" if coverage_gated else "scored",
    ).model_dump()


def _clear_graph_thread_if_possible(services: AppServices, thread_id: str) -> None:
    """Clear prior LangGraph checkpoint state for `thread_id` before a fresh/forced score."""
    delete_fn = getattr(services.checkpointer, "delete_thread", None)
    if callable(delete_fn):
        delete_fn(thread_id)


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

    _clear_graph_thread_if_possible(services, thread_id)

    if doc.content_purged_at is not None:
        raise InvalidStateError(
            "Document bytes have been purged per retention policy; upload a new document before re-scoring.",
            details={"reason": "document_content_purged"},
        )

    plaintext_bytes = services.keyring.decrypt(
        doc.content,
        key_id=doc.enc_key_id,
        nonce=doc.enc_nonce,
        tag=doc.enc_tag,
    )
    with temp_slip_file(plaintext_bytes, services.settings.upload_dir) as temp_pdf_path:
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
            "slip_path": str(temp_pdf_path),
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


def recover_stale_claims(services: AppServices) -> list[str]:
    """Reset applications stuck in 'scoring' past SCORE_STALE_MINUTES back to document_uploaded."""
    now_dt = services.now_dt()
    cutoff = now_dt - timedelta(minutes=services.settings.score_stale_minutes)
    return services.repo.recover_stale_scoring_claims(stale_before=cutoff, now=now_dt)


def _persist_score_success(
    svc: AppServices,
    repo: Repository,
    *,
    app: ApplicationRecord,
    doc: DocumentRecord,
    graph_result: dict[str, Any],
    actor: str,
    request_id: str,
) -> dict[str, Any]:
    payload_dict = _build_score_result_dict(
        app=app,
        doc=doc,
        graph_result=graph_result,
        services=svc,
    )
    thresholds_meta = (
        svc.runtime.get_thresholds()
        if svc.artifacts_verified and Path(svc.settings.thresholds_path).exists()
        else {}
    )
    raw_score_state = graph_result.get("score") or {}
    score_rec = ScoreRecord(
        score_id=f"SCR-{uuid.uuid4().hex[:12].upper()}",
        application_id=app.application_id,
        document_id=doc.document_id,
        document_version=doc.version,
        document_sha256=doc.sha256,
        graph_thread_id=app.application_id,
        is_current=True,
        payload=payload_dict,
        model_hash=svc.model_hash,
        policy_version=svc.policy_version,
        thresholds={
            "t_low": thresholds_meta.get("t_low"),
            "t_high": thresholds_meta.get("t_high"),
        },
        input_coverage=payload_dict.get("input_coverage"),
        score_status=str(payload_dict.get("score_status", "scored")),
        raw_probability=raw_score_state.get("raw_probability"),
        calibrated_probability=raw_score_state.get("calibrated_probability"),
        scored_at=payload_dict["scored_at"],
    )
    repo.save_score_result(app.application_id, score_rec, new_status="pending_review")

    if payload_dict.get("score_status") == "insufficient_inputs":
        repo.append_audit_event(
            actor=actor,
            action="score_coverage_gated",
            entity="application",
            entity_id=app.application_id,
            request_id=request_id,
            payload={
                "score_id": score_rec.score_id,
                "score_status": "insufficient_inputs",
                "reason": "insufficient_model_inputs",
                "input_coverage": payload_dict.get("input_coverage"),
                "supplied_inputs_count": payload_dict.get("supplied_inputs_count"),
                "total_model_features": payload_dict.get("total_model_features"),
                "raw_probability_audit": raw_score_state.get("raw_probability"),
                "calibrated_probability_audit": raw_score_state.get("calibrated_probability"),
                "risk_shown": False,
            },
            ts=svc.now_dt(),
        )

    trace_items = [t for t in (graph_result.get("trace") or []) if isinstance(t, dict)]
    node_timings = {
        str(t.get("node")): float(t["duration_ms"])
        for t in trace_items
        if t.get("node") and t.get("duration_ms") is not None
    }
    total_duration_ms = round(sum(node_timings.values()), 2)
    if total_duration_ms > 0.0 and getattr(svc, "latency_metrics", None) is not None:
        svc.latency_metrics.record_score_duration(total_duration_ms)

    cal_prob = payload_dict.get("calibrated_probability")
    zone_str = str(payload_dict.get("zone") or "")
    if cal_prob is not None and zone_str in ("low", "medium", "high"):
        drift_inputs = extract_monitored_drift_inputs(
            model_inputs=app.model_inputs,
            requested_loan_amount=app.requested_loan_amount,
            declared_monthly_income=app.declared_monthly_income,
            verified_net_salary=payload_dict.get("verified_net_salary"),
            loan_term_months=app.loan_term_months,
            employment_years=app.employment_years,
        )
        repo.save_drift_observation(
            DriftObservationRecord(
                observation_id=f"DRF-{uuid.uuid4().hex[:12].upper()}",
                application_id=app.application_id,
                score_result_id=score_rec.score_id,
                created_at=payload_dict["scored_at"],
                calibrated_probability=float(cal_prob),
                zone=zone_str,
                inputs=drift_inputs,
            )
        )

    repo.append_audit_event(
        actor=actor,
        action="score_run",
        entity="application",
        entity_id=app.application_id,
        request_id=request_id,
        payload={
            "score_id": score_rec.score_id,
            "document_version": doc.version,
            "model_sha256": svc.model_hash,
            "policy_version": svc.policy_version,
            "calibrated_probability": payload_dict.get("calibrated_probability"),
            "zone": payload_dict.get("zone"),
            "flags": [f["flag"] for f in (payload_dict.get("flags") or [])],
            "recommendation": payload_dict.get("recommendation"),
            "requires_second_review": payload_dict.get("requires_second_review"),
            "duration_ms": total_duration_ms,
            "node_timings": node_timings,
        },
        ts=svc.now_dt(),
    )
    return payload_dict


def _record_scoring_failure(
    repo: Repository,
    svc: AppServices,
    *,
    application_id: str,
    restore_status: str,
    actor: str,
    request_id: str,
    error_code: str,
) -> None:
    repo.release_scoring_claim(application_id, restore_status, now=svc.now_dt())
    repo.append_audit_event(
        actor=actor,
        action="score_failed",
        entity="application",
        entity_id=application_id,
        request_id=request_id,
        payload={"code": error_code},
        ts=svc.now_dt(),
    )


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

        async def _stale_reaper_loop() -> None:
            interval = min(60.0, max(1.0, cfg.score_stale_minutes * 30.0))
            while True:
                await asyncio.sleep(interval)
                with suppress(Exception):
                    recover_stale_claims(app_services)

        def _run_retention_purge() -> None:
            if cfg.document_retention_days <= 0:
                return
            now_dt = app_services.now_dt()
            cutoff = now_dt - timedelta(days=cfg.document_retention_days)
            purged_items = app_services.repo.purge_expired_documents(older_than=cutoff, now=now_dt)
            purged = len(purged_items)
            if purged > 0:
                app_services.repo.append_audit_event(
                    actor="system",
                    action="documents_retention_purged",
                    entity="system",
                    entity_id="retention_sweeper",
                    request_id="startup-retention",
                    payload={
                        "purged_count": purged,
                        "retention_days": cfg.document_retention_days,
                        "cutoff_at": cutoff.isoformat(),
                    },
                    ts=now_dt,
                )

        async def _retention_sweeper_loop() -> None:
            while True:
                await asyncio.sleep(86400.0)
                with suppress(Exception):
                    _run_retention_purge()

        with suppress(Exception):
            _run_retention_purge()

        reaper_task = asyncio.create_task(_stale_reaper_loop())
        retention_task = asyncio.create_task(_retention_sweeper_loop())
        try:
            yield
        finally:
            reaper_task.cancel()
            retention_task.cancel()
            with suppress(asyncio.CancelledError):
                await reaper_task
            with suppress(asyncio.CancelledError):
                await retention_task
            pending_bg = list(app_services.background_tasks)
            for t in pending_bg:
                if not t.done():
                    t.cancel()
            for t in pending_bg:
                with suppress(asyncio.CancelledError, Exception):
                    await t
            app_services.close()

    docs_url = "/docs" if cfg.docs_enabled else None
    redoc_url = "/redoc" if cfg.docs_enabled else None
    openapi_url = "/openapi.json" if cfg.docs_enabled else None

    app_instance = FastAPI(
        title="LendSense Underwriting API (Day 20)",
        version=API_VERSION,
        description=OPENAPI_DESCRIPTION,
        docs_url=docs_url,
        redoc_url=redoc_url,
        openapi_url=openapi_url,
        lifespan=lifespan,
        responses={
            401: {"model": ErrorResponse},
            403: {"model": ErrorResponse},
            404: {"model": ErrorResponse},
            409: {"model": ErrorResponse},
            413: {"model": ErrorResponse},
            415: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            429: {"model": ErrorResponse},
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
        expose_headers=["X-Request-ID", "X-Cache", "Retry-After"],
    )
    app_instance.add_middleware(
        RequestIDLoggingMiddleware,
        require_gateway_key=cfg.require_gateway_key,
        api_gateway_key=cfg.api_gateway_key,
    )
    register_exception_handlers(app_instance)

    # ------------------------------------------------------------------
    # System (public minimal /health)
    # ------------------------------------------------------------------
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

    @app_instance.get("/config", response_model=PublicConfigResponse, tags=["System"])
    async def public_config(svc: AppServices = Depends(get_services)) -> PublicConfigResponse:
        return PublicConfigResponse(
            deployment_mode=svc.settings.deployment_mode,
            demo_mode=svc.settings.demo_mode,
            samples_enabled=svc.settings.samples_enabled,
            max_upload_bytes=svc.settings.max_upload_bytes,
            max_pdf_pages=svc.settings.max_pdf_pages,
            min_pdf_text_chars=svc.settings.min_pdf_text_chars,
            password_policy=PasswordPolicyResponse(
                min_length=svc.settings.password_min_length,
                max_length=svc.settings.password_max_length,
                require_uppercase=svc.settings.password_require_uppercase,
                require_special=svc.settings.password_require_special,
                denylist_enabled=svc.settings.password_denylist_enabled,
                special_chars=PASSWORD_SPECIAL_CHARS,
            ),
            product_name="LendSense",
            product_version="0.21.0",
            visibility_scope=svc.settings.visibility_scope,
            min_input_coverage=svc.settings.min_input_coverage,
            document_retention_days=svc.settings.document_retention_days,
            demo_hint=(
                "Demo mode active: use your assigned demo officer email."
                if (svc.settings.demo_mode and svc.settings.demo_login_hint)
                else None
            ),
        )

    # ------------------------------------------------------------------
    # Authentication (/auth/login, /auth/me, /auth/logout)
    # ------------------------------------------------------------------
    @app_instance.post("/auth/login", response_model=LoginResponse, tags=["Auth"])
    async def auth_login(
        request: Request,
        payload: LoginRequest,
        svc: AppServices = Depends(get_services),
        repo: Repository = Depends(get_repository),
    ) -> LoginResponse:
        client_ip = extract_client_ip(
            request,
            trust_proxy=svc.settings.trust_proxy,
            gateway_verified=bool(getattr(request.state, "gateway_verified", False)),
        )
        ip_hmac = hash_client_ip(client_ip, svc.settings.jwt_secret)
        req_id = get_current_request_id()
        now_dt = svc.now_dt()

        # Per-IP unauthenticated & login rate limits
        unauth_rl = svc.rate_limiter.check_and_hit(
            f"unauth:{client_ip}",
            limit=svc.settings.rate_limit_unauth_per_min,
            window_seconds=60.0,
        )
        if not unauth_rl.allowed:
            repo.append_audit_event(
                actor="anonymous",
                action="rate_limit_hit",
                entity="rate_limit",
                entity_id="unauth",
                request_id=req_id,
                payload={"bucket": "unauth", "ip_hmac": ip_hmac},
                ts=now_dt,
            )
            raise RateLimitError("Rate limit exceeded.", retry_after=unauth_rl.retry_after_seconds)

        login_rl = svc.rate_limiter.check_and_hit(
            f"login:{client_ip}",
            limit=svc.settings.rate_limit_login_per_min,
            window_seconds=60.0,
        )
        if not login_rl.allowed:
            repo.append_audit_event(
                actor="anonymous",
                action="rate_limit_hit",
                entity="rate_limit",
                entity_id="login",
                request_id=req_id,
                payload={"bucket": "login", "ip_hmac": ip_hmac},
                ts=now_dt,
            )
            raise RateLimitError(
                "Too many login attempts from this address. Try again later.",
                retry_after=login_rl.retry_after_seconds,
            )

        email_hmac = hash_pii_identifier(
            payload.email,
            audit_pii_key=svc.settings.audit_pii_key,
            jwt_secret=svc.settings.jwt_secret,
        )
        email_rl = svc.rate_limiter.check_and_hit(
            f"login_email:{payload.email}",
            limit=svc.settings.rate_limit_login_per_min,
            window_seconds=60.0,
        )
        if not email_rl.allowed:
            repo.append_audit_event(
                actor="anonymous",
                action="rate_limit_hit",
                entity="rate_limit",
                entity_id="login_email",
                request_id=req_id,
                payload={"bucket": "login_email", "email_hmac": email_hmac, "ip_hmac": ip_hmac},
                ts=now_dt,
            )
            raise RateLimitError(
                "Too many login attempts for this account. Try again later.",
                retry_after=email_rl.retry_after_seconds,
            )

        officer = repo.get_officer_by_email(payload.email)
        if officer is None:
            dummy_password_verify(payload.password)
            repo.append_audit_event(
                actor="anonymous",
                action="login_failed",
                entity="auth",
                entity_id="unknown",
                request_id=req_id,
                payload={"reason": "invalid_credentials", "email_hmac": email_hmac, "ip_hmac": ip_hmac},
                ts=now_dt,
            )
            raise UnauthorizedError("Invalid email or password.", reason="invalid_credentials")

        locked_until_dt = _as_utc_dt(officer.locked_until)
        if locked_until_dt is not None and locked_until_dt > now_dt:
            dummy_password_verify(payload.password)
            retry_sec = max(1, math.ceil((locked_until_dt - now_dt).total_seconds()))
            repo.append_audit_event(
                actor=officer.id,
                action="login_blocked_locked",
                entity="officer",
                entity_id=officer.id,
                request_id=req_id,
                payload={"email_hmac": email_hmac, "ip_hmac": ip_hmac, "retry_after_seconds": retry_sec},
                ts=now_dt,
            )
            raise RateLimitError(
                "Too many failed login attempts. Try again later.",
                retry_after=retry_sec,
            )

        if not officer.active or officer.status != "active":
            dummy_password_verify(payload.password)
            repo.append_audit_event(
                actor=officer.id,
                action="login_failed",
                entity="officer",
                entity_id=officer.id,
                request_id=req_id,
                payload={"reason": "inactive_account", "email_hmac": email_hmac, "ip_hmac": ip_hmac},
                ts=now_dt,
            )
            raise UnauthorizedError("Invalid email or password.", reason="invalid_credentials")

        if not verify_password(payload.password, officer.password_hash):
            updated = repo.record_failed_login(
                officer.email,
                now=now_dt,
                max_failures=svc.settings.account_lockout_max_failures,
                lock_minutes=svc.settings.account_lockout_minutes,
            )
            fail_count = updated.failed_login_count if updated else 1
            repo.append_audit_event(
                actor=officer.id,
                action="login_failed",
                entity="officer",
                entity_id=officer.id,
                request_id=req_id,
                payload={
                    "reason": "invalid_credentials",
                    "failed_login_count": fail_count,
                    "email_hmac": email_hmac,
                    "ip_hmac": ip_hmac,
                },
                ts=now_dt,
            )
            if updated is not None and updated.locked_until is not None:
                new_lock_dt = _as_utc_dt(updated.locked_until)
                if new_lock_dt is not None and new_lock_dt > now_dt:
                    repo.append_audit_event(
                        actor=officer.id,
                        action="account_locked",
                        entity="officer",
                        entity_id=officer.id,
                        request_id=req_id,
                        payload={
                            "lock_minutes": svc.settings.account_lockout_minutes,
                            "email_hmac": email_hmac,
                            "ip_hmac": ip_hmac,
                        },
                        ts=now_dt,
                    )
            raise UnauthorizedError("Invalid email or password.", reason="invalid_credentials")

        repo.record_successful_login(officer.id, now=now_dt)
        repo.record_officer_login(officer.id, logged_in_at=now_dt.isoformat())
        token, jti, expires_in, _exp_dt = create_access_token(
            subject=officer.id,
            role=officer.role,
            secret=svc.settings.jwt_secret,
            ttl_minutes=svc.settings.jwt_ttl_minutes,
            clock=svc.clock,
        )
        repo.append_audit_event(
            actor=officer.id,
            action="login_success",
            entity="officer",
            entity_id=officer.id,
            request_id=req_id,
            payload={"role": officer.role, "jti": jti, "email_hmac": email_hmac, "ip_hmac": ip_hmac},
            ts=now_dt,
        )
        return LoginResponse(
            access_token=token,
            token_type="Bearer",
            expires_in=expires_in,
            officer_id=officer.id,
            email=officer.email,
            full_name=officer.full_name,
            role=officer.role,  # type: ignore[arg-type]
            must_change_password=officer.must_change_password,
        )

    @app_instance.get("/auth/password-policy", response_model=PasswordPolicyResponse, tags=["Auth"])
    async def auth_password_policy(
        svc: AppServices = Depends(get_services),
    ) -> PasswordPolicyResponse:
        return PasswordPolicyResponse(
            min_length=svc.settings.password_min_length,
            max_length=svc.settings.password_max_length,
            require_uppercase=svc.settings.password_require_uppercase,
            require_special=svc.settings.password_require_special,
            denylist_enabled=svc.settings.password_denylist_enabled,
            special_chars=PASSWORD_SPECIAL_CHARS,
        )

    def _policy_cfg(svc: AppServices) -> PasswordPolicyConfig:
        return PasswordPolicyConfig(
            min_length=svc.settings.password_min_length,
            max_length=svc.settings.password_max_length,
            require_uppercase=svc.settings.password_require_uppercase,
            require_special=svc.settings.password_require_special,
            denylist_enabled=svc.settings.password_denylist_enabled,
        )

    @app_instance.post("/auth/accept-invite", response_model=MessageResponse, tags=["Auth"])
    async def auth_accept_invite(
        request: Request,
        payload: AcceptInviteRequest,
        svc: AppServices = Depends(get_services),
        repo: Repository = Depends(get_repository),
    ) -> MessageResponse:
        client_ip = extract_client_ip(
            request,
            trust_proxy=svc.settings.trust_proxy,
            gateway_verified=bool(getattr(request.state, "gateway_verified", False)),
        )
        unauth_rl = svc.rate_limiter.check_and_hit(
            f"unauth:{client_ip}",
            limit=svc.settings.rate_limit_unauth_per_min,
            window_seconds=60.0,
        )
        if not unauth_rl.allowed:
            raise RateLimitError("Rate limit exceeded.", retry_after=unauth_rl.retry_after_seconds)

        policy_cfg = _policy_cfg(svc)
        try:
            validate_password_policy(payload.new_password, policy=policy_cfg)
        except PasswordPolicyViolation as exc:
            raise APIError(exc.message, status_code=422, code=exc.code) from None

        now_dt = svc.now_dt()
        tok = repo.consume_user_token(
            token_hash=hash_user_token(payload.token),
            purpose="invite",
            now_iso=now_dt.isoformat(),
        )
        if tok is None:
            raise ValidationAPIError("Invite link is invalid or has expired.")
        officer = repo.get_officer_by_id(tok.officer_id)
        if officer is None or officer.status == "disabled":
            raise ValidationAPIError("Invite link is invalid or has expired.")

        pw_hash = hash_password(payload.new_password, policy=policy_cfg)
        repo.update_officer_password(
            officer.email,
            pw_hash,
            clear_must_change=True,
            changed_at=now_dt,
        )
        repo.update_officer_status(officer.id, status="active", active=True)
        repo.append_audit_event(
            actor=officer.id,
            action="invite_accepted",
            entity="officer",
            entity_id=officer.id,
            request_id=get_current_request_id(),
            payload={"status": "active"},
            ts=now_dt,
        )
        return MessageResponse(message="Account activated. You can now sign in.")

    @app_instance.post("/auth/forgot-password", response_model=MessageResponse, tags=["Auth"])
    async def auth_forgot_password(
        request: Request,
        payload: ForgotPasswordRequest,
        svc: AppServices = Depends(get_services),
        repo: Repository = Depends(get_repository),
    ) -> MessageResponse:
        client_ip = extract_client_ip(
            request,
            trust_proxy=svc.settings.trust_proxy,
            gateway_verified=bool(getattr(request.state, "gateway_verified", False)),
        )
        ip_hmac = hash_client_ip(client_ip, svc.settings.jwt_secret)
        email_hmac = hash_pii_identifier(
            payload.email,
            audit_pii_key=svc.settings.audit_pii_key,
            jwt_secret=svc.settings.jwt_secret,
        )
        now_dt = svc.now_dt()
        req_id = get_current_request_id()

        ip_rl = svc.rate_limiter.check_and_hit(
            f"forgot_ip:{client_ip}",
            limit=svc.settings.rate_limit_forgot_password_per_min,
            window_seconds=60.0,
        )
        email_rl = svc.rate_limiter.check_and_hit(
            f"forgot_email:{email_hmac}",
            limit=svc.settings.rate_limit_forgot_password_per_min,
            window_seconds=60.0,
        )
        if not ip_rl.allowed or not email_rl.allowed:
            retry_after = max(ip_rl.retry_after_seconds, email_rl.retry_after_seconds)
            repo.append_audit_event(
                actor="anonymous",
                action="rate_limit_hit",
                entity="rate_limit",
                entity_id="forgot_password",
                request_id=req_id,
                payload={"bucket": "forgot_password", "email_hmac": email_hmac, "ip_hmac": ip_hmac},
                ts=now_dt,
            )
            raise RateLimitError("Too many password reset requests.", retry_after=retry_after)

        officer = repo.get_officer_by_email(payload.email)
        if officer is not None and officer.active and officer.status == "active":
            raw_tok, tok_hash = generate_user_token()
            exp_dt = now_dt + timedelta(minutes=svc.settings.reset_ttl_minutes)
            repo.create_user_token(
                UserTokenRecord(
                    id=f"TOK-{uuid.uuid4().hex[:12].upper()}",
                    officer_id=officer.id,
                    purpose="reset",
                    token_hash=tok_hash,
                    expires_at=exp_dt.isoformat(),
                    created_at=now_dt.isoformat(),
                    created_by="self_reset",
                )
            )
            link = build_action_link(svc.settings.web_base_url, "/reset-password", raw_tok)
            svc.email_sender.send_password_reset(
                to_email=officer.email,
                full_name=officer.full_name,
                link=link,
                expires_minutes=svc.settings.reset_ttl_minutes,
            )
            repo.append_audit_event(
                actor=officer.id,
                action="password_reset_requested",
                entity="officer",
                entity_id=officer.id,
                request_id=req_id,
                payload={"email_hmac": email_hmac, "ip_hmac": ip_hmac, "sent": True},
                ts=now_dt,
            )
        else:
            # Constant-work timing padding for unknown/inactive/invited emails
            dummy_password_verify("timing-pad-forgot-password")
            repo.append_audit_event(
                actor="anonymous",
                action="password_reset_requested",
                entity="officer",
                entity_id="unknown",
                request_id=req_id,
                payload={"email_hmac": email_hmac, "ip_hmac": ip_hmac, "sent": False},
                ts=now_dt,
            )

        return MessageResponse(
            message="If an active account matches that email, a password reset link has been sent."
        )

    @app_instance.post("/auth/reset-password", response_model=MessageResponse, tags=["Auth"])
    async def auth_reset_password(
        request: Request,
        payload: ResetPasswordRequest,
        svc: AppServices = Depends(get_services),
        repo: Repository = Depends(get_repository),
    ) -> MessageResponse:
        client_ip = extract_client_ip(
            request,
            trust_proxy=svc.settings.trust_proxy,
            gateway_verified=bool(getattr(request.state, "gateway_verified", False)),
        )
        unauth_rl = svc.rate_limiter.check_and_hit(
            f"unauth:{client_ip}",
            limit=svc.settings.rate_limit_unauth_per_min,
            window_seconds=60.0,
        )
        if not unauth_rl.allowed:
            raise RateLimitError("Rate limit exceeded.", retry_after=unauth_rl.retry_after_seconds)

        policy_cfg = _policy_cfg(svc)
        try:
            validate_password_policy(payload.new_password, policy=policy_cfg)
        except PasswordPolicyViolation as exc:
            raise APIError(exc.message, status_code=422, code=exc.code) from None

        now_dt = svc.now_dt()
        tok = repo.consume_user_token(
            token_hash=hash_user_token(payload.token),
            purpose="reset",
            now_iso=now_dt.isoformat(),
        )
        if tok is None:
            raise ValidationAPIError("Reset link is invalid or has expired.")
        officer = repo.get_officer_by_id(tok.officer_id)
        if officer is None or not officer.active or officer.status != "active":
            raise ValidationAPIError("Reset link is invalid or has expired.")

        pw_hash = hash_password(payload.new_password, policy=policy_cfg)
        repo.update_officer_password(
            officer.email,
            pw_hash,
            clear_must_change=True,
            changed_at=now_dt,
        )
        repo.append_audit_event(
            actor=officer.id,
            action="password_reset_completed",
            entity="officer",
            entity_id=officer.id,
            request_id=get_current_request_id(),
            payload={"sessions_revoked": True},
            ts=now_dt,
        )
        return MessageResponse(message="Password has been reset. Please sign in with your new password.")

    @app_instance.get("/auth/me", response_model=OfficerProfile, tags=["Auth"])
    async def auth_me(
        current: AuthenticatedOfficer = Depends(get_current_officer),
        repo: Repository = Depends(get_repository),
    ) -> OfficerProfile:
        rec = repo.get_officer_by_id(current.officer_id)
        if rec is None:
            raise UnauthorizedError("Officer not found.", reason="inactive_officer")
        return OfficerProfile(
            officer_id=rec.id,
            email=rec.email,
            full_name=rec.full_name,
            role=rec.role,  # type: ignore[arg-type]
            active=rec.active,
            must_change_password=rec.must_change_password,
            last_login_at=rec.last_login_at,
            password_changed_at=rec.password_changed_at,
        )

    @app_instance.post("/auth/change-password", response_model=ChangePasswordResponse, tags=["Auth"])
    async def auth_change_password(
        payload: ChangePasswordRequest,
        current: AuthenticatedOfficer = Depends(get_current_officer),
        svc: AppServices = Depends(get_services),
        repo: Repository = Depends(get_repository),
    ) -> ChangePasswordResponse:
        rec = repo.get_officer_by_id(current.officer_id)
        if rec is None or not rec.active:
            raise UnauthorizedError("Officer not found.", reason="inactive_officer")
        if not verify_password(payload.current_password, rec.password_hash):
            raise UnauthorizedError("Current password is incorrect.", reason="invalid_current_password")

        policy = PasswordPolicyConfig(
            min_length=svc.settings.password_min_length,
            max_length=svc.settings.password_max_length,
            require_uppercase=svc.settings.password_require_uppercase,
            require_special=svc.settings.password_require_special,
            denylist_enabled=svc.settings.password_denylist_enabled,
        )
        try:
            new_hash = hash_password(payload.new_password, policy=policy)
        except PasswordPolicyViolation as exc:
            raise APIError(exc.message, status_code=422, code=exc.code) from None

        now_dt = svc.now_dt()
        updated = repo.update_officer_password(
            rec.email,
            new_hash,
            clear_must_change=True,
            changed_at=now_dt,
        )
        exp_dt = datetime.fromtimestamp(float(current.exp), tz=timezone.utc)
        repo.revoke_token(jti=current.jti, officer_id=current.officer_id, expires_at=exp_dt)
        svc.revocation_cache.mark_revoked(current.jti, float(current.exp))
        email_hmac = hash_pii_identifier(
            updated.email,
            audit_pii_key=svc.settings.audit_pii_key,
            jwt_secret=svc.settings.jwt_secret,
        )
        repo.append_audit_event(
            actor=current.officer_id,
            action="password_changed",
            entity="officer",
            entity_id=current.officer_id,
            request_id=get_current_request_id(),
            payload={"email_hmac": email_hmac, "revoked_jti": current.jti},
            ts=now_dt,
        )
        return ChangePasswordResponse(
            changed=True,
            revoked=True,
            password_changed_at=updated.password_changed_at or now_dt.isoformat(),
        )

    @app_instance.post("/auth/logout", response_model=LogoutResponse, tags=["Auth"])
    async def auth_logout(
        current: AuthenticatedOfficer = Depends(get_current_officer),
        svc: AppServices = Depends(get_services),
        repo: Repository = Depends(get_repository),
    ) -> LogoutResponse:
        exp_dt = datetime.fromtimestamp(float(current.exp), tz=timezone.utc)
        repo.revoke_token(jti=current.jti, officer_id=current.officer_id, expires_at=exp_dt)
        svc.revocation_cache.mark_revoked(current.jti, float(current.exp))
        repo.append_audit_event(
            actor=current.officer_id,
            action="logout",
            entity="officer",
            entity_id=current.officer_id,
            request_id=get_current_request_id(),
            payload={"jti": current.jti},
            ts=svc.now_dt(),
        )
        return LogoutResponse(revoked=True, jti=current.jti)

    # ------------------------------------------------------------------
    # Underwriting Applications (officer / senior_officer)
    # ------------------------------------------------------------------
    @app_instance.post(
        "/applications",
        response_model=ApplicationDetail,
        status_code=201,
        tags=["Applications"],
    )
    async def create_application(
        payload: ApplicationCreate,
        current: AuthenticatedOfficer = Depends(require_underwriter),
        svc: AppServices = Depends(get_services),
        repo: Repository = Depends(get_repository),
    ) -> ApplicationDetail:
        now_dt = svc.now_dt()
        now = now_dt.isoformat()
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
            created_by=current.officer_id,
            created_at=now,
            updated_at=now,
        )
        created = repo.create_application(record)
        repo.append_audit_event(
            actor=current.officer_id,
            action="application_created",
            entity="application",
            entity_id=created.application_id,
            request_id=get_current_request_id(),
            payload={
                "status": created.status,
                "requested_loan_amount": created.requested_loan_amount,
                "loan_term_months": created.loan_term_months,
            },
            ts=now_dt,
        )
        return ApplicationDetail(
            **_app_to_summary(created).model_dump(),
            model_inputs=dict(created.model_inputs),
            latest_document=None,
            latest_score=None,
            latest_decision=None,
        )

    def _authorize_app_access(
        app_rec: ApplicationRecord,
        current: AuthenticatedOfficer,
        settings: Settings,
    ) -> None:
        if current.role == "admin":
            raise NotFoundError(f"Application {app_rec.application_id!r} not found.")
        if settings.visibility_scope == "own_and_assigned" and current.role == "officer":
            if app_rec.created_by != current.officer_id and app_rec.assigned_to != current.officer_id:
                raise NotFoundError(f"Application {app_rec.application_id!r} not found.")

    @app_instance.get(
        "/applications",
        response_model=ApplicationListResponse,
        tags=["Applications"],
    )
    async def list_applications(
        status: ApplicationStatus | None = Query(default=None),
        my_queue: bool = Query(default=False),
        q: str | None = Query(default=None, max_length=100),
        zone: Literal["low", "medium", "high", "unavailable"] | None = Query(default=None),
        sort: Literal["updated", "amount"] = Query(default="updated"),
        limit: int = Query(default=20, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
        current: AuthenticatedOfficer = Depends(require_underwriter),
        svc: AppServices = Depends(get_services),
        repo: Repository = Depends(get_repository),
    ) -> ApplicationListResponse:
        visible_to = (
            current.officer_id
            if (svc.settings.visibility_scope == "own_and_assigned" and current.role == "officer")
            else None
        )
        queue_statuses: tuple[str, ...] | None = None
        if my_queue:
            queue_statuses = (
                ("awaiting_second_review", "escalated")
                if current.role == "senior_officer"
                else ("pending_review",)
            )
        rows, total = repo.list_applications_enriched(
            status=status,
            statuses=queue_statuses,
            q=q,
            zone=zone,
            sort=sort,
            limit=limit,
            offset=offset,
            visible_to_officer_id=visible_to,
        )
        return ApplicationListResponse(
            items=[
                _app_to_summary(
                    row.record,
                    latest_document_version=row.latest_document_version,
                    latest_zone=row.latest_zone,
                    latest_recommendation=row.latest_recommendation,
                    requires_second_review=row.requires_second_review,
                )
                for row in rows
            ],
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
        current: AuthenticatedOfficer = Depends(require_underwriter),
        svc: AppServices = Depends(get_services),
        repo: Repository = Depends(get_repository),
    ) -> ApplicationDetail:
        app_rec = repo.get_application(application_id)
        if app_rec is None:
            raise NotFoundError(f"Application {application_id!r} not found.")
        _authorize_app_access(app_rec, current, svc.settings)
        doc = repo.get_latest_document(application_id)
        score_rec = repo.get_score_result(application_id)
        dec_rec = repo.get_latest_decision(application_id)
        last_score_error = repo.get_last_score_error(application_id)
        latest_score_obj = ScoreResult(**score_rec.payload) if score_rec else None
        summary = _app_to_summary(
            app_rec,
            latest_document_version=doc.version if doc else None,
            latest_zone=latest_score_obj.zone if latest_score_obj else None,
            latest_recommendation=latest_score_obj.recommendation if latest_score_obj else None,
            requires_second_review=latest_score_obj.requires_second_review if latest_score_obj else None,
        )
        return ApplicationDetail(
            **summary.model_dump(),
            model_inputs=dict(app_rec.model_inputs),
            latest_document=_doc_to_schema(doc),
            latest_score=latest_score_obj,
            latest_decision=_decision_to_schema(dec_rec),
            last_score_error=last_score_error,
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
        current: AuthenticatedOfficer = Depends(require_underwriter),
        svc: AppServices = Depends(get_services),
        repo: Repository = Depends(get_repository),
    ) -> DocumentMetadata:
        rl = svc.rate_limiter.check_and_hit(
            f"upload:{current.officer_id}",
            limit=svc.settings.rate_limit_upload_per_min,
            window_seconds=60.0,
        )
        if not rl.allowed:
            repo.append_audit_event(
                actor=current.officer_id,
                action="rate_limit_hit",
                entity="rate_limit",
                entity_id=current.officer_id,
                request_id=get_current_request_id(),
                payload={"bucket": "upload", "application_id": application_id, "limit": rl.limit},
                ts=svc.now_dt(),
            )
            raise RateLimitError(
                "Document upload rate limit exceeded.",
                retry_after=rl.retry_after_seconds,
            )

        app_rec = repo.get_application(application_id)
        if app_rec is None:
            raise NotFoundError(f"Application {application_id!r} not found.")
        _authorize_app_access(app_rec, current, svc.settings)
        if app_rec.status not in ("received", "document_uploaded", "pending_review", "documents_requested"):
            raise InvalidStateError(
                f"Cannot upload document while application is in status {app_rec.status!r}.",
                details={
                    "current_status": app_rec.status,
                    "attempted_status": "document_uploaded",
                },
            )

        raw_bytes = await _read_upload_bounded(file, svc.settings.max_upload_bytes)
        doc_rec = _validate_pdf_bytes(
            raw_bytes,
            filename=file.filename,
            content_type=file.content_type,
            application_id=application_id,
            uploaded_by=current.officer_id,
            settings=svc.settings,
        )
        scan_res = svc.document_scanner.scan(raw_bytes, upload_dir=svc.settings.upload_dir)
        if not scan_res.clean:
            raise DocumentScanRejectedError(
                "Uploaded PDF failed security scanning.",
                details={"reason": scan_res.reason or "rejected"},
            )

        existing_docs = repo.list_documents(application_id)
        for existing in existing_docs:
            if existing.sha256 == doc_rec.sha256:
                meta = _doc_to_schema(existing)
                assert meta is not None
                return meta

        if len(existing_docs) >= svc.settings.max_documents_per_app:
            raise DocumentQuotaExceededError(
                f"Application has reached the maximum of {svc.settings.max_documents_per_app} document versions."
            )
        total_bytes = sum(d.size_bytes for d in existing_docs) + doc_rec.size_bytes
        if total_bytes > svc.settings.max_app_storage_bytes:
            raise DocumentQuotaExceededError(
                f"Application storage quota ({svc.settings.max_app_storage_bytes} bytes) exceeded."
            )

        if svc.keyring.enabled:
            enc = svc.keyring.encrypt(doc_rec.content)
            doc_rec = replace(
                doc_rec,
                content=enc.ciphertext,
                enc_key_id=enc.key_id,
                enc_nonce=enc.nonce,
                enc_tag=enc.tag,
            )

        saved = repo.add_document(application_id, doc_rec)
        repo.append_audit_event(
            actor=current.officer_id,
            action="document_uploaded",
            entity="application",
            entity_id=application_id,
            request_id=get_current_request_id(),
            payload={
                "document_id": saved.document_id,
                "version": saved.version,
                "sha256": saved.sha256,
                "size_bytes": saved.size_bytes,
                "page_count": saved.page_count,
            },
            ts=svc.now_dt(),
        )
        meta = _doc_to_schema(saved)
        assert meta is not None
        return meta

    @app_instance.get(
        "/applications/{application_id}/documents/{version}/file",
        tags=["Documents"],
        responses={200: {"content": {"application/pdf": {}}}},
    )
    async def get_document_file(
        application_id: str,
        version: int,
        current: AuthenticatedOfficer = Depends(require_underwriter),
        svc: AppServices = Depends(get_services),
        repo: Repository = Depends(get_repository),
    ) -> StreamingResponse:
        app_rec = repo.get_application(application_id)
        if app_rec is None:
            raise NotFoundError(f"Application {application_id!r} not found.")
        _authorize_app_access(app_rec, current, svc.settings)

        doc = repo.get_document_by_version(application_id, version)
        if doc is None:
            raise NotFoundError(f"Document version {version} for {application_id!r} not found.")
        if doc.content_purged_at is not None:
            raise InvalidStateError(
                "Document bytes have been purged per retention policy.",
                details={"reason": "document_content_purged"},
            )

        plaintext = svc.keyring.decrypt(
            doc.content,
            key_id=doc.enc_key_id,
            nonce=doc.enc_nonce,
            tag=doc.enc_tag,
        )
        repo.append_audit_event(
            actor=current.officer_id,
            action="document_viewed",
            entity="application",
            entity_id=application_id,
            request_id=get_current_request_id(),
            payload={
                "document_id": doc.document_id,
                "version": doc.version,
                "sha256": doc.sha256,
            },
            ts=svc.now_dt(),
        )
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", doc.original_filename or f"slip_v{doc.version}.pdf")
        if not safe_name.lower().endswith(".pdf"):
            safe_name = f"{safe_name}.pdf"
        return StreamingResponse(
            io.BytesIO(plaintext),
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'inline; filename="{safe_name}"',
                "X-Content-Type-Options": "nosniff",
                "Content-Security-Policy": "sandbox",
                "Cache-Control": "no-store",
            },
        )

    @app_instance.post(
        "/applications/{application_id}/score",
        response_model=ScoreResult | ScoreAcceptedResponse,
        responses={
            200: {"model": ScoreResult},
            202: {"model": ScoreAcceptedResponse},
        },
        tags=["Scoring"],
    )
    async def score_application(
        application_id: str,
        response: Response,
        force: bool = Query(default=False),
        wait: bool = Query(default=True),
        current: AuthenticatedOfficer = Depends(require_underwriter),
        svc: AppServices = Depends(get_services),
        repo: Repository = Depends(get_repository),
    ) -> ScoreResult | JSONResponse:
        rl = svc.rate_limiter.check_and_hit(
            f"score:{current.officer_id}",
            limit=svc.settings.rate_limit_score_per_min,
            window_seconds=60.0,
        )
        req_id = get_current_request_id()
        if not rl.allowed:
            repo.append_audit_event(
                actor=current.officer_id,
                action="rate_limit_hit",
                entity="rate_limit",
                entity_id=current.officer_id,
                request_id=req_id,
                payload={"bucket": "score", "application_id": application_id, "limit": rl.limit},
                ts=svc.now_dt(),
            )
            raise RateLimitError(
                "Scoring rate limit exceeded.",
                retry_after=rl.retry_after_seconds,
            )

        if not (svc.model_loaded and svc.artifacts_verified):
            raise ServiceUnavailableError(
                "Scoring service unavailable because model artifacts are missing or unverified."
            )

        app_rec = repo.get_application(application_id)
        if app_rec is None:
            raise NotFoundError(f"Application {application_id!r} not found.")
        _authorize_app_access(app_rec, current, svc.settings)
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
            application_id,
            allow_rescore=force,
            now=svc.now_dt(),
            daily_limit=svc.settings.daily_score_limit,
            actor=current.officer_id,
            request_id=req_id,
        )
        cancel_event = threading.Event()
        thread_id = application_id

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

        if not wait:
            async def _background_score_job() -> None:
                try:
                    graph_result = await asyncio.wait_for(
                        _run_under_limits(),
                        timeout=svc.settings.score_timeout_seconds,
                    )
                    _persist_score_success(
                        svc,
                        repo,
                        app=claimed_app,
                        doc=latest_doc,
                        graph_result=graph_result,
                        actor=current.officer_id,
                        request_id=req_id,
                    )
                except asyncio.TimeoutError:
                    cancel_event.set()
                    with suppress(Exception):
                        _record_scoring_failure(
                            repo,
                            svc,
                            application_id=application_id,
                            restore_status="document_uploaded",
                            actor=current.officer_id,
                            request_id=req_id,
                            error_code="scoring_timeout",
                        )
                except GeminiAuthError:
                    cancel_event.set()
                    with suppress(Exception):
                        _record_scoring_failure(
                            repo,
                            svc,
                            application_id=application_id,
                            restore_status="document_uploaded",
                            actor=current.officer_id,
                            request_id=req_id,
                            error_code="llm_auth_error",
                        )
                except asyncio.CancelledError:
                    cancel_event.set()
                    with suppress(Exception):
                        _record_scoring_failure(
                            repo,
                            svc,
                            application_id=application_id,
                            restore_status="document_uploaded",
                            actor=current.officer_id,
                            request_id=req_id,
                            error_code="scoring_cancelled",
                        )
                    raise
                except Exception:
                    cancel_event.set()
                    with suppress(Exception):
                        _record_scoring_failure(
                            repo,
                            svc,
                            application_id=application_id,
                            restore_status="document_uploaded",
                            actor=current.officer_id,
                            request_id=req_id,
                            error_code="scoring_failed",
                        )

            bg_task = asyncio.create_task(_background_score_job())
            svc.background_tasks.add(bg_task)
            bg_task.add_done_callback(svc.background_tasks.discard)
            accepted = ScoreAcceptedResponse(application_id=application_id, status="scoring")
            return JSONResponse(status_code=202, content=accepted.model_dump())

        try:
            graph_result = await asyncio.wait_for(
                _run_under_limits(),
                timeout=svc.settings.score_timeout_seconds,
            )
        except asyncio.TimeoutError:
            cancel_event.set()
            _record_scoring_failure(
                repo,
                svc,
                application_id=application_id,
                restore_status=prev_status,
                actor=current.officer_id,
                request_id=req_id,
                error_code="scoring_timeout",
            )
            raise ScoringTimeoutError(
                f"Scoring timed out after {svc.settings.score_timeout_seconds} seconds."
            ) from None
        except GeminiAuthError:
            cancel_event.set()
            _record_scoring_failure(
                repo,
                svc,
                application_id=application_id,
                restore_status=prev_status,
                actor=current.officer_id,
                request_id=req_id,
                error_code="llm_auth_error",
            )
            raise ServiceUnavailableError(
                "External LLM authentication failed; contact the system administrator."
            ) from None
        except Exception:
            cancel_event.set()
            _record_scoring_failure(
                repo,
                svc,
                application_id=application_id,
                restore_status=prev_status,
                actor=current.officer_id,
                request_id=req_id,
                error_code="scoring_failed",
            )
            raise

        payload_dict = _persist_score_success(
            svc,
            repo,
            app=claimed_app,
            doc=latest_doc,
            graph_result=graph_result,
            actor=current.officer_id,
            request_id=req_id,
        )
        response.headers["X-Cache"] = "miss"
        return ScoreResult(**payload_dict)

    @app_instance.get(
        "/applications/{application_id}/review",
        response_model=ReviewPacket,
        tags=["Review"],
    )
    async def get_review_packet(
        application_id: str,
        current: AuthenticatedOfficer = Depends(require_underwriter),
        svc: AppServices = Depends(get_services),
        repo: Repository = Depends(get_repository),
    ) -> ReviewPacket:
        app_rec = repo.get_application(application_id)
        if app_rec is None:
            raise NotFoundError(f"Application {application_id!r} not found.")
        _authorize_app_access(app_rec, current, svc.settings)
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
            verification_checks=score_obj.verification_checks,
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
            rule_reasons=score_obj.rule_reasons,
            supporting_rules=score_obj.supporting_rules,
            memo_text=score_obj.memo_text,
            memo_source=score_obj.memo_source,
            requires_second_review=score_obj.requires_second_review,
            pending_stage=stage,
            allowed_actions=allowed_actions,
            first_review=first_review,
            validation_error=validation_error,
            advisory_notice="AI output is strictly advisory only; final lending decision rests with a human loan officer (R-1.3, R-1.4).",
            input_coverage=score_obj.input_coverage,
            supplied_inputs_count=score_obj.supplied_inputs_count,
            total_model_features=score_obj.total_model_features,
            score_status=score_obj.score_status,
        )

    @app_instance.post(
        "/applications/{application_id}/decision",
        response_model=DecisionResult,
        tags=["Review"],
    )
    async def submit_decision(
        application_id: str,
        payload: DecisionRequest,
        current: AuthenticatedOfficer = Depends(require_underwriter),
        svc: AppServices = Depends(get_services),
        repo: Repository = Depends(get_repository),
    ) -> DecisionResult:
        app_rec = repo.get_application(application_id)
        if app_rec is None:
            raise NotFoundError(f"Application {application_id!r} not found.")
        _authorize_app_access(app_rec, current, svc.settings)
        if app_rec.status not in ("pending_review", "awaiting_second_review"):
            raise InvalidStateError(
                f"Cannot record decision while application is in status {app_rec.status!r}.",
                details={
                    "current_status": app_rec.status,
                    "allowed_next_states": [],
                },
            )

        score_rec = repo.get_score_result(application_id)
        if score_rec is None:
            raise InvalidStateError(
                "No active score found for this application.",
                details={"current_status": app_rec.status},
            )

        authorize_decision_submission(
            current,
            app_status=app_rec.status,
            action=payload.action,
            score_payload=score_rec.payload,
        )

        effective_officer = current.officer_id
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

        req_id = get_current_request_id()
        now_dt = svc.now_dt()

        interrupts = res.get("__interrupt__") or []
        if interrupts:
            iv = interrupts[0].value if isinstance(interrupts[0].value, dict) else {}
            validation_err = iv.get("validation_error")
            if validation_err:
                repo.append_audit_event(
                    actor=effective_officer,
                    action="decision_refused",
                    entity="application",
                    entity_id=application_id,
                    request_id=req_id,
                    payload={
                        "stage": iv.get("stage"),
                        "attempted_action": payload.action,
                        "reason_code": "graph_validation_refused",
                        "detail": str(validation_err),
                    },
                    ts=now_dt,
                )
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
                    score_result_id=score_rec.score_id,
                    graph_thread_id=score_rec.graph_thread_id,
                    status="awaiting_second_review",
                    action=first_rev.action,
                    reason=first_rev.reason,
                    officer_id=first_rev.officer_id,
                    second_officer_id=None,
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
                repo.append_audit_event(
                    actor=effective_officer,
                    action="decision_submitted",
                    entity="application",
                    entity_id=application_id,
                    request_id=req_id,
                    payload={
                        "decision_id": saved.decision_id,
                        "stage": "human_approval",
                        "action": first_rev.action,
                        "status_after": "awaiting_second_review",
                        "requires_second_review": True,
                    },
                    ts=now_dt,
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
            score_result_id=score_rec.score_id,
            graph_thread_id=score_rec.graph_thread_id,
            status=new_status,
            action=final_action,
            reason=second_rev_obj.reason if second_rev_obj else first_rev_obj.reason,
            officer_id=first_rev_obj.officer_id,
            second_officer_id=second_rev_obj.officer_id if second_rev_obj else None,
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
        agent_audit = res.get("audit_record")
        event_action = "second_review" if second_rev_obj is not None else "decision_submitted"
        repo.append_audit_event(
            actor=effective_officer,
            action=event_action,
            entity="application",
            entity_id=application_id,
            request_id=req_id,
            payload={
                "audit_id": audit_id,
                "decision_id": saved.decision_id,
                "final_action": final_action,
                "status_after": new_status,
                "first_officer_id": first_rev_obj.officer_id,
                "second_officer_id": second_rev_obj.officer_id if second_rev_obj else None,
                "agent_audit_record": agent_audit if isinstance(agent_audit, dict) else None,
            },
            ts=now_dt,
        )
        out = _decision_to_schema(saved)
        assert out is not None
        return out

    # ------------------------------------------------------------------
    # Audit endpoints (per-application for officers; chain verify for admin)
    # ------------------------------------------------------------------
    @app_instance.get(
        "/applications/{application_id}/audit",
        response_model=ApplicationAuditResponse,
        tags=["Audit"],
    )
    async def get_application_audit(
        application_id: str,
        current: AuthenticatedOfficer = Depends(require_underwriter),
        svc: AppServices = Depends(get_services),
        repo: Repository = Depends(get_repository),
    ) -> ApplicationAuditResponse:
        app_rec = repo.get_application(application_id)
        if app_rec is None:
            raise NotFoundError(f"Application {application_id!r} not found.")
        _authorize_app_access(app_rec, current, svc.settings)
        events = repo.list_audit_events(entity="application", entity_id=application_id)
        return ApplicationAuditResponse(
            application_id=application_id,
            events=[
                AuditEventResponse(
                    seq=e.seq,
                    ts=e.ts,
                    actor=e.actor,
                    action=e.action,
                    entity=e.entity,
                    entity_id=e.entity_id,
                    request_id=e.request_id,
                    payload=e.payload,
                    prev_hash=e.prev_hash,
                    hash=e.hash,
                )
                for e in events
            ],
        )

    @app_instance.post(
        "/applications/{application_id}/assign",
        response_model=ApplicationSummary,
        tags=["Applications"],
    )
    async def assign_application_endpoint(
        application_id: str,
        payload: ApplicationAssignRequest,
        current: AuthenticatedOfficer = Depends(require_senior_officer),
        svc: AppServices = Depends(get_services),
        repo: Repository = Depends(get_repository),
    ) -> ApplicationSummary:
        if payload.assigned_to is not None:
            target = repo.get_officer_by_id(payload.assigned_to)
            if target is None or not target.active:
                raise ValidationAPIError("Target officer does not exist or is inactive.")
        updated = repo.assign_application(application_id, payload.assigned_to)
        repo.append_audit_event(
            actor=current.officer_id,
            action="application_assigned",
            entity="application",
            entity_id=application_id,
            request_id=get_current_request_id(),
            payload={"assigned_to": payload.assigned_to},
            ts=svc.now_dt(),
        )
        return _app_to_summary(updated)

    @app_instance.delete(
        "/applications/{application_id}/documents/{version}",
        response_model=DeleteResultResponse,
        tags=["Documents"],
    )
    async def delete_document_version_endpoint(
        application_id: str,
        version: int,
        payload: DeleteReasonRequest,
        current: AuthenticatedOfficer = Depends(require_senior_officer),
        svc: AppServices = Depends(get_services),
        repo: Repository = Depends(get_repository),
    ) -> DeleteResultResponse:
        deleted_doc = repo.delete_document_version(application_id, version)
        repo.append_audit_event(
            actor=current.officer_id,
            action="document_deleted",
            entity="application",
            entity_id=application_id,
            request_id=get_current_request_id(),
            payload={
                "document_id": deleted_doc.document_id,
                "version": version,
                "sha256": deleted_doc.sha256,
                "reason": payload.reason,
            },
            ts=svc.now_dt(),
        )
        return DeleteResultResponse(
            deleted=True,
            application_id=application_id,
            document_version=version,
        )

    @app_instance.delete(
        "/applications/{application_id}",
        response_model=DeleteResultResponse,
        tags=["Applications"],
    )
    async def delete_application_endpoint(
        application_id: str,
        payload: DeleteReasonRequest,
        current: AuthenticatedOfficer = Depends(require_senior_officer),
        svc: AppServices = Depends(get_services),
        repo: Repository = Depends(get_repository),
    ) -> DeleteResultResponse:
        repo.delete_application(application_id)
        repo.append_audit_event(
            actor=current.officer_id,
            action="application_deleted",
            entity="application",
            entity_id=application_id,
            request_id=get_current_request_id(),
            payload={"reason": payload.reason},
            ts=svc.now_dt(),
        )
        return DeleteResultResponse(
            deleted=True,
            application_id=application_id,
        )

    @app_instance.get(
        "/admin/audit/verify",
        response_model=AuditVerifyResponse,
        tags=["Admin"],
    )
    async def verify_audit_endpoint(
        _admin: AuthenticatedOfficer = Depends(require_admin),
        repo: Repository = Depends(get_repository),
    ) -> AuditVerifyResponse:
        events = repo.list_audit_events()
        valid, broken_seq, message = verify_audit_chain(events)
        return AuditVerifyResponse(
            valid=valid,
            total_entries=len(events),
            broken_seq=broken_seq,
            message=message,
        )

    @app_instance.get(
        "/admin/metrics",
        tags=["Admin"],
    )
    async def admin_metrics_endpoint(
        _admin: AuthenticatedOfficer = Depends(require_admin),
        svc: AppServices = Depends(get_services),
    ) -> dict[str, Any]:
        uptime = float(svc.mono_clock()) - float(svc.process_started_mono)
        return svc.latency_metrics.snapshot(uptime_seconds=uptime)

    @app_instance.get(
        "/admin/drift",
        tags=["Admin"],
    )
    async def admin_drift_endpoint(
        _admin: AuthenticatedOfficer = Depends(require_admin),
        svc: AppServices = Depends(get_services),
        repo: Repository = Depends(get_repository),
    ) -> dict[str, Any]:
        obs_rows = repo.list_drift_observations()
        observations = [
            {
                "calibrated_probability": o.calibrated_probability,
                "zone": o.zone,
                "inputs": o.inputs,
            }
            for o in obs_rows
        ]
        return compute_drift_report(
            reference=svc.drift_reference,
            observations=observations,
            min_samples=svc.settings.drift_min_samples,
            warn_threshold=PSI_WARN_THRESHOLD,
            alert_threshold=PSI_ALERT_THRESHOLD,
        )

    def _officer_to_admin_summary(o: OfficerRecord) -> AdminUserSummary:
        status_val = o.status if o.status in ("invited", "active", "disabled") else ("active" if o.active else "disabled")
        return AdminUserSummary(
            officer_id=o.id,
            email=o.email,
            full_name=o.full_name,
            role=o.role,  # type: ignore[arg-type]
            status=status_val,  # type: ignore[arg-type]
            active=o.active,
            invited_at=o.invited_at,
            last_login_at=o.last_login_at,
            created_at=o.created_at,
        )

    @app_instance.get(
        "/admin/users",
        response_model=AdminUserListResponse,
        tags=["Admin"],
    )
    async def admin_list_users(
        _admin: AuthenticatedOfficer = Depends(require_admin),
        repo: Repository = Depends(get_repository),
    ) -> AdminUserListResponse:
        officers = repo.list_officers()
        items = [_officer_to_admin_summary(o) for o in officers]
        return AdminUserListResponse(items=items, total=len(items))

    @app_instance.post(
        "/admin/users",
        response_model=AdminUserSummary,
        status_code=201,
        tags=["Admin"],
    )
    async def admin_create_user(
        payload: AdminUserCreateRequest,
        admin: AuthenticatedOfficer = Depends(require_admin),
        svc: AppServices = Depends(get_services),
        repo: Repository = Depends(get_repository),
    ) -> AdminUserSummary:
        now_dt = svc.now_dt()
        now_iso = now_dt.isoformat()
        oid = f"USR-{uuid.uuid4().hex[:8].upper()}"
        # Unguessable placeholder hash; invited accounts cannot log in until accept-invite activates them.
        placeholder_hash = _hash_password_raw(secrets.token_urlsafe(32))
        created = repo.create_officer(
            OfficerRecord(
                id=oid,
                email=payload.email,
                full_name=payload.full_name,
                password_hash=placeholder_hash,
                role=payload.role,
                active=False,
                failed_login_count=0,
                locked_until=None,
                created_at=now_iso,
                status="invited",
                invited_at=now_iso,
            )
        )
        raw_tok, tok_hash = generate_user_token()
        exp_dt = now_dt + timedelta(hours=svc.settings.invite_ttl_hours)
        repo.create_user_token(
            UserTokenRecord(
                id=f"TOK-{uuid.uuid4().hex[:12].upper()}",
                officer_id=created.id,
                purpose="invite",
                token_hash=tok_hash,
                expires_at=exp_dt.isoformat(),
                created_at=now_iso,
                created_by=admin.officer_id,
            )
        )
        link = build_action_link(svc.settings.web_base_url, "/accept-invite", raw_tok)
        svc.email_sender.send_invite(
            to_email=created.email,
            full_name=created.full_name,
            link=link,
            expires_hours=svc.settings.invite_ttl_hours,
        )
        repo.append_audit_event(
            actor=admin.officer_id,
            action="officer_invited",
            entity="officer",
            entity_id=created.id,
            request_id=get_current_request_id(),
            payload={
                "role": created.role,
                "email_hmac": hash_pii_identifier(
                    created.email,
                    audit_pii_key=svc.settings.audit_pii_key,
                    jwt_secret=svc.settings.jwt_secret,
                ),
            },
            ts=now_dt,
        )
        return _officer_to_admin_summary(created)

    @app_instance.post(
        "/admin/users/{officer_id}/resend-invite",
        response_model=AdminUserSummary,
        tags=["Admin"],
    )
    async def admin_resend_invite(
        officer_id: str,
        admin: AuthenticatedOfficer = Depends(require_admin),
        svc: AppServices = Depends(get_services),
        repo: Repository = Depends(get_repository),
    ) -> AdminUserSummary:
        target = repo.get_officer_by_id(officer_id)
        if target is None:
            raise NotFoundError(f"Officer {officer_id!r} not found.")
        if target.status != "invited":
            raise InvalidStateError("Can only resend invite for accounts in 'invited' status.")
        now_dt = svc.now_dt()
        raw_tok, tok_hash = generate_user_token()
        exp_dt = now_dt + timedelta(hours=svc.settings.invite_ttl_hours)
        repo.create_user_token(
            UserTokenRecord(
                id=f"TOK-{uuid.uuid4().hex[:12].upper()}",
                officer_id=target.id,
                purpose="invite",
                token_hash=tok_hash,
                expires_at=exp_dt.isoformat(),
                created_at=now_dt.isoformat(),
                created_by=admin.officer_id,
            )
        )
        link = build_action_link(svc.settings.web_base_url, "/accept-invite", raw_tok)
        svc.email_sender.send_invite(
            to_email=target.email,
            full_name=target.full_name,
            link=link,
            expires_hours=svc.settings.invite_ttl_hours,
        )
        repo.append_audit_event(
            actor=admin.officer_id,
            action="invite_resent",
            entity="officer",
            entity_id=target.id,
            request_id=get_current_request_id(),
            payload={"role": target.role},
            ts=now_dt,
        )
        return _officer_to_admin_summary(target)

    @app_instance.post(
        "/admin/users/{officer_id}/deactivate",
        response_model=AdminUserSummary,
        tags=["Admin"],
    )
    async def admin_deactivate_user(
        officer_id: str,
        admin: AuthenticatedOfficer = Depends(require_admin),
        svc: AppServices = Depends(get_services),
        repo: Repository = Depends(get_repository),
    ) -> AdminUserSummary:
        if officer_id == admin.officer_id:
            raise ConflictError("Administrators cannot deactivate their own account.")
        target = repo.get_officer_by_id(officer_id)
        if target is None:
            raise NotFoundError(f"Officer {officer_id!r} not found.")
        if target.role == "admin" and target.active and target.status == "active":
            active_admins = [
                o for o in repo.list_officers()
                if o.role == "admin" and o.active and o.status == "active"
            ]
            if len(active_admins) <= 1:
                raise ConflictError("Cannot deactivate the last active administrator.")
        updated = repo.update_officer_status(officer_id, status="disabled", active=False)
        repo.append_audit_event(
            actor=admin.officer_id,
            action="officer_deactivated",
            entity="officer",
            entity_id=officer_id,
            request_id=get_current_request_id(),
            payload={"status": "disabled"},
            ts=svc.now_dt(),
        )
        return _officer_to_admin_summary(updated)

    @app_instance.post(
        "/admin/users/{officer_id}/reactivate",
        response_model=AdminUserSummary,
        tags=["Admin"],
    )
    async def admin_reactivate_user(
        officer_id: str,
        admin: AuthenticatedOfficer = Depends(require_admin),
        svc: AppServices = Depends(get_services),
        repo: Repository = Depends(get_repository),
    ) -> AdminUserSummary:
        target = repo.get_officer_by_id(officer_id)
        if target is None:
            raise NotFoundError(f"Officer {officer_id!r} not found.")
        if target.status == "invited":
            raise InvalidStateError("Invited accounts must accept their invitation link to activate.")
        updated = repo.update_officer_status(officer_id, status="active", active=True)
        repo.append_audit_event(
            actor=admin.officer_id,
            action="officer_reactivated",
            entity="officer",
            entity_id=officer_id,
            request_id=get_current_request_id(),
            payload={"status": "active"},
            ts=svc.now_dt(),
        )
        return _officer_to_admin_summary(updated)

    @app_instance.patch(
        "/admin/users/{officer_id}/role",
        response_model=AdminUserSummary,
        tags=["Admin"],
    )
    async def admin_update_user_role(
        officer_id: str,
        payload: AdminUserRoleUpdateRequest,
        admin: AuthenticatedOfficer = Depends(require_admin),
        svc: AppServices = Depends(get_services),
        repo: Repository = Depends(get_repository),
    ) -> AdminUserSummary:
        target = repo.get_officer_by_id(officer_id)
        if target is None:
            raise NotFoundError(f"Officer {officer_id!r} not found.")
        if target.role == "admin" and payload.role != "admin" and target.active and target.status == "active":
            active_admins = [
                o for o in repo.list_officers()
                if o.role == "admin" and o.active and o.status == "active"
            ]
            if len(active_admins) <= 1:
                raise ConflictError("Cannot demote the last active administrator.")
        old_role = target.role
        updated = repo.update_officer_role(officer_id, role=payload.role)
        repo.append_audit_event(
            actor=admin.officer_id,
            action="officer_role_updated",
            entity="officer",
            entity_id=officer_id,
            request_id=get_current_request_id(),
            payload={"old_role": old_role, "new_role": payload.role},
            ts=svc.now_dt(),
        )
        return _officer_to_admin_summary(updated)

    # ------------------------------------------------------------------
    # Policy rules (read-only, cached from startup, zero DB access for rules)
    # ------------------------------------------------------------------
    @app_instance.get(
        "/policy/rules",
        response_model=PolicyRulesListResponse,
        tags=["Policy"],
    )
    async def list_policy_rules(
        _current: AuthenticatedOfficer = Depends(get_current_officer),
        svc: AppServices = Depends(get_services),
    ) -> PolicyRulesListResponse:
        return PolicyRulesListResponse(
            policy_version=svc.policy_version,
            thresholds=PolicyThresholdsDisplay(
                t_low_percent=svc.t_low_percent,
                t_high_percent=svc.t_high_percent,
            ),
            total=len(svc.policy_rules_list),
            rules=[PolicyRuleItem(**r) for r in svc.policy_rules_list],
        )

    @app_instance.get(
        "/policy/rules/{rule_id}",
        response_model=PolicyRuleItem,
        tags=["Policy"],
    )
    async def get_policy_rule(
        rule_id: str,
        _current: AuthenticatedOfficer = Depends(get_current_officer),
        svc: AppServices = Depends(get_services),
    ) -> PolicyRuleItem:
        if not _RULE_ID_RE.fullmatch(rule_id):
            raise ValidationAPIError(
                "Invalid policy rule identifier; expected format R-<section>.<rule>."
            )
        rule = svc.policy_rules_by_id.get(rule_id)
        if rule is None:
            raise NotFoundError(f"Policy rule {rule_id!r} not found.")
        return PolicyRuleItem(**rule)

    return app_instance


app = create_app()
