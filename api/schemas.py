"""Strict Pydantic v2 request/response schemas for the LendSense Day 20 API."""

from __future__ import annotations

import math
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from api.security import LOGIN_MAX_PASSWORD_LEN, normalize_and_validate_email

ApplicationStatus = Literal[
    "received",
    "document_uploaded",
    "scoring",
    "pending_review",
    "awaiting_second_review",
    "decided",
    "documents_requested",
    "escalated",
]

HumanAction = Literal["approve", "decline", "request_documents", "escalate"]
OfficerRole = Literal["officer", "senior_officer", "admin"]

_HARD_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]+")
_SOFT_WHITESPACE_CONTROL_RE = re.compile(r"[\t\r\n]+")

# Exact whitelist taken from demo/applications.json model_inputs keys with sane bounds:
# key -> (min_val, max_val, integer_only)
MODEL_INPUT_BOUNDS: dict[str, tuple[float, float, bool]] = {
    "ext_source_1": (0.0, 1.0, False),
    "ext_source_2": (0.0, 1.0, False),
    "ext_source_3": (0.0, 1.0, False),
    "credit_utilization": (0.0, 5.0, False),
    "late_payment_share": (0.0, 1.0, False),
    "debt_to_income_ratio": (0.0, 20.0, False),
    "previous_refusals": (0.0, 100.0, True),
    "bureau_loans_count": (0.0, 200.0, True),
    "active_credit_lines": (0.0, 200.0, True),
    "savings_buffer_months": (0.0, 1200.0, False),
}


def sanitize_string(
    value: Any,
    *,
    field_name: str,
    min_length: int = 1,
    max_length: int = 120,
) -> str:
    """Strip control characters, collapse whitespace, and enforce length bounds."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    cleaned = _HARD_CONTROL_RE.sub("", value)
    cleaned = _SOFT_WHITESPACE_CONTROL_RE.sub(" ", cleaned)
    cleaned = " ".join(cleaned.strip().split())
    if len(cleaned) < min_length:
        raise ValueError(f"{field_name} must have at least {min_length} character(s).")
    if len(cleaned) > max_length:
        raise ValueError(f"{field_name} must not exceed {max_length} characters.")
    return cleaned


def _require_strict_int(
    value: Any,
    *,
    field_name: str,
    min_val: int,
    max_val: int,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be a whole integer.")
    if value < min_val or value > max_val:
        raise ValueError(f"{field_name} must be between {min_val} and {max_val}.")
    return value


def _require_finite_float(
    value: Any,
    *,
    field_name: str,
    min_val: float,
    max_val: float,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number.")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{field_name} must be finite.")
    if num < min_val or num > max_val:
        raise ValueError(f"{field_name} must be between {min_val} and {max_val}.")
    return num


class StrictSchema(BaseModel):
    """Base schema rejecting any unknown fields."""

    model_config = ConfigDict(extra="forbid")


class LoginRequest(StrictSchema):
    """Officer login credentials."""

    email: str
    password: str

    @field_validator("email", mode="before")
    @classmethod
    def _validate_email(cls, v: Any) -> str:
        return normalize_and_validate_email(v)

    @field_validator("password", mode="before")
    @classmethod
    def _validate_password(cls, v: Any) -> str:
        if not isinstance(v, str) or not v or len(v) > LOGIN_MAX_PASSWORD_LEN or "\x00" in v:
            raise ValueError("Invalid password input.")
        return v


class LoginResponse(StrictSchema):
    """Signed Bearer access token and caller role metadata."""

    access_token: str
    token_type: Literal["Bearer"] = "Bearer"
    expires_in: int
    officer_id: str
    email: str
    full_name: str
    role: OfficerRole
    must_change_password: bool = False


class OfficerProfile(StrictSchema):
    """Authenticated caller identity returned by GET /auth/me."""

    officer_id: str
    email: str
    full_name: str
    role: OfficerRole
    active: bool
    must_change_password: bool = False
    last_login_at: str | None = None
    password_changed_at: str | None = None


class PasswordPolicyResponse(StrictSchema):
    """Public password creation/change policy rules and allowed special characters."""

    min_length: int
    max_length: int
    require_uppercase: bool
    require_special: bool
    denylist_enabled: bool
    special_chars: str


class PublicConfigResponse(StrictSchema):
    """Public non-secret runtime configuration for the web UI."""

    deployment_mode: Literal["demo", "production"]
    demo_mode: bool
    samples_enabled: bool
    max_upload_bytes: int
    max_pdf_pages: int
    min_pdf_text_chars: int
    password_policy: PasswordPolicyResponse
    product_name: str = "LendSense"
    product_version: str = "0.21.0"
    visibility_scope: Literal["all", "own_and_assigned"] = "all"
    min_input_coverage: float = 0.0
    document_retention_days: int = 0
    demo_hint: str | None = None


class ChangePasswordRequest(StrictSchema):
    """Authenticated officer password-change request."""

    current_password: str
    new_password: str

    @field_validator("current_password", mode="before")
    @classmethod
    def _validate_current_password(cls, v: Any) -> str:
        if not isinstance(v, str) or not v or len(v) > LOGIN_MAX_PASSWORD_LEN or "\x00" in v:
            raise ValueError("Invalid password input.")
        return v

    @field_validator("new_password", mode="before")
    @classmethod
    def _validate_new_password_type(cls, v: Any) -> str:
        if not isinstance(v, str):
            raise ValueError("new_password must be a string.")
        return v


class ChangePasswordResponse(StrictSchema):
    """Confirmation of password update and current-session token revocation."""

    changed: bool = True
    revoked: bool = True
    password_changed_at: str


class LogoutResponse(StrictSchema):
    """Token revocation acknowledgement."""

    revoked: bool
    jti: str


class ApplicationCreate(StrictSchema):
    """Request body for creating a loan application (schema sanity only)."""

    full_name: str
    employer_name: str
    designation: str | None = None
    employment_years: float
    declared_monthly_income: int
    requested_loan_amount: int
    loan_term_months: int
    model_inputs: dict[str, int | float] = Field(default_factory=dict)
    client_reference: str | None = None

    @field_validator("full_name", "employer_name", mode="before")
    @classmethod
    def _validate_required_text(cls, v: Any, info: Any) -> str:
        return sanitize_string(v, field_name=info.field_name, min_length=1, max_length=120)

    @field_validator("designation", mode="before")
    @classmethod
    def _validate_designation(cls, v: Any) -> str | None:
        if v is None:
            return None
        return sanitize_string(v, field_name="designation", min_length=1, max_length=120)

    @field_validator("client_reference", mode="before")
    @classmethod
    def _validate_client_ref(cls, v: Any) -> str | None:
        if v is None:
            return None
        return sanitize_string(v, field_name="client_reference", min_length=1, max_length=64)

    @field_validator("employment_years", mode="before")
    @classmethod
    def _validate_emp_years(cls, v: Any) -> float:
        return _require_finite_float(v, field_name="employment_years", min_val=0.0, max_val=60.0)

    @field_validator("declared_monthly_income", "requested_loan_amount", mode="before")
    @classmethod
    def _validate_pkr_amounts(cls, v: Any, info: Any) -> int:
        return _require_strict_int(
            v, field_name=info.field_name, min_val=1, max_val=1_000_000_000
        )

    @field_validator("loan_term_months", mode="before")
    @classmethod
    def _validate_loan_term(cls, v: Any) -> int:
        return _require_strict_int(v, field_name="loan_term_months", min_val=1, max_val=600)

    @field_validator("model_inputs", mode="before")
    @classmethod
    def _validate_model_inputs(cls, v: Any) -> dict[str, int | float]:
        if v is None:
            return {}
        if not isinstance(v, dict):
            raise ValueError("model_inputs must be an object mapping feature names to numbers.")
        validated: dict[str, int | float] = {}
        for raw_key, raw_val in v.items():
            if not isinstance(raw_key, str):
                raise ValueError("model_inputs keys must be strings.")
            key = sanitize_string(raw_key, field_name="model_inputs key", min_length=1, max_length=64)
            if key not in MODEL_INPUT_BOUNDS:
                raise ValueError(f"Unknown model_inputs key: {key!r}.")
            min_v, max_v, int_only = MODEL_INPUT_BOUNDS[key]
            if int_only:
                if isinstance(raw_val, bool) or not isinstance(raw_val, int):
                    raise ValueError(f"model_inputs.{key} must be an integer.")
                if raw_val < int(min_v) or raw_val > int(max_v):
                    raise ValueError(f"model_inputs.{key} must be between {int(min_v)} and {int(max_v)}.")
                validated[key] = raw_val
            else:
                validated[key] = _require_finite_float(
                    raw_val, field_name=f"model_inputs.{key}", min_val=min_v, max_val=max_v
                )
        return validated


class DocumentMetadata(StrictSchema):
    """Metadata for an uploaded salary-slip PDF (stored in Postgres bytea; never exposes paths)."""

    document_id: str
    application_id: str
    version: int
    original_filename: str
    content_type: str
    size_bytes: int
    sha256: str
    page_count: int
    demo_marker_verified: bool
    uploaded_by: str
    uploaded_at: str
    content_purged_at: str | None = None
    encrypted: bool = False


class FlagSummary(StrictSchema):
    """Deterministic verification flag with attributed policy rule IDs."""

    flag: str
    severity: str
    rule_ids: list[str]
    summary: str


class VerificationCheckItem(StrictSchema):
    """Sanitized document verification or eligibility check row (zero raw slip content)."""

    key: str
    category: Literal["document", "eligibility"]
    label: str
    status: Literal["pass", "attention", "blocking", "unavailable"]
    rule_ids: list[str] = Field(default_factory=list)
    severity: str | None = None
    detail: str
    months_old: int | None = None
    diff_pkr: int | None = None
    diff_pct: float | None = None
    similarity: float | None = None
    dbr_pct: float | None = None


class RiskFactor(StrictSchema):
    """Single top-5 TreeSHAP log-odds association (never a causal claim)."""

    feature: str
    friendly_name: str
    value: Any = None
    contribution: float
    abs_contribution: float
    direction: str


class SupportingRule(StrictSchema):
    """Advisory policy rule snippet retrieved via hybrid RAG."""

    rule_id: str
    title: str
    score: float
    snippet: str


class ScoreResult(StrictSchema):
    """Persisted scoring, verification, policy recommendation, and memo output."""

    application_id: str
    document_version: int
    document_sha256: str
    flags: list[FlagSummary]
    verification_checks: list[VerificationCheckItem] = Field(default_factory=list)
    verified_net_salary: int | None
    raw_probability: float | None = None
    calibrated_probability: float | None
    calibrated_risk_display: str
    zone: str
    top_factors: list[RiskFactor]
    top_factors_note: str
    recommendation: str
    applicable_rule_ids: list[str]
    rule_reasons: dict[str, str] = Field(default_factory=dict)
    supporting_rules: list[SupportingRule]
    memo_text: str
    memo_source: str
    requires_second_review: bool
    pending_stage: str | None = None
    model_version: str
    calibrator_version: str
    policy_version: str
    model_hash: str
    scored_at: str
    errors: list[str]
    input_coverage: float | None = None
    supplied_inputs_count: int | None = None
    total_model_features: int = 205
    score_status: Literal["scored", "insufficient_inputs"] = "scored"


class FirstReviewSummary(StrictSchema):
    """Summary of first officer decision shown during four-eyes second review."""

    officer_id: str
    action: HumanAction
    reason: str
    decided_at: str | None = None


class ReviewPacket(StrictSchema):
    """Officer review packet combining persisted ScoreResult and pending interrupt state."""

    application_id: str
    status: ApplicationStatus
    flags: list[FlagSummary]
    verification_checks: list[VerificationCheckItem] = Field(default_factory=list)
    declared_monthly_income: int
    verified_net_salary: int | None
    raw_probability: float | None = None
    calibrated_probability: float | None
    calibrated_risk_display: str
    zone: str
    top_factors: list[RiskFactor]
    top_factors_note: str
    recommendation: str
    applicable_rule_ids: list[str]
    rule_reasons: dict[str, str] = Field(default_factory=dict)
    supporting_rules: list[SupportingRule]
    memo_text: str
    memo_source: str
    requires_second_review: bool
    pending_stage: str | None
    allowed_actions: list[HumanAction]
    first_review: FirstReviewSummary | None = None
    validation_error: str | None = None
    advisory_notice: str
    input_coverage: float | None = None
    supplied_inputs_count: int | None = None
    total_model_features: int = 205
    score_status: Literal["scored", "insufficient_inputs"] = "scored"


class DecisionRequest(StrictSchema):
    """Human loan-officer decision submission (officer identity comes strictly from JWT)."""

    action: HumanAction
    reason: str = ""

    @field_validator("reason", mode="before")
    @classmethod
    def _validate_reason(cls, v: Any) -> str:
        if v is None:
            return ""
        return sanitize_string(v, field_name="reason", min_length=0, max_length=1000)


class DecisionResult(StrictSchema):
    """Persisted human decision outcome and non-path audit reference."""

    application_id: str
    status: ApplicationStatus
    action: HumanAction
    reason: str
    officer_id: str
    requires_second_review: bool
    pending_stage: str | None = None
    final_action: HumanAction | None = None
    first_review: FirstReviewSummary | None = None
    second_review: FirstReviewSummary | None = None
    audit_id: str | None = None
    decided_at: str


class ScoreAcceptedResponse(StrictSchema):
    """Asynchronous scoring acceptance response returned by POST /score?wait=false."""

    application_id: str
    status: Literal["scoring"] = "scoring"


class ApplicationSummary(StrictSchema):
    """Summary view of an application for list responses."""

    application_id: str
    status: ApplicationStatus
    full_name: str
    employer_name: str
    designation: str | None = None
    employment_years: float
    declared_monthly_income: int
    requested_loan_amount: int
    loan_term_months: int
    client_reference: str | None = None
    created_by: str
    assigned_to: str | None = None
    created_at: str
    updated_at: str
    latest_document_version: int | None = None
    latest_zone: str | None = None
    latest_recommendation: str | None = None
    requires_second_review: bool | None = None


class ApplicationDetail(ApplicationSummary):
    """Full application view including latest document, active score, latest decision, and last score error."""

    model_inputs: dict[str, int | float]
    latest_document: DocumentMetadata | None = None
    latest_score: ScoreResult | None = None
    latest_decision: DecisionResult | None = None
    last_score_error: str | None = None


class PolicyRuleItem(StrictSchema):
    """Single parsed lending policy rule."""

    rule_id: str
    section_number: int
    section_title: str
    title: str
    body: str
    tags: list[str]


class PolicyThresholdsDisplay(StrictSchema):
    """Model risk band boundary cutoffs expressed in percent for UI display."""

    t_low_percent: float
    t_high_percent: float


class PolicyRulesListResponse(StrictSchema):
    """Cached policy ruleset and thresholds returned by GET /policy/rules."""

    policy_version: str
    thresholds: PolicyThresholdsDisplay
    total: int
    rules: list[PolicyRuleItem]


class ApplicationListResponse(StrictSchema):
    """Paginated list of loan applications."""

    items: list[ApplicationSummary]
    total: int
    limit: int
    offset: int


class AuditEventResponse(StrictSchema):
    """Single tamper-evident audit entry."""

    seq: int
    ts: str
    actor: str
    action: str
    entity: str
    entity_id: str
    request_id: str
    payload: dict[str, Any]
    prev_hash: str
    hash: str


class ApplicationAuditResponse(StrictSchema):
    """Application-scoped audit trail visible to officers."""

    application_id: str
    events: list[AuditEventResponse]


class AuditVerifyResponse(StrictSchema):
    """Chain verification status returned by GET /admin/audit/verify (no log contents)."""

    valid: bool
    total_entries: int
    broken_seq: int | None = None
    message: str


class HealthResponse(StrictSchema):
    """Minimal public service readiness snapshot (no secrets or file paths)."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    artifacts_verified: bool
    demo_mode: bool
    checkpoint_backend: str
    policy_version: str
    model_version: str
    calibrator_version: str
    generation_model: str
    embedding_model: str


class ApplicationAssignRequest(StrictSchema):
    """Senior-officer request to assign or unassign an application."""

    assigned_to: str | None = Field(default=None, max_length=64)


class DeleteReasonRequest(StrictSchema):
    """Senior-officer deletion request requiring a written audit reason."""

    reason: str

    @field_validator("reason", mode="before")
    @classmethod
    def _validate_reason(cls, v: Any) -> str:
        if not isinstance(v, str):
            raise ValueError("reason must be a string.")
        cleaned = " ".join(v.strip().split())
        if len(cleaned) < 3 or len(cleaned) > 500:
            raise ValueError("reason must be between 3 and 500 characters.")
        return cleaned


class DeleteResultResponse(StrictSchema):
    """Result of deleting an application or document version."""

    deleted: bool = True
    application_id: str
    document_version: int | None = None


class PurgeExpiredResponse(StrictSchema):
    """Result of purging expired document bytes."""

    purged_count: int
    retention_days: int
    cutoff_at: str


class AdminUserCreateRequest(StrictSchema):
    """Admin request to invite a new staff account (no password or token returned)."""

    email: str
    full_name: str
    role: OfficerRole

    @field_validator("email", mode="before")
    @classmethod
    def _validate_email(cls, v: Any) -> str:
        return normalize_and_validate_email(v)

    @field_validator("full_name", mode="before")
    @classmethod
    def _validate_full_name(cls, v: Any) -> str:
        if not isinstance(v, str):
            raise ValueError("full_name must be a string.")
        cleaned = " ".join(v.strip().split())
        if len(cleaned) < 1 or len(cleaned) > 120:
            raise ValueError("full_name must be between 1 and 120 characters.")
        return cleaned


class AdminUserRoleUpdateRequest(StrictSchema):
    """Admin request to change an officer's role."""

    role: OfficerRole


class AdminUserSummary(StrictSchema):
    """Sanitized staff user summary (never exposes password hashes or tokens)."""

    officer_id: str
    email: str
    full_name: str
    role: OfficerRole
    status: Literal["invited", "active", "disabled"]
    active: bool
    invited_at: str | None = None
    last_login_at: str | None = None
    created_at: str


class AdminUserListResponse(StrictSchema):
    """List of staff accounts returned by GET /admin/users."""

    items: list[AdminUserSummary]
    total: int


class AcceptInviteRequest(StrictSchema):
    """Set initial password using a single-use invite token."""

    token: str = Field(min_length=16, max_length=256)
    new_password: str


class ForgotPasswordRequest(StrictSchema):
    """Public password-reset request (enumeration-safe; always returns 200)."""

    email: str

    @field_validator("email", mode="before")
    @classmethod
    def _validate_email(cls, v: Any) -> str:
        return normalize_and_validate_email(v)


class ResetPasswordRequest(StrictSchema):
    """Complete password reset using a single-use reset token."""

    token: str = Field(min_length=16, max_length=256)
    new_password: str


class MessageResponse(StrictSchema):
    """Generic status message response (no secrets or tokens)."""

    message: str


class ErrorDetail(StrictSchema):
    """Canonical structured error payload."""

    code: str
    message: str
    details: Any = None
    request_id: str


class ErrorResponse(StrictSchema):
    """Standard error wrapper returned by every failed API response."""

    error: ErrorDetail
