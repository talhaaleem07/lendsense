"""Repository Protocol with InMemory, Sqlite, and Postgres (Neon) implementations."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Callable, Protocol, TypeVar
import uuid
import zlib

import psycopg
from psycopg.rows import dict_row

from api.audit import (
    AuditEntry,
    GENESIS_HASH,
    canonical_audit_ts,
    compute_audit_hash,
    sanitize_audit_payload,
)
from api.db import is_connection_closed_error
from api.errors import ConflictError, DailyQuotaReachedError, InvalidStateError, NotFoundError
from api.migrations_runner import validate_schema_name
from api.security import normalize_and_validate_email
from src.policy_store import DatabaseConnectionError, redact_db_secrets

T = TypeVar("T")

ALLOWED_TRANSITIONS: dict[str, tuple[str, ...]] = {
    "received": ("document_uploaded",),
    "document_uploaded": ("document_uploaded", "scoring"),
    "scoring": ("document_uploaded", "pending_review"),
    "pending_review": (
        "document_uploaded",
        "scoring",
        "awaiting_second_review",
        "decided",
        "documents_requested",
        "escalated",
    ),
    "awaiting_second_review": ("decided", "documents_requested", "escalated"),
    "documents_requested": ("document_uploaded",),
    "decided": (),
    "escalated": (),
}

TERMINAL_STATUSES: frozenset[str] = frozenset({"decided", "escalated"})


def utc_now_iso() -> str:
    """Return current UTC ISO-8601 timestamp."""
    return datetime.now(timezone.utc).isoformat()


def utc_now_dt() -> datetime:
    """Return current UTC datetime."""
    return datetime.now(timezone.utc)


def _as_utc_dt(value: datetime | str | None) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, str):
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    else:
        dt = value
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


@dataclass
class OfficerRecord:
    id: str
    email: str
    password_hash: str
    role: str
    active: bool
    failed_login_count: int
    locked_until: str | None
    created_at: str
    last_login_at: str | None = None
    full_name: str = ""
    must_change_password: bool = False
    password_changed_at: str | None = None
    username: str | None = None
    status: str = "active"
    invited_at: str | None = None


@dataclass
class UserTokenRecord:
    id: str
    officer_id: str
    purpose: str
    token_hash: str
    expires_at: str
    created_at: str
    used_at: str | None = None
    created_by: str | None = None


@dataclass
class ApplicationRecord:
    application_id: str
    status: str
    full_name: str
    employer_name: str
    designation: str | None
    employment_years: float
    declared_monthly_income: int
    requested_loan_amount: int
    loan_term_months: int
    model_inputs: dict[str, int | float]
    client_reference: str | None
    created_at: str
    updated_at: str
    created_by: str = "system"
    assigned_to: str | None = None
    active_thread_id: str | None = None
    seq: int = 0


@dataclass
class DriftObservationRecord:
    """Privacy-safe numeric model inputs + score observation for PSI drift monitoring."""

    observation_id: str
    application_id: str
    score_result_id: str
    created_at: str
    calibrated_probability: float
    zone: str
    inputs: dict[str, float | None]


@dataclass
class ApplicationListRow:
    """Enriched application summary row returned by list_applications_enriched."""

    record: ApplicationRecord
    latest_document_version: int | None = None
    latest_zone: str | None = None
    latest_recommendation: str | None = None
    requires_second_review: bool | None = None


def _resolve_last_score_error(
    current_status: str, events: list[AuditEntry]
) -> str | None:
    """Derive latest scoring failure code only while awaiting re-score after failure."""
    if current_status != "document_uploaded":
        return None
    for ev in reversed(events):
        if ev.action in ("score_failed", "score_stale_recovered"):
            code = ev.payload.get("code")
            return str(code) if code else "scoring_failed"
        if ev.action in ("score_run", "document_uploaded"):
            return None
    return None


@dataclass
class DocumentRecord:
    document_id: str
    application_id: str
    version: int
    original_filename: str
    content_type: str
    size_bytes: int
    sha256: str
    page_count: int
    demo_marker_verified: bool
    uploaded_at: str
    content: bytes = b""
    uploaded_by: str = "system"
    enc_key_id: str | None = None
    enc_nonce: bytes | None = None
    enc_tag: bytes | None = None
    content_purged_at: str | None = None


@dataclass
class ScoreRecord:
    score_id: str
    application_id: str
    document_version: int
    document_sha256: str
    graph_thread_id: str
    is_current: bool
    payload: dict[str, Any]
    model_hash: str
    policy_version: str
    scored_at: str
    document_id: str = ""
    thresholds: dict[str, Any] | None = None
    input_coverage: float | None = None
    score_status: str = "scored"
    raw_probability: float | None = None
    calibrated_probability: float | None = None


@dataclass
class DecisionRecord:
    decision_id: str
    application_id: str
    graph_thread_id: str
    status: str
    action: str
    reason: str
    officer_id: str
    requires_second_review: bool
    pending_stage: str | None
    final_action: str | None
    first_review: dict[str, Any] | None
    second_review: dict[str, Any] | None
    audit_id: str | None
    decided_at: str
    score_result_id: str = ""
    second_officer_id: str | None = None


def _invalid_state(current: str, attempted: str, message: str) -> InvalidStateError:
    allowed = list(ALLOWED_TRANSITIONS.get(current, ()))
    return InvalidStateError(
        message,
        details={
            "current_status": current,
            "attempted_status": attempted,
            "allowed_next_states": allowed,
        },
    )


class Repository(Protocol):
    """Portable persistence interface across InMemory, Sqlite, and Postgres backends."""

    # Officers & auth
    def create_officer(self, officer: OfficerRecord) -> OfficerRecord:
        ...

    def get_officer_by_email(self, email: str) -> OfficerRecord | None:
        ...

    def get_officer_by_id(self, officer_id: str) -> OfficerRecord | None:
        ...

    def list_officers(self) -> list[OfficerRecord]:
        ...

    def set_officer_email(self, officer_id: str, email: str) -> OfficerRecord:
        ...

    def deactivate_officer(self, email: str) -> OfficerRecord:
        ...

    def update_officer_status(
        self,
        officer_id: str,
        *,
        status: str,
        active: bool,
    ) -> OfficerRecord:
        ...

    def update_officer_role(self, officer_id: str, *, role: str) -> OfficerRecord:
        ...

    def record_officer_login(self, officer_id: str, *, logged_in_at: str) -> None:
        ...

    def create_user_token(self, token: UserTokenRecord) -> UserTokenRecord:
        ...

    def consume_user_token(
        self,
        *,
        token_hash: str,
        purpose: str,
        now_iso: str,
    ) -> UserTokenRecord | None:
        ...

    def update_officer_password(
        self,
        email: str,
        password_hash: str,
        *,
        clear_must_change: bool = True,
        changed_at: datetime | None = None,
    ) -> OfficerRecord:
        ...

    def record_failed_login(
        self,
        email: str,
        *,
        now: datetime,
        max_failures: int = 5,
        lock_minutes: int = 15,
    ) -> OfficerRecord | None:
        ...

    def record_successful_login(self, officer_id: str, *, now: datetime) -> None:
        ...

    def revoke_token(self, *, jti: str, officer_id: str, expires_at: datetime) -> None:
        ...

    def is_token_revoked(self, jti: str) -> bool:
        ...

    def purge_expired_revocations(self, *, now: datetime) -> int:
        ...

    # Applications, documents, scores, decisions
    def create_application(self, record: ApplicationRecord) -> ApplicationRecord:
        ...

    def get_application(self, application_id: str) -> ApplicationRecord | None:
        ...

    def list_applications(
        self,
        *,
        status: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[ApplicationRecord], int]:
        ...

    def list_applications_enriched(
        self,
        *,
        status: str | None = None,
        statuses: tuple[str, ...] | None = None,
        q: str | None = None,
        zone: str | None = None,
        sort: str = "updated",
        limit: int = 20,
        offset: int = 0,
        visible_to_officer_id: str | None = None,
    ) -> tuple[list[ApplicationListRow], int]:
        ...

    def assign_application(self, application_id: str, assigned_to: str | None) -> ApplicationRecord:
        ...

    def delete_document_version(self, application_id: str, version: int) -> DocumentRecord:
        ...

    def delete_application(self, application_id: str) -> ApplicationRecord:
        ...

    def purge_expired_documents(
        self, *, older_than: datetime, now: datetime
    ) -> list[tuple[str, str, int]]:
        ...

    def add_document(self, application_id: str, doc: DocumentRecord) -> DocumentRecord:
        ...

    def get_latest_document(self, application_id: str) -> DocumentRecord | None:
        ...

    def get_document_by_version(self, application_id: str, version: int) -> DocumentRecord | None:
        ...

    def list_documents(self, application_id: str) -> list[DocumentRecord]:
        ...

    def claim_for_scoring(
        self,
        application_id: str,
        *,
        allow_rescore: bool = False,
        now: datetime | None = None,
        daily_limit: int = 0,
        actor: str = "system",
        request_id: str = "-",
    ) -> tuple[ApplicationRecord, str]:
        ...

    def save_drift_observation(self, obs: DriftObservationRecord) -> DriftObservationRecord:
        ...

    def list_drift_observations(self, *, limit: int = 5000) -> list[DriftObservationRecord]:
        ...

    def release_scoring_claim(
        self,
        application_id: str,
        restore_status: str,
        *,
        now: datetime | None = None,
    ) -> None:
        ...

    def recover_stale_scoring_claims(
        self,
        *,
        stale_before: datetime,
        now: datetime | None = None,
    ) -> list[str]:
        ...

    def get_last_score_error(self, application_id: str) -> str | None:
        ...

    def save_score_result(
        self,
        application_id: str,
        score: ScoreRecord,
        *,
        new_status: str = "pending_review",
    ) -> ScoreRecord:
        ...

    def get_score_result(self, application_id: str) -> ScoreRecord | None:
        ...

    def update_status(self, application_id: str, new_status: str) -> ApplicationRecord:
        ...

    def save_decision(
        self,
        application_id: str,
        decision: DecisionRecord,
        *,
        new_status: str,
    ) -> DecisionRecord:
        ...

    def get_latest_decision(self, application_id: str) -> DecisionRecord | None:
        ...

    # Tamper-evident audit log & demo purge
    def append_audit_event(
        self,
        *,
        actor: str,
        action: str,
        entity: str,
        entity_id: str,
        request_id: str,
        payload: dict[str, Any],
        ts: datetime | None = None,
    ) -> AuditEntry:
        ...

    def list_audit_events(
        self,
        *,
        entity: str | None = None,
        entity_id: str | None = None,
    ) -> list[AuditEntry]:
        ...

    def purge_demo_data(self) -> list[str]:
        ...

    def close(self) -> None:
        ...


class InMemoryRepository:
    """Thread-safe in-memory repository for offline tests."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._seq = 0
        self._officers: dict[str, OfficerRecord] = {}
        self._revoked: dict[str, datetime] = {}
        self._apps: dict[str, ApplicationRecord] = {}
        self._docs: dict[str, list[DocumentRecord]] = {}
        self._scores: dict[str, list[ScoreRecord]] = {}
        self._decisions: dict[str, list[DecisionRecord]] = {}
        self._audit: list[AuditEntry] = []
        self._daily_usage: dict[str, tuple[int, bool]] = {}
        self._drift_obs: list[DriftObservationRecord] = []
        self._user_tokens: dict[str, UserTokenRecord] = {}

    # --- Officers & auth ---
    def create_officer(self, officer: OfficerRecord) -> OfficerRecord:
        norm_email = normalize_and_validate_email(officer.email)
        with self._lock:
            if officer.id in self._officers:
                raise ConflictError(f"Officer ID {officer.id!r} already exists.")
            if any(o.email.strip().lower() == norm_email for o in self._officers.values() if o.email):
                raise ConflictError(f"Officer email {norm_email!r} already exists.")
            stored = replace(officer, email=norm_email)
            self._officers[stored.id] = stored
            return replace(stored)

    def get_officer_by_email(self, email: str) -> OfficerRecord | None:
        try:
            norm = normalize_and_validate_email(email)
        except ValueError:
            return None
        with self._lock:
            for o in self._officers.values():
                if o.email and o.email.strip().lower() == norm:
                    return replace(o)
            return None

    def get_officer_by_id(self, officer_id: str) -> OfficerRecord | None:
        with self._lock:
            o = self._officers.get(officer_id)
            return replace(o) if o else None

    def list_officers(self) -> list[OfficerRecord]:
        with self._lock:
            return sorted(
                (replace(o) for o in self._officers.values()),
                key=lambda x: (x.created_at, x.id),
            )

    def set_officer_email(self, officer_id: str, email: str) -> OfficerRecord:
        norm = normalize_and_validate_email(email)
        with self._lock:
            o = self._officers.get(officer_id)
            if o is None:
                raise NotFoundError(f"Officer ID {officer_id!r} not found.")
            if any(
                other.id != officer_id and other.email and other.email.strip().lower() == norm
                for other in self._officers.values()
            ):
                raise ConflictError(f"Officer email {norm!r} already exists.")
            o.email = norm
            return replace(o)

    def deactivate_officer(self, email: str) -> OfficerRecord:
        norm = normalize_and_validate_email(email)
        with self._lock:
            for _oid, o in self._officers.items():
                if o.email and o.email.strip().lower() == norm:
                    o.active = False
                    o.status = "disabled"
                    return replace(o)
            raise NotFoundError(f"Officer {norm!r} not found.")

    def update_officer_status(
        self,
        officer_id: str,
        *,
        status: str,
        active: bool,
    ) -> OfficerRecord:
        with self._lock:
            o = self._officers.get(officer_id)
            if o is None:
                raise NotFoundError(f"Officer ID {officer_id!r} not found.")
            o.status = status
            o.active = active
            return replace(o)

    def update_officer_role(self, officer_id: str, *, role: str) -> OfficerRecord:
        with self._lock:
            o = self._officers.get(officer_id)
            if o is None:
                raise NotFoundError(f"Officer ID {officer_id!r} not found.")
            o.role = role
            return replace(o)

    def record_officer_login(self, officer_id: str, *, logged_in_at: str) -> None:
        with self._lock:
            o = self._officers.get(officer_id)
            if o is not None:
                o.last_login_at = logged_in_at

    def create_user_token(self, token: UserTokenRecord) -> UserTokenRecord:
        with self._lock:
            for tok in self._user_tokens.values():
                if (
                    tok.officer_id == token.officer_id
                    and tok.purpose == token.purpose
                    and tok.used_at is None
                ):
                    tok.used_at = token.created_at
            saved = replace(token)
            self._user_tokens[saved.id] = saved
            return replace(saved)

    def consume_user_token(
        self,
        *,
        token_hash: str,
        purpose: str,
        now_iso: str,
    ) -> UserTokenRecord | None:
        import hmac

        now_dt = _as_utc_dt(now_iso) or utc_now_dt()
        with self._lock:
            for tok in self._user_tokens.values():
                if hmac.compare_digest(tok.token_hash, token_hash):
                    if tok.purpose != purpose or tok.used_at is not None:
                        return None
                    exp_dt = _as_utc_dt(tok.expires_at)
                    if exp_dt is None or exp_dt <= now_dt:
                        return None
                    tok.used_at = now_dt.isoformat()
                    return replace(tok)
            return None

    def update_officer_password(
        self,
        email: str,
        password_hash: str,
        *,
        clear_must_change: bool = True,
        changed_at: datetime | None = None,
    ) -> OfficerRecord:
        norm = normalize_and_validate_email(email)
        ts_iso = (_as_utc_dt(changed_at) or utc_now_dt()).isoformat()
        with self._lock:
            for o in self._officers.values():
                if o.email and o.email.strip().lower() == norm:
                    o.password_hash = password_hash
                    o.failed_login_count = 0
                    o.locked_until = None
                    o.password_changed_at = ts_iso
                    if clear_must_change:
                        o.must_change_password = False
                    return replace(o)
            raise NotFoundError(f"Officer {norm!r} not found.")

    def record_failed_login(
        self,
        email: str,
        *,
        now: datetime,
        max_failures: int = 5,
        lock_minutes: int = 15,
    ) -> OfficerRecord | None:
        try:
            norm = normalize_and_validate_email(email)
        except ValueError:
            return None
        now_utc = _as_utc_dt(now) or utc_now_dt()
        with self._lock:
            for o in self._officers.values():
                if o.email and o.email.strip().lower() == norm:
                    # If an earlier lock already expired, restart failure counter cleanly
                    locked_dt = _as_utc_dt(o.locked_until)
                    if locked_dt is not None and locked_dt <= now_utc:
                        o.failed_login_count = 0
                        o.locked_until = None
                    o.failed_login_count += 1
                    if o.failed_login_count >= max_failures:
                        o.locked_until = (now_utc + timedelta(minutes=lock_minutes)).isoformat()
                    return replace(o)
            return None

    def record_successful_login(self, officer_id: str, *, now: datetime) -> None:
        now_utc = _as_utc_dt(now) or utc_now_dt()
        with self._lock:
            o = self._officers.get(officer_id)
            if o is not None:
                o.failed_login_count = 0
                o.locked_until = None
                o.last_login_at = now_utc.isoformat()

    def revoke_token(self, *, jti: str, officer_id: str, expires_at: datetime) -> None:
        exp_utc = _as_utc_dt(expires_at) or utc_now_dt()
        with self._lock:
            self._revoked[jti] = exp_utc

    def is_token_revoked(self, jti: str) -> bool:
        with self._lock:
            return jti in self._revoked

    def purge_expired_revocations(self, *, now: datetime) -> int:
        now_utc = _as_utc_dt(now) or utc_now_dt()
        with self._lock:
            expired = [jti for jti, exp in self._revoked.items() if exp <= now_utc]
            for jti in expired:
                del self._revoked[jti]
            return len(expired)

    # --- Applications, docs, scores, decisions ---
    def create_application(self, record: ApplicationRecord) -> ApplicationRecord:
        with self._lock:
            if record.application_id in self._apps:
                raise ConflictError(f"Application {record.application_id} already exists.")
            self._seq += 1
            stored = replace(record, model_inputs=dict(record.model_inputs), seq=self._seq)
            self._apps[stored.application_id] = stored
            self._docs[stored.application_id] = []
            self._scores[stored.application_id] = []
            self._decisions[stored.application_id] = []
            return replace(stored, model_inputs=dict(stored.model_inputs))

    def get_application(self, application_id: str) -> ApplicationRecord | None:
        with self._lock:
            app = self._apps.get(application_id)
            if app is None:
                return None
            return replace(app, model_inputs=dict(app.model_inputs))

    def list_applications(
        self,
        *,
        status: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[ApplicationRecord], int]:
        with self._lock:
            items = list(self._apps.values())
            if status is not None:
                items = [a for a in items if a.status == status]
            items.sort(key=lambda a: (a.created_at, a.seq), reverse=True)
            total = len(items)
            sliced = items[offset : offset + limit]
            return [replace(a, model_inputs=dict(a.model_inputs)) for a in sliced], total

    def list_applications_enriched(
        self,
        *,
        status: str | None = None,
        statuses: tuple[str, ...] | None = None,
        q: str | None = None,
        zone: str | None = None,
        sort: str = "updated",
        limit: int = 20,
        offset: int = 0,
        visible_to_officer_id: str | None = None,
    ) -> tuple[list[ApplicationListRow], int]:
        q_norm = q.strip().lower() if q and q.strip() else None
        with self._lock:
            items = list(self._apps.values())
            if status is not None:
                items = [a for a in items if a.status == status]
            if statuses is not None:
                allowed = set(statuses)
                items = [a for a in items if a.status in allowed]
            if visible_to_officer_id is not None:
                items = [
                    a
                    for a in items
                    if a.created_by == visible_to_officer_id or a.assigned_to == visible_to_officer_id
                ]
            if q_norm is not None:
                items = [
                    a
                    for a in items
                    if q_norm in a.full_name.lower()
                    or q_norm in (a.client_reference or "").lower()
                    or q_norm in a.application_id.lower()
                ]
            if zone is not None:
                filtered_zone: list[ApplicationRecord] = []
                for a in items:
                    cur = self.get_score_result(a.application_id)
                    cur_zone = str(cur.payload.get("zone")) if cur else None
                    if cur_zone == zone:
                        filtered_zone.append(a)
                items = filtered_zone
            if sort == "amount":
                items.sort(key=lambda a: (a.requested_loan_amount, a.seq), reverse=True)
            else:
                items.sort(key=lambda a: (a.updated_at, a.seq), reverse=True)
            total = len(items)
            records = [replace(a, model_inputs=dict(a.model_inputs)) for a in items[offset : offset + limit]]
        out: list[ApplicationListRow] = []
        with self._lock:
            for rec in records:
                docs = self._docs.get(rec.application_id) or []
                latest_ver = docs[-1].version if docs else None
                cur_score = self.get_score_result(rec.application_id)
                out.append(
                    ApplicationListRow(
                        record=rec,
                        latest_document_version=latest_ver,
                        latest_zone=str(cur_score.payload.get("zone")) if cur_score else None,
                        latest_recommendation=str(cur_score.payload.get("recommendation")) if cur_score else None,
                        requires_second_review=bool(cur_score.payload.get("requires_second_review"))
                        if cur_score
                        else None,
                    )
                )
        return out, total

    def add_document(self, application_id: str, doc: DocumentRecord) -> DocumentRecord:
        with self._lock:
            app = self._apps.get(application_id)
            if app is None:
                raise NotFoundError(f"Application {application_id!r} not found.")
            if "document_uploaded" not in ALLOWED_TRANSITIONS.get(app.status, ()):
                raise _invalid_state(
                    app.status,
                    "document_uploaded",
                    f"Cannot upload document while application is in status {app.status!r}.",
                )
            docs = self._docs[application_id]
            next_version = (docs[-1].version + 1) if docs else 1
            stored_doc = replace(doc, version=next_version)
            docs.append(stored_doc)
            for sc in self._scores[application_id]:
                sc.is_current = False
            app.status = "document_uploaded"
            app.active_thread_id = None
            app.updated_at = stored_doc.uploaded_at
            return replace(stored_doc)

    def get_latest_document(self, application_id: str) -> DocumentRecord | None:
        with self._lock:
            docs = self._docs.get(application_id)
            if not docs:
                return None
            return replace(docs[-1])

    def get_document_by_version(self, application_id: str, version: int) -> DocumentRecord | None:
        with self._lock:
            for d in self._docs.get(application_id) or []:
                if d.version == version:
                    return replace(d)
            return None

    def list_documents(self, application_id: str) -> list[DocumentRecord]:
        with self._lock:
            docs = self._docs.get(application_id) or []
            return [replace(d) for d in docs]

    def assign_application(self, application_id: str, assigned_to: str | None) -> ApplicationRecord:
        with self._lock:
            app = self._apps.get(application_id)
            if app is None:
                raise NotFoundError(f"Application {application_id!r} not found.")
            app.assigned_to = assigned_to
            app.updated_at = utc_now_iso()
            return replace(app)

    def delete_document_version(self, application_id: str, version: int) -> DocumentRecord:
        with self._lock:
            docs = self._docs.get(application_id) or []
            for idx, d in enumerate(docs):
                if d.version == version:
                    removed = docs.pop(idx)
                    return replace(removed)
            raise NotFoundError(f"Document v{version} for {application_id!r} not found.")

    def delete_application(self, application_id: str) -> ApplicationRecord:
        with self._lock:
            app = self._apps.pop(application_id, None)
            if app is None:
                raise NotFoundError(f"Application {application_id!r} not found.")
            self._docs.pop(application_id, None)
            self._scores.pop(application_id, None)
            self._decisions.pop(application_id, None)
            self._drift_obs = [d for d in self._drift_obs if d.application_id != application_id]
            return replace(app)

    def purge_expired_documents(
        self, *, older_than: datetime, now: datetime
    ) -> list[tuple[str, str, int]]:
        cutoff = _as_utc_dt(older_than) or utc_now_dt()
        now_iso = (_as_utc_dt(now) or utc_now_dt()).isoformat()
        purged: list[tuple[str, str, int]] = []
        with self._lock:
            for app_id, docs in self._docs.items():
                for d in docs:
                    if d.content_purged_at is not None:
                        continue
                    up_dt = _as_utc_dt(d.uploaded_at)
                    if up_dt is not None and up_dt < cutoff:
                        d.content = b""
                        d.enc_key_id = None
                        d.enc_nonce = None
                        d.enc_tag = None
                        d.content_purged_at = now_iso
                        purged.append((d.document_id, app_id, d.version))
        return purged

    def claim_for_scoring(
        self,
        application_id: str,
        *,
        allow_rescore: bool = False,
        now: datetime | None = None,
        daily_limit: int = 0,
        actor: str = "system",
        request_id: str = "-",
    ) -> tuple[ApplicationRecord, str]:
        with self._lock:
            now_dt = _as_utc_dt(now) or utc_now_dt()
            day_key = now_dt.date().isoformat()
            app = self._apps.get(application_id)
            if app is None:
                raise NotFoundError(f"Application {application_id!r} not found.")
            if app.status == "scoring":
                raise ConflictError(
                    "Application is already being scored.",
                    details={
                        "current_status": "scoring",
                        "allowed_next_states": list(ALLOWED_TRANSITIONS["scoring"]),
                    },
                )
            docs = self._docs.get(application_id) or []
            if not docs:
                raise _invalid_state(
                    app.status,
                    "scoring",
                    "Cannot score application before a salary slip document is uploaded.",
                )
            allowed_sources = {"document_uploaded"}
            if allow_rescore:
                allowed_sources.add("pending_review")
            if app.status not in allowed_sources:
                raise _invalid_state(
                    app.status,
                    "scoring",
                    f"Cannot score application in status {app.status!r}.",
                )
            if daily_limit > 0:
                used, cap_audited = self._daily_usage.get(day_key, (0, False))
                if used >= daily_limit:
                    if not cap_audited:
                        self._daily_usage[day_key] = (used, True)
                        self.append_audit_event(
                            actor=actor,
                            action="daily_cap_hit",
                            entity="daily_usage",
                            entity_id=day_key,
                            request_id=request_id,
                            payload={"day": day_key, "limit": daily_limit, "used": used},
                            ts=now_dt,
                        )
                    raise DailyQuotaReachedError()
                self._daily_usage[day_key] = (used + 1, cap_audited)
            prev_status = app.status
            app.status = "scoring"
            app.updated_at = now_dt.isoformat()
            return replace(app, model_inputs=dict(app.model_inputs)), prev_status

    def save_drift_observation(self, obs: DriftObservationRecord) -> DriftObservationRecord:
        with self._lock:
            stored = replace(obs, inputs=dict(obs.inputs))
            self._drift_obs.append(stored)
            return replace(stored, inputs=dict(stored.inputs))

    def list_drift_observations(self, *, limit: int = 5000) -> list[DriftObservationRecord]:
        with self._lock:
            return [replace(o, inputs=dict(o.inputs)) for o in self._drift_obs[-limit:]]

    def release_scoring_claim(
        self,
        application_id: str,
        restore_status: str,
        *,
        now: datetime | None = None,
    ) -> None:
        with self._lock:
            app = self._apps.get(application_id)
            if app is not None and app.status == "scoring":
                app.status = restore_status
                app.updated_at = (_as_utc_dt(now) or utc_now_dt()).isoformat()

    def recover_stale_scoring_claims(
        self,
        *,
        stale_before: datetime,
        now: datetime | None = None,
    ) -> list[str]:
        cutoff = _as_utc_dt(stale_before) or utc_now_dt()
        now_dt = _as_utc_dt(now) or utc_now_dt()
        recovered: list[str] = []
        with self._lock:
            for app_id, app in self._apps.items():
                if app.status == "scoring":
                    updated_dt = _as_utc_dt(app.updated_at)
                    if updated_dt is not None and updated_dt <= cutoff:
                        app.status = "document_uploaded"
                        app.updated_at = now_dt.isoformat()
                        recovered.append(app_id)
        for app_id in recovered:
            self.append_audit_event(
                actor="system",
                action="score_stale_recovered",
                entity="application",
                entity_id=app_id,
                request_id=f"stale-{uuid.uuid4().hex[:8]}",
                payload={"code": "scoring_stale_timeout", "stale_before": cutoff.isoformat()},
                ts=now_dt,
            )
        return recovered

    def get_last_score_error(self, application_id: str) -> str | None:
        with self._lock:
            app = self._apps.get(application_id)
            if app is None:
                return None
            status = app.status
        events = self.list_audit_events(entity="application", entity_id=application_id)
        return _resolve_last_score_error(status, events)

    def save_score_result(
        self,
        application_id: str,
        score: ScoreRecord,
        *,
        new_status: str = "pending_review",
    ) -> ScoreRecord:
        with self._lock:
            app = self._apps.get(application_id)
            if app is None:
                raise NotFoundError(f"Application {application_id!r} not found.")
            if new_status not in ALLOWED_TRANSITIONS.get(app.status, ()):
                raise _invalid_state(
                    app.status,
                    new_status,
                    f"Cannot transition from {app.status!r} to {new_status!r}.",
                )
            for sc in self._scores[application_id]:
                sc.is_current = False
            stored = replace(
                score,
                is_current=True,
                payload=dict(score.payload),
                thresholds=dict(score.thresholds) if score.thresholds else None,
            )
            self._scores[application_id].append(stored)
            app.status = new_status
            app.active_thread_id = stored.graph_thread_id
            app.updated_at = stored.scored_at
            return replace(
                stored,
                payload=dict(stored.payload),
                thresholds=dict(stored.thresholds) if stored.thresholds else None,
            )

    def get_score_result(self, application_id: str) -> ScoreRecord | None:
        with self._lock:
            scores = self._scores.get(application_id) or []
            for sc in reversed(scores):
                if sc.is_current:
                    return replace(
                        sc,
                        payload=dict(sc.payload),
                        thresholds=dict(sc.thresholds) if sc.thresholds else None,
                    )
            return None

    def update_status(self, application_id: str, new_status: str) -> ApplicationRecord:
        with self._lock:
            app = self._apps.get(application_id)
            if app is None:
                raise NotFoundError(f"Application {application_id!r} not found.")
            allowed = ALLOWED_TRANSITIONS.get(app.status, ())
            if new_status not in allowed:
                raise _invalid_state(
                    app.status,
                    new_status,
                    f"Invalid status transition from {app.status!r} to {new_status!r}.",
                )
            app.status = new_status
            app.updated_at = utc_now_iso()
            return replace(app, model_inputs=dict(app.model_inputs))

    def save_decision(
        self,
        application_id: str,
        decision: DecisionRecord,
        *,
        new_status: str,
    ) -> DecisionRecord:
        with self._lock:
            app = self._apps.get(application_id)
            if app is None:
                raise NotFoundError(f"Application {application_id!r} not found.")
            if app.status not in ("pending_review", "awaiting_second_review"):
                raise _invalid_state(
                    app.status,
                    new_status,
                    f"Cannot record decision while application is in status {app.status!r}.",
                )
            if new_status not in ALLOWED_TRANSITIONS.get(app.status, ()):
                raise _invalid_state(
                    app.status,
                    new_status,
                    f"Invalid status transition from {app.status!r} to {new_status!r}.",
                )
            stored = replace(
                decision,
                status=new_status,
                first_review=dict(decision.first_review) if decision.first_review else None,
                second_review=dict(decision.second_review) if decision.second_review else None,
            )
            self._decisions[application_id].append(stored)
            app.status = new_status
            app.updated_at = stored.decided_at
            return replace(
                stored,
                first_review=dict(stored.first_review) if stored.first_review else None,
                second_review=dict(stored.second_review) if stored.second_review else None,
            )

    def get_latest_decision(self, application_id: str) -> DecisionRecord | None:
        with self._lock:
            decs = self._decisions.get(application_id) or []
            if not decs:
                return None
            d = decs[-1]
            return replace(
                d,
                first_review=dict(d.first_review) if d.first_review else None,
                second_review=dict(d.second_review) if d.second_review else None,
            )

    # --- Audit & purge ---
    def append_audit_event(
        self,
        *,
        actor: str,
        action: str,
        entity: str,
        entity_id: str,
        request_id: str,
        payload: dict[str, Any],
        ts: datetime | None = None,
    ) -> AuditEntry:
        clean_payload = sanitize_audit_payload(payload)
        ts_str = canonical_audit_ts(ts or utc_now_dt())
        with self._lock:
            prev_hash = self._audit[-1].hash if self._audit else GENESIS_HASH
            seq = len(self._audit) + 1
            entry_hash = compute_audit_hash(
                prev_hash,
                ts=ts_str,
                actor=actor,
                action=action,
                entity=entity,
                entity_id=entity_id,
                request_id=request_id,
                payload=clean_payload,
            )
            entry = AuditEntry(
                seq=seq,
                ts=ts_str,
                actor=actor,
                action=action,
                entity=entity,
                entity_id=entity_id,
                request_id=request_id,
                payload=clean_payload,
                prev_hash=prev_hash,
                hash=entry_hash,
            )
            self._audit.append(entry)
            return entry

    def list_audit_events(
        self,
        *,
        entity: str | None = None,
        entity_id: str | None = None,
    ) -> list[AuditEntry]:
        with self._lock:
            out: list[AuditEntry] = []
            for e in self._audit:
                if entity is not None and e.entity != entity:
                    continue
                if entity_id is not None and e.entity_id != entity_id:
                    continue
                out.append(e)
            return out

    def purge_demo_data(self) -> list[str]:
        with self._lock:
            app_ids = list(self._apps.keys())
            self._apps.clear()
            self._docs.clear()
            self._scores.clear()
            self._decisions.clear()
            self._drift_obs.clear()
            return app_ids

    def close(self) -> None:
        return None


class SqliteRepository:
    """Local SQLite repository (models/api.sqlite) for single-process dev without Postgres."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS officers (
                    id TEXT PRIMARY KEY,
                    email TEXT UNIQUE COLLATE NOCASE,
                    username TEXT,
                    full_name TEXT NOT NULL DEFAULT '',
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL,
                    active INTEGER NOT NULL DEFAULT 1,
                    must_change_password INTEGER NOT NULL DEFAULT 0,
                    password_changed_at TEXT,
                    failed_login_count INTEGER NOT NULL DEFAULT 0,
                    locked_until TEXT,
                    created_at TEXT NOT NULL,
                    last_login_at TEXT,
                    status TEXT NOT NULL DEFAULT 'active',
                    invited_at TEXT
                );

                CREATE TABLE IF NOT EXISTS user_tokens (
                    id TEXT PRIMARY KEY,
                    officer_id TEXT NOT NULL,
                    purpose TEXT NOT NULL,
                    token_hash TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    used_at TEXT,
                    created_at TEXT NOT NULL,
                    created_by TEXT,
                    FOREIGN KEY (officer_id) REFERENCES officers (id)
                );

                CREATE INDEX IF NOT EXISTS idx_user_tokens_hash
                    ON user_tokens (token_hash);

                CREATE TABLE IF NOT EXISTS revoked_tokens (
                    jti TEXT PRIMARY KEY,
                    officer_id TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    revoked_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS applications (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    application_id TEXT NOT NULL UNIQUE,
                    status TEXT NOT NULL,
                    full_name TEXT NOT NULL,
                    employer_name TEXT NOT NULL,
                    designation TEXT,
                    employment_years REAL NOT NULL,
                    declared_monthly_income INTEGER NOT NULL,
                    requested_loan_amount INTEGER NOT NULL,
                    loan_term_months INTEGER NOT NULL,
                    model_inputs_json TEXT NOT NULL,
                    client_reference TEXT,
                    created_by TEXT NOT NULL DEFAULT 'system',
                    assigned_to TEXT,
                    active_thread_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_applications_status_created
                    ON applications (status, created_at DESC, seq DESC);

                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    application_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    original_filename TEXT NOT NULL,
                    content_type TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    page_count INTEGER NOT NULL,
                    demo_marker_verified INTEGER NOT NULL,
                    content BLOB NOT NULL,
                    uploaded_by TEXT NOT NULL DEFAULT 'system',
                    uploaded_at TEXT NOT NULL,
                    enc_key_id TEXT,
                    enc_nonce BLOB,
                    enc_tag BLOB,
                    content_purged_at TEXT,
                    UNIQUE (application_id, version),
                    FOREIGN KEY (application_id) REFERENCES applications (application_id)
                );

                CREATE INDEX IF NOT EXISTS idx_documents_app_version
                    ON documents (application_id, version DESC);

                CREATE TABLE IF NOT EXISTS scores (
                    score_id TEXT PRIMARY KEY,
                    application_id TEXT NOT NULL,
                    document_id TEXT NOT NULL DEFAULT '',
                    document_version INTEGER NOT NULL,
                    document_sha256 TEXT NOT NULL,
                    graph_thread_id TEXT NOT NULL,
                    is_current INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    model_hash TEXT NOT NULL,
                    policy_version TEXT NOT NULL,
                    thresholds_json TEXT NOT NULL DEFAULT '{}',
                    input_coverage REAL,
                    score_status TEXT NOT NULL DEFAULT 'scored',
                    scored_at TEXT NOT NULL,
                    FOREIGN KEY (application_id) REFERENCES applications (application_id)
                );

                CREATE INDEX IF NOT EXISTS idx_scores_app_current
                    ON scores (application_id, is_current, scored_at DESC);

                CREATE TABLE IF NOT EXISTS decisions (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    decision_id TEXT NOT NULL UNIQUE,
                    application_id TEXT NOT NULL,
                    score_result_id TEXT NOT NULL DEFAULT '',
                    graph_thread_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    action TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    officer_id TEXT NOT NULL,
                    second_officer_id TEXT,
                    requires_second_review INTEGER NOT NULL,
                    pending_stage TEXT,
                    final_action TEXT,
                    first_review_json TEXT,
                    second_review_json TEXT,
                    audit_id TEXT,
                    decided_at TEXT NOT NULL,
                    FOREIGN KEY (application_id) REFERENCES applications (application_id)
                );

                CREATE INDEX IF NOT EXISTS idx_decisions_app_seq
                    ON decisions (application_id, seq DESC);

                CREATE TABLE IF NOT EXISTS audit_log (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    action TEXT NOT NULL,
                    entity TEXT NOT NULL,
                    entity_id TEXT NOT NULL,
                    request_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    hash TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS daily_usage (
                    day TEXT PRIMARY KEY,
                    score_runs INTEGER NOT NULL DEFAULT 0,
                    cap_hit_audited INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS drift_observations (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    id TEXT NOT NULL UNIQUE,
                    application_id TEXT NOT NULL,
                    score_result_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    calibrated_probability REAL NOT NULL,
                    zone TEXT NOT NULL,
                    inputs_json TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    @staticmethod
    def _row_to_officer(row: sqlite3.Row) -> OfficerRecord:
        return OfficerRecord(
            id=row["id"],
            email=row["email"] or "",
            username=row["username"],
            full_name=row["full_name"] or "",
            password_hash=row["password_hash"],
            role=row["role"],
            active=bool(row["active"]),
            must_change_password=bool(row["must_change_password"]),
            password_changed_at=row["password_changed_at"],
            failed_login_count=int(row["failed_login_count"]),
            locked_until=row["locked_until"],
            created_at=row["created_at"],
            last_login_at=row["last_login_at"],
            status=row["status"] if "status" in row.keys() and row["status"] else ("active" if row["active"] else "disabled"),
            invited_at=row["invited_at"] if "invited_at" in row.keys() else None,
        )

    @staticmethod
    def _row_to_app(row: sqlite3.Row) -> ApplicationRecord:
        return ApplicationRecord(
            application_id=row["application_id"],
            status=row["status"],
            full_name=row["full_name"],
            employer_name=row["employer_name"],
            designation=row["designation"],
            employment_years=float(row["employment_years"]),
            declared_monthly_income=int(row["declared_monthly_income"]),
            requested_loan_amount=int(row["requested_loan_amount"]),
            loan_term_months=int(row["loan_term_months"]),
            model_inputs=json.loads(row["model_inputs_json"]),
            client_reference=row["client_reference"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            created_by=row["created_by"],
            assigned_to=row["assigned_to"],
            active_thread_id=row["active_thread_id"],
            seq=int(row["seq"]),
        )

    @staticmethod
    def _row_to_doc(row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            document_id=row["document_id"],
            application_id=row["application_id"],
            version=int(row["version"]),
            original_filename=row["original_filename"],
            content_type=row["content_type"],
            size_bytes=int(row["size_bytes"]),
            sha256=row["sha256"],
            page_count=int(row["page_count"]),
            demo_marker_verified=bool(row["demo_marker_verified"]),
            uploaded_at=row["uploaded_at"],
            content=bytes(row["content"]),
            uploaded_by=row["uploaded_by"],
            enc_key_id=row["enc_key_id"],
            enc_nonce=bytes(row["enc_nonce"]) if row["enc_nonce"] is not None else None,
            enc_tag=bytes(row["enc_tag"]) if row["enc_tag"] is not None else None,
            content_purged_at=row["content_purged_at"],
        )

    @staticmethod
    def _row_to_score(row: sqlite3.Row) -> ScoreRecord:
        return ScoreRecord(
            score_id=row["score_id"],
            application_id=row["application_id"],
            document_version=int(row["document_version"]),
            document_sha256=row["document_sha256"],
            graph_thread_id=row["graph_thread_id"],
            is_current=bool(row["is_current"]),
            payload=json.loads(row["payload_json"]),
            model_hash=row["model_hash"],
            policy_version=row["policy_version"],
            scored_at=row["scored_at"],
            document_id=row["document_id"],
            thresholds=json.loads(row["thresholds_json"]) if row["thresholds_json"] else None,
            input_coverage=row["input_coverage"],
            score_status=row["score_status"] or "scored",
        )

    @staticmethod
    def _row_to_decision(row: sqlite3.Row) -> DecisionRecord:
        return DecisionRecord(
            decision_id=row["decision_id"],
            application_id=row["application_id"],
            graph_thread_id=row["graph_thread_id"],
            status=row["status"],
            action=row["action"],
            reason=row["reason"],
            officer_id=row["officer_id"],
            requires_second_review=bool(row["requires_second_review"]),
            pending_stage=row["pending_stage"],
            final_action=row["final_action"],
            first_review=json.loads(row["first_review_json"]) if row["first_review_json"] else None,
            second_review=json.loads(row["second_review_json"]) if row["second_review_json"] else None,
            audit_id=row["audit_id"],
            decided_at=row["decided_at"],
            score_result_id=row["score_result_id"],
            second_officer_id=row["second_officer_id"],
        )

    # --- Officers & auth ---
    def create_officer(self, officer: OfficerRecord) -> OfficerRecord:
        norm_email = normalize_and_validate_email(officer.email)
        with self._lock:
            try:
                self._conn.execute(
                    """
                    INSERT INTO officers (
                        id, email, username, full_name, password_hash, role, active,
                        must_change_password, password_changed_at,
                        failed_login_count, locked_until, created_at, last_login_at,
                        status, invited_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        officer.id,
                        norm_email,
                        officer.username,
                        officer.full_name,
                        officer.password_hash,
                        officer.role,
                        1 if officer.active else 0,
                        1 if officer.must_change_password else 0,
                        officer.password_changed_at,
                        officer.failed_login_count,
                        officer.locked_until,
                        officer.created_at,
                        officer.last_login_at,
                        officer.status,
                        officer.invited_at,
                    ),
                )
                self._conn.commit()
                return replace(officer, email=norm_email)
            except sqlite3.IntegrityError:
                self._conn.rollback()
                raise ConflictError("Officer already exists.") from None

    def get_officer_by_email(self, email: str) -> OfficerRecord | None:
        try:
            norm = normalize_and_validate_email(email)
        except ValueError:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM officers WHERE lower(email) = ?",
                (norm,),
            ).fetchone()
            return self._row_to_officer(row) if row is not None else None

    def get_officer_by_id(self, officer_id: str) -> OfficerRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM officers WHERE id = ?",
                (officer_id,),
            ).fetchone()
            return self._row_to_officer(row) if row is not None else None

    def list_officers(self) -> list[OfficerRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM officers ORDER BY created_at ASC, id ASC"
            ).fetchall()
            return [self._row_to_officer(r) for r in rows]

    def set_officer_email(self, officer_id: str, email: str) -> OfficerRecord:
        norm = normalize_and_validate_email(email)
        with self._lock:
            try:
                cur = self._conn.execute(
                    "UPDATE officers SET email = ? WHERE id = ?",
                    (norm, officer_id),
                )
                self._conn.commit()
            except sqlite3.IntegrityError:
                self._conn.rollback()
                raise ConflictError(f"Officer email {norm!r} already exists.") from None
            if cur.rowcount == 0:
                raise NotFoundError(f"Officer ID {officer_id!r} not found.")
            row = self._conn.execute("SELECT * FROM officers WHERE id = ?", (officer_id,)).fetchone()
            return self._row_to_officer(row)

    def deactivate_officer(self, email: str) -> OfficerRecord:
        norm = normalize_and_validate_email(email)
        with self._lock:
            cur = self._conn.execute(
                "UPDATE officers SET active = 0, status = 'disabled' WHERE lower(email) = ?",
                (norm,),
            )
            self._conn.commit()
            if cur.rowcount == 0:
                raise NotFoundError(f"Officer {norm!r} not found.")
            row = self._conn.execute(
                "SELECT * FROM officers WHERE lower(email) = ?",
                (norm,),
            ).fetchone()
            return self._row_to_officer(row)

    def update_officer_status(
        self,
        officer_id: str,
        *,
        status: str,
        active: bool,
    ) -> OfficerRecord:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE officers SET status = ?, active = ? WHERE id = ?",
                (status, 1 if active else 0, officer_id),
            )
            self._conn.commit()
            if cur.rowcount == 0:
                raise NotFoundError(f"Officer ID {officer_id!r} not found.")
            row = self._conn.execute("SELECT * FROM officers WHERE id = ?", (officer_id,)).fetchone()
            return self._row_to_officer(row)

    def update_officer_role(self, officer_id: str, *, role: str) -> OfficerRecord:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE officers SET role = ? WHERE id = ?",
                (role, officer_id),
            )
            self._conn.commit()
            if cur.rowcount == 0:
                raise NotFoundError(f"Officer ID {officer_id!r} not found.")
            row = self._conn.execute("SELECT * FROM officers WHERE id = ?", (officer_id,)).fetchone()
            return self._row_to_officer(row)

    def record_officer_login(self, officer_id: str, *, logged_in_at: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE officers SET last_login_at = ? WHERE id = ?",
                (logged_in_at, officer_id),
            )
            self._conn.commit()

    def create_user_token(self, token: UserTokenRecord) -> UserTokenRecord:
        with self._lock:
            self._conn.execute(
                """
                UPDATE user_tokens
                SET used_at = ?
                WHERE officer_id = ? AND purpose = ? AND used_at IS NULL
                """,
                (token.created_at, token.officer_id, token.purpose),
            )
            self._conn.execute(
                """
                INSERT INTO user_tokens (
                    id, officer_id, purpose, token_hash, expires_at, used_at, created_at, created_by
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    token.id,
                    token.officer_id,
                    token.purpose,
                    token.token_hash,
                    token.expires_at,
                    token.used_at,
                    token.created_at,
                    token.created_by,
                ),
            )
            self._conn.commit()
            return replace(token)

    def consume_user_token(
        self,
        *,
        token_hash: str,
        purpose: str,
        now_iso: str,
    ) -> UserTokenRecord | None:
        import hmac

        now_dt = _as_utc_dt(now_iso) or utc_now_dt()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM user_tokens WHERE token_hash = ? LIMIT 1",
                (token_hash,),
            ).fetchone()
            if row is None:
                return None
            if not hmac.compare_digest(str(row["token_hash"]), token_hash):
                return None
            if str(row["purpose"]) != purpose or row["used_at"] is not None:
                return None
            exp_dt = _as_utc_dt(row["expires_at"])
            if exp_dt is None or exp_dt <= now_dt:
                return None
            used_iso = now_dt.isoformat()
            self._conn.execute(
                "UPDATE user_tokens SET used_at = ? WHERE id = ? AND used_at IS NULL",
                (used_iso, row["id"]),
            )
            self._conn.commit()
            return UserTokenRecord(
                id=str(row["id"]),
                officer_id=str(row["officer_id"]),
                purpose=row["purpose"],  # type: ignore[arg-type]
                token_hash=str(row["token_hash"]),
                expires_at=str(row["expires_at"]),
                used_at=used_iso,
                created_at=str(row["created_at"]),
                created_by=row["created_by"],
            )

    def update_officer_password(
        self,
        email: str,
        password_hash: str,
        *,
        clear_must_change: bool = True,
        changed_at: datetime | None = None,
    ) -> OfficerRecord:
        norm = normalize_and_validate_email(email)
        ts_iso = (_as_utc_dt(changed_at) or utc_now_dt()).isoformat()
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE officers
                SET password_hash = ?,
                    failed_login_count = 0,
                    locked_until = NULL,
                    password_changed_at = ?,
                    must_change_password = CASE WHEN ? THEN 0 ELSE must_change_password END
                WHERE lower(email) = ?
                """,
                (password_hash, ts_iso, 1 if clear_must_change else 0, norm),
            )
            self._conn.commit()
            if cur.rowcount == 0:
                raise NotFoundError(f"Officer {norm!r} not found.")
            row = self._conn.execute(
                "SELECT * FROM officers WHERE lower(email) = ?",
                (norm,),
            ).fetchone()
            return self._row_to_officer(row)

    def record_failed_login(
        self,
        email: str,
        *,
        now: datetime,
        max_failures: int = 5,
        lock_minutes: int = 15,
    ) -> OfficerRecord | None:
        try:
            norm = normalize_and_validate_email(email)
        except ValueError:
            return None
        now_utc = _as_utc_dt(now) or utc_now_dt()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM officers WHERE lower(email) = ?",
                (norm,),
            ).fetchone()
            if row is None:
                return None
            count = int(row["failed_login_count"])
            locked_dt = _as_utc_dt(row["locked_until"])
            if locked_dt is not None and locked_dt <= now_utc:
                count = 0
                prev_locked = None
            else:
                prev_locked = row["locked_until"]
            count += 1
            new_locked = (
                (now_utc + timedelta(minutes=lock_minutes)).isoformat()
                if count >= max_failures
                else prev_locked
            )
            self._conn.execute(
                "UPDATE officers SET failed_login_count = ?, locked_until = ? WHERE id = ?",
                (count, new_locked, row["id"]),
            )
            self._conn.commit()
            updated = self._conn.execute("SELECT * FROM officers WHERE id = ?", (row["id"],)).fetchone()
            return self._row_to_officer(updated)

    def record_successful_login(self, officer_id: str, *, now: datetime) -> None:
        now_utc = _as_utc_dt(now) or utc_now_dt()
        with self._lock:
            self._conn.execute(
                """
                UPDATE officers
                SET failed_login_count = 0, locked_until = NULL, last_login_at = ?
                WHERE id = ?
                """,
                (now_utc.isoformat(), officer_id),
            )
            self._conn.commit()

    def revoke_token(self, *, jti: str, officer_id: str, expires_at: datetime) -> None:
        exp_utc = _as_utc_dt(expires_at) or utc_now_dt()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO revoked_tokens (jti, officer_id, expires_at, revoked_at)
                VALUES (?, ?, ?, ?)
                """,
                (jti, officer_id, exp_utc.isoformat(), utc_now_iso()),
            )
            self._conn.commit()

    def is_token_revoked(self, jti: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM revoked_tokens WHERE jti = ?",
                (jti,),
            ).fetchone()
            return row is not None

    def purge_expired_revocations(self, *, now: datetime) -> int:
        now_utc = _as_utc_dt(now) or utc_now_dt()
        with self._lock:
            rows = self._conn.execute("SELECT jti, expires_at FROM revoked_tokens").fetchall()
            expired = [
                r["jti"] for r in rows if (_as_utc_dt(r["expires_at"]) or now_utc) <= now_utc
            ]
            if expired:
                placeholders = ",".join("?" for _ in expired)
                self._conn.execute(
                    f"DELETE FROM revoked_tokens WHERE jti IN ({placeholders})",
                    expired,
                )
                self._conn.commit()
            return len(expired)

    # --- Applications, docs, scores, decisions ---
    def create_application(self, record: ApplicationRecord) -> ApplicationRecord:
        with self._lock:
            try:
                cur = self._conn.execute(
                    """
                    INSERT INTO applications (
                        application_id, status, full_name, employer_name, designation,
                        employment_years, declared_monthly_income, requested_loan_amount,
                        loan_term_months, model_inputs_json, client_reference, created_by,
                        active_thread_id, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record.application_id,
                        record.status,
                        record.full_name,
                        record.employer_name,
                        record.designation,
                        record.employment_years,
                        record.declared_monthly_income,
                        record.requested_loan_amount,
                        record.loan_term_months,
                        json.dumps(record.model_inputs, sort_keys=True),
                        record.client_reference,
                        record.created_by,
                        record.active_thread_id,
                        record.created_at,
                        record.updated_at,
                    ),
                )
                self._conn.commit()
                return replace(record, model_inputs=dict(record.model_inputs), seq=int(cur.lastrowid or 0))
            except sqlite3.IntegrityError:
                self._conn.rollback()
                raise ConflictError(f"Application {record.application_id} already exists.") from None

    def get_application(self, application_id: str) -> ApplicationRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM applications WHERE application_id = ?",
                (application_id,),
            ).fetchone()
            return self._row_to_app(row) if row is not None else None

    def list_applications(
        self,
        *,
        status: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[ApplicationRecord], int]:
        with self._lock:
            if status is not None:
                total_row = self._conn.execute(
                    "SELECT COUNT(*) FROM applications WHERE status = ?",
                    (status,),
                ).fetchone()
                rows = self._conn.execute(
                    """
                    SELECT * FROM applications
                    WHERE status = ?
                    ORDER BY created_at DESC, seq DESC
                    LIMIT ? OFFSET ?
                    """,
                    (status, limit, offset),
                ).fetchall()
            else:
                total_row = self._conn.execute("SELECT COUNT(*) FROM applications").fetchone()
                rows = self._conn.execute(
                    """
                    SELECT * FROM applications
                    ORDER BY created_at DESC, seq DESC
                    LIMIT ? OFFSET ?
                    """,
                    (limit, offset),
                ).fetchall()
            total = int(total_row[0]) if total_row else 0
            return [self._row_to_app(r) for r in rows], total

    def list_applications_enriched(
        self,
        *,
        status: str | None = None,
        statuses: tuple[str, ...] | None = None,
        q: str | None = None,
        zone: str | None = None,
        sort: str = "updated",
        limit: int = 20,
        offset: int = 0,
        visible_to_officer_id: str | None = None,
    ) -> tuple[list[ApplicationListRow], int]:
        q_norm = q.strip().lower() if q and q.strip() else None
        with self._lock:
            clauses: list[str] = []
            params: list[Any] = []
            if status is not None:
                clauses.append("a.status = ?")
                params.append(status)
            if statuses:
                placeholders = ", ".join("?" for _ in statuses)
                clauses.append(f"a.status IN ({placeholders})")
                params.extend(statuses)
            if visible_to_officer_id is not None:
                clauses.append("(a.created_by = ? OR a.assigned_to = ?)")
                params.extend([visible_to_officer_id, visible_to_officer_id])
            if q_norm is not None:
                like = f"%{q_norm}%"
                clauses.append("(lower(a.full_name) LIKE ? OR lower(COALESCE(a.client_reference, '')) LIKE ? OR lower(a.application_id) LIKE ?)")
                params.extend([like, like, like])
            if zone is not None:
                clauses.append(
                    "json_extract((SELECT sr.payload_json FROM scores sr WHERE sr.application_id = a.application_id AND sr.is_current = 1 ORDER BY sr.scored_at DESC LIMIT 1), '$.zone') = ?"
                )
                params.append(zone)
            where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
            order_sql = (
                "ORDER BY a.requested_loan_amount DESC, a.seq DESC"
                if sort == "amount"
                else "ORDER BY a.updated_at DESC, a.seq DESC"
            )
            total_row = self._conn.execute(
                f"SELECT COUNT(*) FROM applications a {where_sql}",
                tuple(params),
            ).fetchone()
            query_params = tuple([*params, limit, offset])
            rows = self._conn.execute(
                f"""
                SELECT a.*,
                       (SELECT MAX(d.version) FROM documents d WHERE d.application_id = a.application_id) AS latest_document_version,
                       (SELECT sr.payload_json FROM scores sr WHERE sr.application_id = a.application_id AND sr.is_current = 1 ORDER BY sr.scored_at DESC LIMIT 1) AS latest_score_json
                FROM applications a
                {where_sql}
                {order_sql}
                LIMIT ? OFFSET ?
                """,
                query_params,
            ).fetchall()
            total = int(total_row[0]) if total_row else 0
            out: list[ApplicationListRow] = []
            for r in rows:
                app_rec = self._row_to_app(r)
                latest_doc_ver = int(r["latest_document_version"]) if r["latest_document_version"] is not None else None
                raw_score = r["latest_score_json"]
                score_payload = json.loads(raw_score) if raw_score else None
                out.append(
                    ApplicationListRow(
                        record=app_rec,
                        latest_document_version=latest_doc_ver,
                        latest_zone=str(score_payload.get("zone")) if score_payload else None,
                        latest_recommendation=str(score_payload.get("recommendation")) if score_payload else None,
                        requires_second_review=bool(score_payload.get("requires_second_review"))
                        if score_payload
                        else None,
                    )
                )
            return out, total

    def add_document(self, application_id: str, doc: DocumentRecord) -> DocumentRecord:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM applications WHERE application_id = ?",
                (application_id,),
            ).fetchone()
            if row is None:
                raise NotFoundError(f"Application {application_id!r} not found.")
            current_status = row["status"]
            if "document_uploaded" not in ALLOWED_TRANSITIONS.get(current_status, ()):
                raise _invalid_state(
                    current_status,
                    "document_uploaded",
                    f"Cannot upload document while application is in status {current_status!r}.",
                )
            ver_row = self._conn.execute(
                "SELECT COALESCE(MAX(version), 0) FROM documents WHERE application_id = ?",
                (application_id,),
            ).fetchone()
            next_version = int(ver_row[0]) + 1 if ver_row else 1
            stored = replace(doc, version=next_version)
            self._conn.execute(
                """
                INSERT INTO documents (
                    document_id, application_id, version, original_filename,
                    content_type, size_bytes, sha256, page_count, demo_marker_verified,
                    content, uploaded_by, uploaded_at, enc_key_id, enc_nonce, enc_tag, content_purged_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    stored.document_id,
                    stored.application_id,
                    stored.version,
                    stored.original_filename,
                    stored.content_type,
                    stored.size_bytes,
                    stored.sha256,
                    stored.page_count,
                    1 if stored.demo_marker_verified else 0,
                    sqlite3.Binary(stored.content),
                    stored.uploaded_by,
                    stored.uploaded_at,
                    stored.enc_key_id,
                    sqlite3.Binary(stored.enc_nonce) if stored.enc_nonce is not None else None,
                    sqlite3.Binary(stored.enc_tag) if stored.enc_tag is not None else None,
                    stored.content_purged_at,
                ),
            )
            self._conn.execute(
                "UPDATE scores SET is_current = 0 WHERE application_id = ?",
                (application_id,),
            )
            self._conn.execute(
                """
                UPDATE applications
                SET status = 'document_uploaded', active_thread_id = NULL, updated_at = ?
                WHERE application_id = ?
                """,
                (stored.uploaded_at, application_id),
            )
            self._conn.commit()
            return stored

    def get_latest_document(self, application_id: str) -> DocumentRecord | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM documents
                WHERE application_id = ?
                ORDER BY version DESC
                LIMIT 1
                """,
                (application_id,),
            ).fetchone()
            return self._row_to_doc(row) if row is not None else None

    def get_document_by_version(self, application_id: str, version: int) -> DocumentRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE application_id = ? AND version = ? LIMIT 1",
                (application_id, version),
            ).fetchone()
            return self._row_to_doc(row) if row is not None else None

    def list_documents(self, application_id: str) -> list[DocumentRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM documents
                WHERE application_id = ?
                ORDER BY version ASC
                """,
                (application_id,),
            ).fetchall()
            return [self._row_to_doc(r) for r in rows]

    def assign_application(self, application_id: str, assigned_to: str | None) -> ApplicationRecord:
        now_iso = utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                "UPDATE applications SET assigned_to = ?, updated_at = ? WHERE application_id = ?",
                (assigned_to, now_iso, application_id),
            )
            self._conn.commit()
            if cur.rowcount == 0:
                raise NotFoundError(f"Application {application_id!r} not found.")
            row = self._conn.execute(
                "SELECT * FROM applications WHERE application_id = ?",
                (application_id,),
            ).fetchone()
            return self._row_to_app(row)

    def delete_document_version(self, application_id: str, version: int) -> DocumentRecord:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE application_id = ? AND version = ?",
                (application_id, version),
            ).fetchone()
            if row is None:
                raise NotFoundError(f"Document v{version} for {application_id!r} not found.")
            rec = self._row_to_doc(row)
            self._conn.execute(
                "DELETE FROM documents WHERE application_id = ? AND version = ?",
                (application_id, version),
            )
            self._conn.commit()
            return rec

    def delete_application(self, application_id: str) -> ApplicationRecord:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM applications WHERE application_id = ?",
                (application_id,),
            ).fetchone()
            if row is None:
                raise NotFoundError(f"Application {application_id!r} not found.")
            rec = self._row_to_app(row)
            self._conn.execute("DELETE FROM drift_observations WHERE application_id = ?", (application_id,))
            self._conn.execute("DELETE FROM decisions WHERE application_id = ?", (application_id,))
            self._conn.execute("DELETE FROM scores WHERE application_id = ?", (application_id,))
            self._conn.execute("DELETE FROM documents WHERE application_id = ?", (application_id,))
            self._conn.execute("DELETE FROM applications WHERE application_id = ?", (application_id,))
            self._conn.commit()
            return rec

    def purge_expired_documents(
        self, *, older_than: datetime, now: datetime
    ) -> list[tuple[str, str, int]]:
        cutoff = _as_utc_dt(older_than) or utc_now_dt()
        now_iso = (_as_utc_dt(now) or utc_now_dt()).isoformat()
        purged: list[tuple[str, str, int]] = []
        with self._lock:
            rows = self._conn.execute(
                "SELECT document_id, application_id, version, uploaded_at FROM documents WHERE content_purged_at IS NULL"
            ).fetchall()
            for r in rows:
                up_dt = _as_utc_dt(r["uploaded_at"])
                if up_dt is not None and up_dt < cutoff:
                    self._conn.execute(
                        """
                        UPDATE documents
                        SET content = ?, enc_key_id = NULL, enc_nonce = NULL, enc_tag = NULL, content_purged_at = ?
                        WHERE document_id = ?
                        """,
                        (sqlite3.Binary(b""), now_iso, r["document_id"]),
                    )
                    purged.append((str(r["document_id"]), str(r["application_id"]), int(r["version"])))
            self._conn.commit()
        return purged

    def claim_for_scoring(
        self,
        application_id: str,
        *,
        allow_rescore: bool = False,
        now: datetime | None = None,
        daily_limit: int = 0,
        actor: str = "system",
        request_id: str = "-",
    ) -> tuple[ApplicationRecord, str]:
        with self._lock:
            now_dt = _as_utc_dt(now) or utc_now_dt()
            day_key = now_dt.date().isoformat()
            row = self._conn.execute(
                "SELECT * FROM applications WHERE application_id = ?",
                (application_id,),
            ).fetchone()
            if row is None:
                raise NotFoundError(f"Application {application_id!r} not found.")
            current_status = row["status"]
            if current_status == "scoring":
                raise ConflictError(
                    "Application is already being scored.",
                    details={
                        "current_status": "scoring",
                        "allowed_next_states": list(ALLOWED_TRANSITIONS["scoring"]),
                    },
                )
            doc_row = self._conn.execute(
                "SELECT 1 FROM documents WHERE application_id = ? LIMIT 1",
                (application_id,),
            ).fetchone()
            if doc_row is None:
                raise _invalid_state(
                    current_status,
                    "scoring",
                    "Cannot score application before a salary slip document is uploaded.",
                )
            allowed_sources = ("document_uploaded", "pending_review") if allow_rescore else ("document_uploaded",)
            if current_status not in allowed_sources:
                raise _invalid_state(
                    current_status,
                    "scoring",
                    f"Cannot score application in status {current_status!r}.",
                )
            now_iso = now_dt.isoformat()
            if daily_limit > 0:
                du = self._conn.execute(
                    "SELECT score_runs, cap_hit_audited FROM daily_usage WHERE day = ?",
                    (day_key,),
                ).fetchone()
                used = int(du["score_runs"]) if du is not None else 0
                cap_audited = bool(du["cap_hit_audited"]) if du is not None else False
                if used >= daily_limit:
                    if not cap_audited:
                        self._conn.execute(
                            """
                            INSERT INTO daily_usage (day, score_runs, cap_hit_audited, updated_at)
                            VALUES (?, ?, 1, ?)
                            ON CONFLICT(day) DO UPDATE SET cap_hit_audited = 1, updated_at = excluded.updated_at
                            """,
                            (day_key, used, now_iso),
                        )
                        self._conn.commit()
                        self.append_audit_event(
                            actor=actor,
                            action="daily_cap_hit",
                            entity="daily_usage",
                            entity_id=day_key,
                            request_id=request_id,
                            payload={"day": day_key, "limit": daily_limit, "used": used},
                            ts=now_dt,
                        )
                    raise DailyQuotaReachedError()
                self._conn.execute(
                    """
                    INSERT INTO daily_usage (day, score_runs, cap_hit_audited, updated_at)
                    VALUES (?, 1, 0, ?)
                    ON CONFLICT(day) DO UPDATE SET
                        score_runs = daily_usage.score_runs + 1,
                        updated_at = excluded.updated_at
                    """,
                    (day_key, now_iso),
                )
            placeholders = ",".join("?" for _ in allowed_sources)
            cur = self._conn.execute(
                f"""
                UPDATE applications
                SET status = 'scoring', updated_at = ?
                WHERE application_id = ? AND status IN ({placeholders})
                """,
                (now_iso, application_id, *allowed_sources),
            )
            self._conn.commit()
            if cur.rowcount == 0:
                raise ConflictError(
                    "Application status changed concurrently; retry or refresh.",
                    details={"current_status": current_status},
                )
            updated = self._conn.execute(
                "SELECT * FROM applications WHERE application_id = ?",
                (application_id,),
            ).fetchone()
            return self._row_to_app(updated), current_status

    def save_drift_observation(self, obs: DriftObservationRecord) -> DriftObservationRecord:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO drift_observations (
                    id, application_id, score_result_id, created_at, calibrated_probability, zone, inputs_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    obs.observation_id,
                    obs.application_id,
                    obs.score_result_id,
                    obs.created_at,
                    float(obs.calibrated_probability),
                    obs.zone,
                    json.dumps(obs.inputs, ensure_ascii=False),
                ),
            )
            self._conn.commit()
            return replace(obs, inputs=dict(obs.inputs))

    def list_drift_observations(self, *, limit: int = 5000) -> list[DriftObservationRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, application_id, score_result_id, created_at, calibrated_probability, zone, inputs_json
                FROM drift_observations
                ORDER BY seq DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            return [
                DriftObservationRecord(
                    observation_id=str(r["id"]),
                    application_id=str(r["application_id"]),
                    score_result_id=str(r["score_result_id"]),
                    created_at=str(r["created_at"]),
                    calibrated_probability=float(r["calibrated_probability"]),
                    zone=str(r["zone"]),
                    inputs=json.loads(r["inputs_json"]),
                )
                for r in reversed(rows)
            ]

    def release_scoring_claim(
        self,
        application_id: str,
        restore_status: str,
        *,
        now: datetime | None = None,
    ) -> None:
        now_iso = (_as_utc_dt(now) or utc_now_dt()).isoformat()
        with self._lock:
            self._conn.execute(
                """
                UPDATE applications
                SET status = ?, updated_at = ?
                WHERE application_id = ? AND status = 'scoring'
                """,
                (restore_status, now_iso, application_id),
            )
            self._conn.commit()

    def recover_stale_scoring_claims(
        self,
        *,
        stale_before: datetime,
        now: datetime | None = None,
    ) -> list[str]:
        cutoff = _as_utc_dt(stale_before) or utc_now_dt()
        now_dt = _as_utc_dt(now) or utc_now_dt()
        recovered: list[str] = []
        with self._lock:
            rows = self._conn.execute(
                "SELECT application_id, updated_at FROM applications WHERE status = 'scoring'"
            ).fetchall()
            for r in rows:
                upd = _as_utc_dt(str(r["updated_at"]))
                if upd is not None and upd <= cutoff:
                    recovered.append(str(r["application_id"]))
            for app_id in recovered:
                self._conn.execute(
                    """
                    UPDATE applications
                    SET status = 'document_uploaded', updated_at = ?
                    WHERE application_id = ? AND status = 'scoring'
                    """,
                    (now_dt.isoformat(), app_id),
                )
            if recovered:
                self._conn.commit()
        for app_id in recovered:
            self.append_audit_event(
                actor="system",
                action="score_stale_recovered",
                entity="application",
                entity_id=app_id,
                request_id=f"stale-{uuid.uuid4().hex[:8]}",
                payload={"code": "scoring_stale_timeout", "stale_before": cutoff.isoformat()},
                ts=now_dt,
            )
        return recovered

    def get_last_score_error(self, application_id: str) -> str | None:
        app = self.get_application(application_id)
        if app is None:
            return None
        events = self.list_audit_events(entity="application", entity_id=application_id)
        return _resolve_last_score_error(app.status, events)

    def save_score_result(
        self,
        application_id: str,
        score: ScoreRecord,
        *,
        new_status: str = "pending_review",
    ) -> ScoreRecord:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM applications WHERE application_id = ?",
                (application_id,),
            ).fetchone()
            if row is None:
                raise NotFoundError(f"Application {application_id!r} not found.")
            current_status = row["status"]
            if new_status not in ALLOWED_TRANSITIONS.get(current_status, ()):
                raise _invalid_state(
                    current_status,
                    new_status,
                    f"Cannot transition from {current_status!r} to {new_status!r}.",
                )
            self._conn.execute(
                "UPDATE scores SET is_current = 0 WHERE application_id = ?",
                (application_id,),
            )
            self._conn.execute(
                """
                INSERT INTO scores (
                    score_id, application_id, document_id, document_version, document_sha256,
                    graph_thread_id, is_current, payload_json, model_hash,
                    policy_version, thresholds_json, input_coverage, score_status, scored_at
                ) VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    score.score_id,
                    score.application_id,
                    score.document_id,
                    score.document_version,
                    score.document_sha256,
                    score.graph_thread_id,
                    json.dumps(score.payload, ensure_ascii=False),
                    score.model_hash,
                    score.policy_version,
                    json.dumps(score.thresholds or {}, ensure_ascii=False),
                    score.input_coverage,
                    score.score_status,
                    score.scored_at,
                ),
            )
            self._conn.execute(
                """
                UPDATE applications
                SET status = ?, active_thread_id = ?, updated_at = ?
                WHERE application_id = ?
                """,
                (new_status, score.graph_thread_id, score.scored_at, application_id),
            )
            self._conn.commit()
            return replace(
                score,
                is_current=True,
                payload=dict(score.payload),
                thresholds=dict(score.thresholds) if score.thresholds else None,
            )

    def get_score_result(self, application_id: str) -> ScoreRecord | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM scores
                WHERE application_id = ? AND is_current = 1
                ORDER BY scored_at DESC
                LIMIT 1
                """,
                (application_id,),
            ).fetchone()
            return self._row_to_score(row) if row is not None else None

    def update_status(self, application_id: str, new_status: str) -> ApplicationRecord:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM applications WHERE application_id = ?",
                (application_id,),
            ).fetchone()
            if row is None:
                raise NotFoundError(f"Application {application_id!r} not found.")
            current_status = row["status"]
            if new_status not in ALLOWED_TRANSITIONS.get(current_status, ()):
                raise _invalid_state(
                    current_status,
                    new_status,
                    f"Invalid status transition from {current_status!r} to {new_status!r}.",
                )
            now = utc_now_iso()
            self._conn.execute(
                "UPDATE applications SET status = ?, updated_at = ? WHERE application_id = ?",
                (new_status, now, application_id),
            )
            self._conn.commit()
            updated = self._conn.execute(
                "SELECT * FROM applications WHERE application_id = ?",
                (application_id,),
            ).fetchone()
            return self._row_to_app(updated)

    def save_decision(
        self,
        application_id: str,
        decision: DecisionRecord,
        *,
        new_status: str,
    ) -> DecisionRecord:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM applications WHERE application_id = ?",
                (application_id,),
            ).fetchone()
            if row is None:
                raise NotFoundError(f"Application {application_id!r} not found.")
            current_status = row["status"]
            if current_status not in ("pending_review", "awaiting_second_review"):
                raise _invalid_state(
                    current_status,
                    new_status,
                    f"Cannot record decision while application is in status {current_status!r}.",
                )
            if new_status not in ALLOWED_TRANSITIONS.get(current_status, ()):
                raise _invalid_state(
                    current_status,
                    new_status,
                    f"Invalid status transition from {current_status!r} to {new_status!r}.",
                )
            self._conn.execute(
                """
                INSERT INTO decisions (
                    decision_id, application_id, score_result_id, graph_thread_id, status, action,
                    reason, officer_id, second_officer_id, requires_second_review, pending_stage,
                    final_action, first_review_json, second_review_json,
                    audit_id, decided_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    decision.decision_id,
                    decision.application_id,
                    decision.score_result_id,
                    decision.graph_thread_id,
                    new_status,
                    decision.action,
                    decision.reason,
                    decision.officer_id,
                    decision.second_officer_id,
                    1 if decision.requires_second_review else 0,
                    decision.pending_stage,
                    decision.final_action,
                    json.dumps(decision.first_review) if decision.first_review else None,
                    json.dumps(decision.second_review) if decision.second_review else None,
                    decision.audit_id,
                    decision.decided_at,
                ),
            )
            self._conn.execute(
                "UPDATE applications SET status = ?, updated_at = ? WHERE application_id = ?",
                (new_status, decision.decided_at, application_id),
            )
            self._conn.commit()
            return replace(
                decision,
                status=new_status,
                first_review=dict(decision.first_review) if decision.first_review else None,
                second_review=dict(decision.second_review) if decision.second_review else None,
            )

    def get_latest_decision(self, application_id: str) -> DecisionRecord | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM decisions
                WHERE application_id = ?
                ORDER BY seq DESC
                LIMIT 1
                """,
                (application_id,),
            ).fetchone()
            return self._row_to_decision(row) if row is not None else None

    def append_audit_event(
        self,
        *,
        actor: str,
        action: str,
        entity: str,
        entity_id: str,
        request_id: str,
        payload: dict[str, Any],
        ts: datetime | None = None,
    ) -> AuditEntry:
        clean_payload = sanitize_audit_payload(payload)
        ts_str = canonical_audit_ts(ts or utc_now_dt())
        with self._lock:
            prev_row = self._conn.execute(
                "SELECT hash FROM audit_log ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            prev_hash = str(prev_row["hash"]) if prev_row is not None else GENESIS_HASH
            entry_hash = compute_audit_hash(
                prev_hash,
                ts=ts_str,
                actor=actor,
                action=action,
                entity=entity,
                entity_id=entity_id,
                request_id=request_id,
                payload=clean_payload,
            )
            cur = self._conn.execute(
                """
                INSERT INTO audit_log (ts, actor, action, entity, entity_id, request_id, payload_json, prev_hash, hash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts_str,
                    actor,
                    action,
                    entity,
                    entity_id,
                    request_id,
                    json.dumps(clean_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False),
                    prev_hash,
                    entry_hash,
                ),
            )
            self._conn.commit()
            return AuditEntry(
                seq=int(cur.lastrowid or 0),
                ts=ts_str,
                actor=actor,
                action=action,
                entity=entity,
                entity_id=entity_id,
                request_id=request_id,
                payload=clean_payload,
                prev_hash=prev_hash,
                hash=entry_hash,
            )

    def list_audit_events(
        self,
        *,
        entity: str | None = None,
        entity_id: str | None = None,
    ) -> list[AuditEntry]:
        with self._lock:
            clauses: list[str] = []
            params: list[Any] = []
            if entity is not None:
                clauses.append("entity = ?")
                params.append(entity)
            if entity_id is not None:
                clauses.append("entity_id = ?")
                params.append(entity_id)
            where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
            rows = self._conn.execute(
                f"SELECT * FROM audit_log {where} ORDER BY seq ASC",
                params,
            ).fetchall()
            return [
                AuditEntry(
                    seq=int(r["seq"]),
                    ts=str(r["ts"]),
                    actor=str(r["actor"]),
                    action=str(r["action"]),
                    entity=str(r["entity"]),
                    entity_id=str(r["entity_id"]),
                    request_id=str(r["request_id"]),
                    payload=json.loads(r["payload_json"]),
                    prev_hash=str(r["prev_hash"]),
                    hash=str(r["hash"]),
                )
                for r in rows
            ]

    def purge_demo_data(self) -> list[str]:
        with self._lock:
            app_rows = self._conn.execute("SELECT application_id FROM applications").fetchall()
            app_ids = [str(r["application_id"]) for r in app_rows]
            self._conn.execute("DELETE FROM drift_observations")
            self._conn.execute("DELETE FROM decisions")
            self._conn.execute("DELETE FROM scores")
            self._conn.execute("DELETE FROM documents")
            self._conn.execute("DELETE FROM applications")
            self._conn.commit()
            return app_ids

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class PostgresRepository:
    """Pooled Neon Postgres repository scoped to a validated schema (`app`, `test_*`, `smoke_*`)."""

    def __init__(
        self,
        *,
        pool: Any,
        schema: str = "app",
        owns_pool: bool = False,
    ) -> None:
        self.schema = validate_schema_name(schema)
        self._pool = pool
        self._owns_pool = owns_pool
        self._audit_lock_key = zlib.crc32(f"lendsense_audit:{self.schema}".encode("utf-8")) & 0x7FFFFFFF

    def _run_with_conn_retry(self, fn: Callable[[psycopg.Connection[Any]], T]) -> T:
        """Acquire a pooled connection and retry once on closed-connection errors before commit."""
        for attempt in range(2):
            try:
                with self._pool.connection() as conn:
                    conn.row_factory = dict_row
                    if getattr(conn, "closed", False) or getattr(conn, "broken", False):
                        with suppress(Exception):
                            conn.close()
                        raise psycopg.OperationalError("Pooled connection was already closed.")
                    try:
                        return fn(conn)
                    except Exception as exc:
                        if attempt == 0 and is_connection_closed_error(exc):
                            with suppress(Exception):
                                conn.close()
                            raise _RetryableClosedConn() from exc
                        raise
            except _RetryableClosedConn:
                continue
            except Exception as exc:
                if attempt == 0 and is_connection_closed_error(exc):
                    continue
                if isinstance(exc, (NotFoundError, ConflictError, InvalidStateError, ValueError)):
                    raise
                safe_msg = redact_db_secrets(str(exc))
                raise DatabaseConnectionError(
                    f"Postgres repository error ({type(exc).__name__}): {safe_msg}"
                ) from None
        raise DatabaseConnectionError("Postgres repository retry exhausted.")

    @staticmethod
    def _row_to_officer(row: dict[str, Any]) -> OfficerRecord:
        return OfficerRecord(
            id=str(row["id"]),
            email=str(row.get("email") or ""),
            username=str(row["username"]) if row.get("username") is not None else None,
            full_name=str(row.get("full_name") or ""),
            password_hash=str(row["password_hash"]),
            role=str(row["role"]),
            active=bool(row["active"]),
            must_change_password=bool(row.get("must_change_password", False)),
            password_changed_at=(
                _as_utc_dt(row["password_changed_at"]).isoformat()
                if row.get("password_changed_at")
                else None
            ),
            failed_login_count=int(row["failed_login_count"]),
            locked_until=_as_utc_dt(row["locked_until"]).isoformat() if row["locked_until"] else None,
            created_at=_as_utc_dt(row["created_at"]).isoformat() if row["created_at"] else utc_now_iso(),
            last_login_at=_as_utc_dt(row["last_login_at"]).isoformat() if row["last_login_at"] else None,
            status=str(row.get("status") or ("active" if row.get("active", True) else "disabled")),
            invited_at=_as_utc_dt(row["invited_at"]).isoformat() if row.get("invited_at") else None,
        )

    @staticmethod
    def _row_to_app(row: dict[str, Any]) -> ApplicationRecord:
        mi = row["model_inputs"]
        if isinstance(mi, str):
            mi = json.loads(mi)
        return ApplicationRecord(
            application_id=str(row["id"]),
            status=str(row["status"]),
            full_name=str(row["full_name"]),
            employer_name=str(row["employer_name"]),
            designation=str(row["designation"]) if row["designation"] is not None else None,
            employment_years=float(row["employment_years"]),
            declared_monthly_income=int(row["declared_monthly_income"]),
            requested_loan_amount=int(row["requested_loan_amount"]),
            loan_term_months=int(row["loan_term_months"]),
            model_inputs=dict(mi or {}),
            client_reference=str(row["client_reference"]) if row["client_reference"] is not None else None,
            created_at=_as_utc_dt(row["created_at"]).isoformat() if row["created_at"] else utc_now_iso(),
            updated_at=_as_utc_dt(row["updated_at"]).isoformat() if row["updated_at"] else utc_now_iso(),
            created_by=str(row["created_by"]),
            assigned_to=str(row["assigned_to"]) if row.get("assigned_to") is not None else None,
            active_thread_id=str(row["active_thread_id"]) if row.get("active_thread_id") is not None else None,
            seq=int(row["seq"]),
        )

    @staticmethod
    def _row_to_doc(row: dict[str, Any]) -> DocumentRecord:
        return DocumentRecord(
            document_id=str(row["id"]),
            application_id=str(row["application_id"]),
            version=int(row["version"]),
            original_filename=str(row["filename_sanitized"]),
            content_type="application/pdf",
            size_bytes=int(row["size_bytes"]),
            sha256=str(row["sha256"]),
            page_count=int(row["page_count"]),
            demo_marker_verified=bool(row["demo_marker_verified"]),
            uploaded_at=_as_utc_dt(row["uploaded_at"]).isoformat() if row["uploaded_at"] else utc_now_iso(),
            content=bytes(row["content"]),
            uploaded_by=str(row["uploaded_by"]),
            enc_key_id=str(row["enc_key_id"]) if row.get("enc_key_id") is not None else None,
            enc_nonce=bytes(row["enc_nonce"]) if row.get("enc_nonce") is not None else None,
            enc_tag=bytes(row["enc_tag"]) if row.get("enc_tag") is not None else None,
            content_purged_at=_as_utc_dt(row["content_purged_at"]).isoformat()
            if row.get("content_purged_at")
            else None,
        )

    @staticmethod
    def _row_to_score(row: dict[str, Any]) -> ScoreRecord:
        payload = row["payload"]
        if isinstance(payload, str):
            payload = json.loads(payload)
        thresholds = row["thresholds"]
        if isinstance(thresholds, str):
            thresholds = json.loads(thresholds)
        return ScoreRecord(
            score_id=str(row["id"]),
            application_id=str(row["application_id"]),
            document_id=str(row["document_id"]),
            document_version=int(payload.get("document_version", 1)),
            document_sha256=str(payload.get("document_sha256", "")),
            graph_thread_id=str(row["graph_thread_id"]),
            is_current=bool(row["is_current"]),
            payload=dict(payload),
            model_hash=str(row["model_sha256"]),
            policy_version=str(row["policy_version"]),
            thresholds=dict(thresholds) if thresholds else None,
            input_coverage=float(row["input_coverage"]) if row.get("input_coverage") is not None else None,
            score_status=str(row["score_status"] or "scored"),
            scored_at=_as_utc_dt(row["created_at"]).isoformat() if row["created_at"] else str(payload.get("scored_at", "")),
        )

    @staticmethod
    def _row_to_decision(row: dict[str, Any]) -> DecisionRecord:
        fr = row["first_review"]
        if isinstance(fr, str):
            fr = json.loads(fr)
        sr = row["second_review"]
        if isinstance(sr, str):
            sr = json.loads(sr)
        return DecisionRecord(
            decision_id=str(row["id"]),
            application_id=str(row["application_id"]),
            score_result_id=str(row["score_result_id"]),
            graph_thread_id=str(row["graph_thread_id"]),
            status=str(row["status_after"]),
            action=str(row["action"]),
            reason=str(row["reason"]),
            officer_id=str(row["officer_id"]),
            second_officer_id=str(row["second_officer_id"]) if row["second_officer_id"] is not None else None,
            requires_second_review=bool(row["requires_second_review"]),
            pending_stage=str(row["pending_stage"]) if row["pending_stage"] is not None else None,
            final_action=str(row["final_action"]) if row["final_action"] is not None else None,
            first_review=dict(fr) if fr else None,
            second_review=dict(sr) if sr else None,
            audit_id=str(row["audit_id"]) if row["audit_id"] is not None else None,
            decided_at=_as_utc_dt(row["created_at"]).isoformat() if row["created_at"] else utc_now_iso(),
        )

    # --- Officers & auth ---
    def create_officer(self, officer: OfficerRecord) -> OfficerRecord:
        s = self.schema
        norm_email = normalize_and_validate_email(officer.email)

        def _op(conn: psycopg.Connection[Any]) -> OfficerRecord:
            try:
                with conn.transaction():
                    row = conn.execute(
                        f"""
                        INSERT INTO {s}.officers (
                            id, email, username, full_name, password_hash, role, active,
                            must_change_password, password_changed_at,
                            failed_login_count, locked_until, created_at, last_login_at,
                            status, invited_at
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        RETURNING *
                        """,
                        (
                            officer.id,
                            norm_email,
                            officer.username,
                            officer.full_name,
                            officer.password_hash,
                            officer.role,
                            officer.active,
                            officer.must_change_password,
                            _as_utc_dt(officer.password_changed_at),
                            officer.failed_login_count,
                            _as_utc_dt(officer.locked_until),
                            _as_utc_dt(officer.created_at) or utc_now_dt(),
                            _as_utc_dt(officer.last_login_at),
                            officer.status,
                            _as_utc_dt(officer.invited_at),
                        ),
                    ).fetchone()
                assert row is not None
                return self._row_to_officer(row)
            except psycopg.errors.UniqueViolation:
                raise ConflictError("Officer already exists.") from None

        return self._run_with_conn_retry(_op)

    def get_officer_by_email(self, email: str) -> OfficerRecord | None:
        s = self.schema
        try:
            norm = normalize_and_validate_email(email)
        except ValueError:
            return None

        def _op(conn: psycopg.Connection[Any]) -> OfficerRecord | None:
            row = conn.execute(
                f"SELECT * FROM {s}.officers WHERE lower(email) = %s",
                (norm,),
            ).fetchone()
            return self._row_to_officer(row) if row is not None else None

        return self._run_with_conn_retry(_op)

    def get_officer_by_id(self, officer_id: str) -> OfficerRecord | None:
        s = self.schema

        def _op(conn: psycopg.Connection[Any]) -> OfficerRecord | None:
            row = conn.execute(
                f"SELECT * FROM {s}.officers WHERE id = %s",
                (officer_id,),
            ).fetchone()
            return self._row_to_officer(row) if row is not None else None

        return self._run_with_conn_retry(_op)

    def list_officers(self) -> list[OfficerRecord]:
        s = self.schema

        def _op(conn: psycopg.Connection[Any]) -> list[OfficerRecord]:
            rows = conn.execute(
                f"SELECT * FROM {s}.officers ORDER BY created_at ASC, id ASC"
            ).fetchall()
            return [self._row_to_officer(r) for r in rows]

        return self._run_with_conn_retry(_op)

    def set_officer_email(self, officer_id: str, email: str) -> OfficerRecord:
        s = self.schema
        norm = normalize_and_validate_email(email)

        def _op(conn: psycopg.Connection[Any]) -> OfficerRecord:
            try:
                with conn.transaction():
                    row = conn.execute(
                        f"""
                        UPDATE {s}.officers
                        SET email = %s
                        WHERE id = %s
                        RETURNING *
                        """,
                        (norm, officer_id),
                    ).fetchone()
            except psycopg.errors.UniqueViolation:
                raise ConflictError(f"Officer email {norm!r} already exists.") from None
            if row is None:
                raise NotFoundError(f"Officer ID {officer_id!r} not found.")
            return self._row_to_officer(row)

        return self._run_with_conn_retry(_op)

    def deactivate_officer(self, email: str) -> OfficerRecord:
        s = self.schema
        norm = normalize_and_validate_email(email)

        def _op(conn: psycopg.Connection[Any]) -> OfficerRecord:
            with conn.transaction():
                row = conn.execute(
                    f"""
                    UPDATE {s}.officers
                    SET active = FALSE, status = 'disabled'
                    WHERE lower(email) = %s
                    RETURNING *
                    """,
                    (norm,),
                ).fetchone()
            if row is None:
                raise NotFoundError(f"Officer {norm!r} not found.")
            return self._row_to_officer(row)

        return self._run_with_conn_retry(_op)

    def update_officer_status(
        self,
        officer_id: str,
        *,
        status: str,
        active: bool,
    ) -> OfficerRecord:
        s = self.schema

        def _op(conn: psycopg.Connection[Any]) -> OfficerRecord:
            with conn.transaction():
                row = conn.execute(
                    f"""
                    UPDATE {s}.officers
                    SET status = %s, active = %s
                    WHERE id = %s
                    RETURNING *
                    """,
                    (status, active, officer_id),
                ).fetchone()
            if row is None:
                raise NotFoundError(f"Officer ID {officer_id!r} not found.")
            return self._row_to_officer(row)

        return self._run_with_conn_retry(_op)

    def update_officer_role(self, officer_id: str, *, role: str) -> OfficerRecord:
        s = self.schema

        def _op(conn: psycopg.Connection[Any]) -> OfficerRecord:
            with conn.transaction():
                row = conn.execute(
                    f"""
                    UPDATE {s}.officers
                    SET role = %s
                    WHERE id = %s
                    RETURNING *
                    """,
                    (role, officer_id),
                ).fetchone()
            if row is None:
                raise NotFoundError(f"Officer ID {officer_id!r} not found.")
            return self._row_to_officer(row)

        return self._run_with_conn_retry(_op)

    def record_officer_login(self, officer_id: str, *, logged_in_at: str) -> None:
        s = self.schema
        dt = _as_utc_dt(logged_in_at) or utc_now_dt()

        def _op(conn: psycopg.Connection[Any]) -> None:
            with conn.transaction():
                conn.execute(
                    f"UPDATE {s}.officers SET last_login_at = %s WHERE id = %s",
                    (dt, officer_id),
                )

        self._run_with_conn_retry(_op)

    def create_user_token(self, token: UserTokenRecord) -> UserTokenRecord:
        s = self.schema
        created_dt = _as_utc_dt(token.created_at) or utc_now_dt()
        expires_dt = _as_utc_dt(token.expires_at) or utc_now_dt()

        def _op(conn: psycopg.Connection[Any]) -> UserTokenRecord:
            with conn.transaction():
                conn.execute(
                    f"""
                    UPDATE {s}.user_tokens
                    SET used_at = %s
                    WHERE officer_id = %s AND purpose = %s AND used_at IS NULL
                    """,
                    (created_dt, token.officer_id, token.purpose),
                )
                conn.execute(
                    f"""
                    INSERT INTO {s}.user_tokens (
                        id, officer_id, purpose, token_hash, expires_at, used_at, created_at, created_by
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        token.id,
                        token.officer_id,
                        token.purpose,
                        token.token_hash,
                        expires_dt,
                        _as_utc_dt(token.used_at),
                        created_dt,
                        token.created_by,
                    ),
                )
            return replace(token)

        return self._run_with_conn_retry(_op)

    def consume_user_token(
        self,
        *,
        token_hash: str,
        purpose: str,
        now_iso: str,
    ) -> UserTokenRecord | None:
        import hmac

        s = self.schema
        now_dt = _as_utc_dt(now_iso) or utc_now_dt()

        def _op(conn: psycopg.Connection[Any]) -> UserTokenRecord | None:
            with conn.transaction():
                row = conn.execute(
                    f"""
                    SELECT * FROM {s}.user_tokens
                    WHERE token_hash = %s
                    LIMIT 1
                    FOR UPDATE
                    """,
                    (token_hash,),
                ).fetchone()
                if row is None:
                    return None
                if not hmac.compare_digest(str(row["token_hash"]), token_hash):
                    return None
                if str(row["purpose"]) != purpose or row["used_at"] is not None:
                    return None
                exp_dt = _as_utc_dt(row["expires_at"])
                if exp_dt is None or exp_dt <= now_dt:
                    return None
                conn.execute(
                    f"UPDATE {s}.user_tokens SET used_at = %s WHERE id = %s AND used_at IS NULL",
                    (now_dt, row["id"]),
                )
                return UserTokenRecord(
                    id=str(row["id"]),
                    officer_id=str(row["officer_id"]),
                    purpose=row["purpose"],  # type: ignore[arg-type]
                    token_hash=str(row["token_hash"]),
                    expires_at=exp_dt.isoformat(),
                    used_at=now_dt.isoformat(),
                    created_at=(_as_utc_dt(row["created_at"]) or now_dt).isoformat(),
                    created_by=row["created_by"],
                )

        return self._run_with_conn_retry(_op)

    def update_officer_password(
        self,
        email: str,
        password_hash: str,
        *,
        clear_must_change: bool = True,
        changed_at: datetime | None = None,
    ) -> OfficerRecord:
        s = self.schema
        norm = normalize_and_validate_email(email)
        ts_dt = _as_utc_dt(changed_at) or utc_now_dt()

        def _op(conn: psycopg.Connection[Any]) -> OfficerRecord:
            with conn.transaction():
                row = conn.execute(
                    f"""
                    UPDATE {s}.officers
                    SET password_hash = %s,
                        failed_login_count = 0,
                        locked_until = NULL,
                        password_changed_at = %s,
                        must_change_password = CASE WHEN %s THEN FALSE ELSE must_change_password END
                    WHERE lower(email) = %s
                    RETURNING *
                    """,
                    (password_hash, ts_dt, clear_must_change, norm),
                ).fetchone()
            if row is None:
                raise NotFoundError(f"Officer {norm!r} not found.")
            return self._row_to_officer(row)

        return self._run_with_conn_retry(_op)

    def record_failed_login(
        self,
        email: str,
        *,
        now: datetime,
        max_failures: int = 5,
        lock_minutes: int = 15,
    ) -> OfficerRecord | None:
        s = self.schema
        try:
            norm = normalize_and_validate_email(email)
        except ValueError:
            return None
        now_utc = _as_utc_dt(now) or utc_now_dt()

        def _op(conn: psycopg.Connection[Any]) -> OfficerRecord | None:
            with conn.transaction():
                row = conn.execute(
                    f"SELECT * FROM {s}.officers WHERE lower(email) = %s FOR UPDATE",
                    (norm,),
                ).fetchone()
                if row is None:
                    return None
                count = int(row["failed_login_count"])
                locked_dt = _as_utc_dt(row["locked_until"])
                if locked_dt is not None and locked_dt <= now_utc:
                    count = 0
                    prev_locked = None
                else:
                    prev_locked = row["locked_until"]
                count += 1
                new_locked = (
                    (now_utc + timedelta(minutes=lock_minutes))
                    if count >= max_failures
                    else prev_locked
                )
                updated = conn.execute(
                    f"""
                    UPDATE {s}.officers
                    SET failed_login_count = %s, locked_until = %s
                    WHERE id = %s
                    RETURNING *
                    """,
                    (count, new_locked, row["id"]),
                ).fetchone()
            assert updated is not None
            return self._row_to_officer(updated)

        return self._run_with_conn_retry(_op)

    def record_successful_login(self, officer_id: str, *, now: datetime) -> None:
        s = self.schema
        now_utc = _as_utc_dt(now) or utc_now_dt()

        def _op(conn: psycopg.Connection[Any]) -> None:
            with conn.transaction():
                conn.execute(
                    f"""
                    UPDATE {s}.officers
                    SET failed_login_count = 0, locked_until = NULL, last_login_at = %s
                    WHERE id = %s
                    """,
                    (now_utc, officer_id),
                )

        self._run_with_conn_retry(_op)

    def revoke_token(self, *, jti: str, officer_id: str, expires_at: datetime) -> None:
        s = self.schema
        exp_utc = _as_utc_dt(expires_at) or utc_now_dt()

        def _op(conn: psycopg.Connection[Any]) -> None:
            with conn.transaction():
                conn.execute(
                    f"""
                    INSERT INTO {s}.revoked_tokens (jti, officer_id, expires_at)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (jti) DO NOTHING
                    """,
                    (jti, officer_id, exp_utc),
                )

        self._run_with_conn_retry(_op)

    def is_token_revoked(self, jti: str) -> bool:
        s = self.schema

        def _op(conn: psycopg.Connection[Any]) -> bool:
            row = conn.execute(
                f"SELECT 1 FROM {s}.revoked_tokens WHERE jti = %s",
                (jti,),
            ).fetchone()
            return row is not None

        return self._run_with_conn_retry(_op)

    def purge_expired_revocations(self, *, now: datetime) -> int:
        s = self.schema
        now_utc = _as_utc_dt(now) or utc_now_dt()

        def _op(conn: psycopg.Connection[Any]) -> int:
            with conn.transaction():
                cur = conn.execute(
                    f"DELETE FROM {s}.revoked_tokens WHERE expires_at <= %s",
                    (now_utc,),
                )
                return int(cur.rowcount or 0)

        return self._run_with_conn_retry(_op)

    # --- Applications, docs, scores, decisions ---
    def create_application(self, record: ApplicationRecord) -> ApplicationRecord:
        s = self.schema

        def _op(conn: psycopg.Connection[Any]) -> ApplicationRecord:
            try:
                with conn.transaction():
                    row = conn.execute(
                        f"""
                        INSERT INTO {s}.applications (
                            id, client_reference, full_name, employer_name, designation,
                            employment_years, declared_monthly_income, requested_loan_amount,
                            loan_term_months, model_inputs, status, active_thread_id,
                            created_by, created_at, updated_at
                        ) VALUES (
                            %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s
                        )
                        RETURNING *
                        """,
                        (
                            record.application_id,
                            record.client_reference,
                            record.full_name,
                            record.employer_name,
                            record.designation,
                            record.employment_years,
                            record.declared_monthly_income,
                            record.requested_loan_amount,
                            record.loan_term_months,
                            json.dumps(record.model_inputs, sort_keys=True),
                            record.status,
                            record.active_thread_id,
                            record.created_by,
                            _as_utc_dt(record.created_at) or utc_now_dt(),
                            _as_utc_dt(record.updated_at) or utc_now_dt(),
                        ),
                    ).fetchone()
                assert row is not None
                return self._row_to_app(row)
            except psycopg.errors.UniqueViolation:
                raise ConflictError(f"Application {record.application_id} already exists.") from None

        return self._run_with_conn_retry(_op)

    def get_application(self, application_id: str) -> ApplicationRecord | None:
        s = self.schema

        def _op(conn: psycopg.Connection[Any]) -> ApplicationRecord | None:
            row = conn.execute(
                f"SELECT * FROM {s}.applications WHERE id = %s",
                (application_id,),
            ).fetchone()
            return self._row_to_app(row) if row is not None else None

        return self._run_with_conn_retry(_op)

    def list_applications(
        self,
        *,
        status: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[ApplicationRecord], int]:
        s = self.schema

        def _op(conn: psycopg.Connection[Any]) -> tuple[list[ApplicationRecord], int]:
            if status is not None:
                cnt = conn.execute(
                    f"SELECT COUNT(*) AS cnt FROM {s}.applications WHERE status = %s",
                    (status,),
                ).fetchone()
                rows = conn.execute(
                    f"""
                    SELECT * FROM {s}.applications
                    WHERE status = %s
                    ORDER BY created_at DESC, seq DESC
                    LIMIT %s OFFSET %s
                    """,
                    (status, limit, offset),
                ).fetchall()
            else:
                cnt = conn.execute(
                    f"SELECT COUNT(*) AS cnt FROM {s}.applications"
                ).fetchone()
                rows = conn.execute(
                    f"""
                    SELECT * FROM {s}.applications
                    ORDER BY created_at DESC, seq DESC
                    LIMIT %s OFFSET %s
                    """,
                    (limit, offset),
                ).fetchall()
            total = int(cnt["cnt"]) if cnt else 0
            return [self._row_to_app(r) for r in rows], total

        return self._run_with_conn_retry(_op)

    def list_applications_enriched(
        self,
        *,
        status: str | None = None,
        statuses: tuple[str, ...] | None = None,
        q: str | None = None,
        zone: str | None = None,
        sort: str = "updated",
        limit: int = 20,
        offset: int = 0,
        visible_to_officer_id: str | None = None,
    ) -> tuple[list[ApplicationListRow], int]:
        s = self.schema
        q_norm = q.strip().lower() if q and q.strip() else None

        def _op(conn: psycopg.Connection[Any]) -> tuple[list[ApplicationListRow], int]:
            clauses: list[str] = []
            params: list[Any] = []
            if status is not None:
                clauses.append("a.status = %s")
                params.append(status)
            if statuses:
                placeholders = ", ".join("%s" for _ in statuses)
                clauses.append(f"a.status IN ({placeholders})")
                params.extend(statuses)
            if visible_to_officer_id is not None:
                clauses.append("(a.created_by = %s OR a.assigned_to = %s)")
                params.extend([visible_to_officer_id, visible_to_officer_id])
            if q_norm is not None:
                like = f"%{q_norm}%"
                clauses.append("(lower(a.full_name) LIKE %s OR lower(COALESCE(a.client_reference, '')) LIKE %s OR lower(a.id) LIKE %s)")
                params.extend([like, like, like])
            if zone is not None:
                clauses.append("sr.zone = %s")
                params.append(zone)
            where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
            order_sql = (
                "ORDER BY a.requested_loan_amount DESC, a.seq DESC"
                if sort == "amount"
                else "ORDER BY a.updated_at DESC, a.seq DESC"
            )
            join_sql = f"""
                FROM {s}.applications a
                LEFT JOIN LATERAL (
                    SELECT zone, recommendation, requires_second_review
                    FROM {s}.score_results
                    WHERE application_id = a.id AND is_current = TRUE
                    ORDER BY created_at DESC
                    LIMIT 1
                ) sr ON TRUE
            """
            cnt = conn.execute(
                f"SELECT COUNT(*) AS cnt {join_sql} {where_sql}",
                tuple(params),
            ).fetchone()
            query_params = tuple([*params, limit, offset])
            rows = conn.execute(
                f"""
                SELECT a.*,
                       (SELECT MAX(d.version) FROM {s}.documents d WHERE d.application_id = a.id) AS latest_document_version,
                       sr.zone AS latest_zone,
                       sr.recommendation AS latest_recommendation,
                       sr.requires_second_review AS requires_second_review
                {join_sql}
                {where_sql}
                {order_sql}
                LIMIT %s OFFSET %s
                """,
                query_params,
            ).fetchall()
            total = int(cnt["cnt"]) if cnt else 0
            out: list[ApplicationListRow] = []
            for r in rows:
                out.append(
                    ApplicationListRow(
                        record=self._row_to_app(r),
                        latest_document_version=int(r["latest_document_version"])
                        if r["latest_document_version"] is not None
                        else None,
                        latest_zone=str(r["latest_zone"]) if r["latest_zone"] is not None else None,
                        latest_recommendation=str(r["latest_recommendation"])
                        if r["latest_recommendation"] is not None
                        else None,
                        requires_second_review=bool(r["requires_second_review"])
                        if r["requires_second_review"] is not None
                        else None,
                    )
                )
            return out, total

        return self._run_with_conn_retry(_op)

    def add_document(self, application_id: str, doc: DocumentRecord) -> DocumentRecord:
        s = self.schema

        def _op(conn: psycopg.Connection[Any]) -> DocumentRecord:
            with conn.transaction():
                app_row = conn.execute(
                    f"SELECT status FROM {s}.applications WHERE id = %s FOR UPDATE",
                    (application_id,),
                ).fetchone()
                if app_row is None:
                    raise NotFoundError(f"Application {application_id!r} not found.")
                current_status = str(app_row["status"])
                if "document_uploaded" not in ALLOWED_TRANSITIONS.get(current_status, ()):
                    raise _invalid_state(
                        current_status,
                        "document_uploaded",
                        f"Cannot upload document while application is in status {current_status!r}.",
                    )
                ver_row = conn.execute(
                    f"SELECT COALESCE(MAX(version), 0) AS max_ver FROM {s}.documents WHERE application_id = %s",
                    (application_id,),
                ).fetchone()
                next_version = int(ver_row["max_ver"]) + 1 if ver_row else 1
                uploaded_dt = _as_utc_dt(doc.uploaded_at) or utc_now_dt()
                inserted = conn.execute(
                    f"""
                    INSERT INTO {s}.documents (
                        id, application_id, version, filename_sanitized, size_bytes,
                        sha256, page_count, demo_marker_verified, content, uploaded_by, uploaded_at,
                        enc_key_id, enc_nonce, enc_tag, content_purged_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING *
                    """,
                    (
                        doc.document_id,
                        application_id,
                        next_version,
                        doc.original_filename,
                        doc.size_bytes,
                        doc.sha256,
                        doc.page_count,
                        doc.demo_marker_verified,
                        psycopg.Binary(doc.content),
                        doc.uploaded_by,
                        uploaded_dt,
                        doc.enc_key_id,
                        psycopg.Binary(doc.enc_nonce) if doc.enc_nonce is not None else None,
                        psycopg.Binary(doc.enc_tag) if doc.enc_tag is not None else None,
                        _as_utc_dt(doc.content_purged_at),
                    ),
                ).fetchone()
                conn.execute(
                    f"UPDATE {s}.score_results SET is_current = FALSE WHERE application_id = %s",
                    (application_id,),
                )
                conn.execute(
                    f"""
                    UPDATE {s}.applications
                    SET status = 'document_uploaded', active_thread_id = NULL, updated_at = %s
                    WHERE id = %s
                    """,
                    (uploaded_dt, application_id),
                )
            assert inserted is not None
            return self._row_to_doc(inserted)

        return self._run_with_conn_retry(_op)

    def get_latest_document(self, application_id: str) -> DocumentRecord | None:
        s = self.schema

        def _op(conn: psycopg.Connection[Any]) -> DocumentRecord | None:
            row = conn.execute(
                f"""
                SELECT * FROM {s}.documents
                WHERE application_id = %s
                ORDER BY version DESC
                LIMIT 1
                """,
                (application_id,),
            ).fetchone()
            return self._row_to_doc(row) if row is not None else None

        return self._run_with_conn_retry(_op)

    def get_document_by_version(self, application_id: str, version: int) -> DocumentRecord | None:
        s = self.schema

        def _op(conn: psycopg.Connection[Any]) -> DocumentRecord | None:
            row = conn.execute(
                f"SELECT * FROM {s}.documents WHERE application_id = %s AND version = %s LIMIT 1",
                (application_id, version),
            ).fetchone()
            return self._row_to_doc(row) if row is not None else None

        return self._run_with_conn_retry(_op)

    def list_documents(self, application_id: str) -> list[DocumentRecord]:
        s = self.schema

        def _op(conn: psycopg.Connection[Any]) -> list[DocumentRecord]:
            rows = conn.execute(
                f"""
                SELECT * FROM {s}.documents
                WHERE application_id = %s
                ORDER BY version ASC
                """,
                (application_id,),
            ).fetchall()
            return [self._row_to_doc(r) for r in rows]

        return self._run_with_conn_retry(_op)

    def assign_application(self, application_id: str, assigned_to: str | None) -> ApplicationRecord:
        s = self.schema

        def _op(conn: psycopg.Connection[Any]) -> ApplicationRecord:
            with conn.transaction():
                row = conn.execute(
                    f"""
                    UPDATE {s}.applications
                    SET assigned_to = %s, updated_at = %s
                    WHERE id = %s
                    RETURNING *
                    """,
                    (assigned_to, utc_now_dt(), application_id),
                ).fetchone()
            if row is None:
                raise NotFoundError(f"Application {application_id!r} not found.")
            return self._row_to_app(row)

        return self._run_with_conn_retry(_op)

    def delete_document_version(self, application_id: str, version: int) -> DocumentRecord:
        s = self.schema

        def _op(conn: psycopg.Connection[Any]) -> DocumentRecord:
            with conn.transaction():
                row = conn.execute(
                    f"DELETE FROM {s}.documents WHERE application_id = %s AND version = %s RETURNING *",
                    (application_id, version),
                ).fetchone()
            if row is None:
                raise NotFoundError(f"Document v{version} for {application_id!r} not found.")
            return self._row_to_doc(row)

        return self._run_with_conn_retry(_op)

    def delete_application(self, application_id: str) -> ApplicationRecord:
        s = self.schema

        def _op(conn: psycopg.Connection[Any]) -> ApplicationRecord:
            with conn.transaction():
                conn.execute(f"DELETE FROM {s}.drift_observations WHERE application_id = %s", (application_id,))
                conn.execute(f"DELETE FROM {s}.decisions WHERE application_id = %s", (application_id,))
                conn.execute(f"DELETE FROM {s}.score_results WHERE application_id = %s", (application_id,))
                conn.execute(f"DELETE FROM {s}.documents WHERE application_id = %s", (application_id,))
                row = conn.execute(
                    f"DELETE FROM {s}.applications WHERE id = %s RETURNING *",
                    (application_id,),
                ).fetchone()
            if row is None:
                raise NotFoundError(f"Application {application_id!r} not found.")
            return self._row_to_app(row)

        return self._run_with_conn_retry(_op)

    def purge_expired_documents(
        self, *, older_than: datetime, now: datetime
    ) -> list[tuple[str, str, int]]:
        s = self.schema
        cutoff = _as_utc_dt(older_than) or utc_now_dt()
        now_dt = _as_utc_dt(now) or utc_now_dt()

        def _op(conn: psycopg.Connection[Any]) -> list[tuple[str, str, int]]:
            with conn.transaction():
                rows = conn.execute(
                    f"""
                    UPDATE {s}.documents
                    SET content = %s, enc_key_id = NULL, enc_nonce = NULL, enc_tag = NULL, content_purged_at = %s
                    WHERE content_purged_at IS NULL AND uploaded_at < %s
                    RETURNING id, application_id, version
                    """,
                    (psycopg.Binary(b""), now_dt, cutoff),
                ).fetchall()
            return [(str(r["id"]), str(r["application_id"]), int(r["version"])) for r in rows]

        return self._run_with_conn_retry(_op)

    def claim_for_scoring(
        self,
        application_id: str,
        *,
        allow_rescore: bool = False,
        now: datetime | None = None,
        daily_limit: int = 0,
        actor: str = "system",
        request_id: str = "-",
    ) -> tuple[ApplicationRecord, str]:
        s = self.schema
        now_dt = _as_utc_dt(now) or utc_now_dt()
        day_date = now_dt.date()
        need_cap_audit = False
        cap_used = 0

        def _op(conn: psycopg.Connection[Any]) -> tuple[ApplicationRecord, str]:
            nonlocal need_cap_audit, cap_used
            with conn.transaction():
                app_row = conn.execute(
                    f"SELECT * FROM {s}.applications WHERE id = %s FOR UPDATE",
                    (application_id,),
                ).fetchone()
                if app_row is None:
                    raise NotFoundError(f"Application {application_id!r} not found.")
                current_status = str(app_row["status"])
                if current_status == "scoring":
                    raise ConflictError(
                        "Application is already being scored.",
                        details={
                            "current_status": "scoring",
                            "allowed_next_states": list(ALLOWED_TRANSITIONS["scoring"]),
                        },
                    )
                has_doc = conn.execute(
                    f"SELECT 1 FROM {s}.documents WHERE application_id = %s LIMIT 1",
                    (application_id,),
                ).fetchone()
                if has_doc is None:
                    raise _invalid_state(
                        current_status,
                        "scoring",
                        "Cannot score application before a salary slip document is uploaded.",
                    )
                allowed_sources = (
                    ("document_uploaded", "pending_review")
                    if allow_rescore
                    else ("document_uploaded",)
                )
                if current_status not in allowed_sources:
                    raise _invalid_state(
                        current_status,
                        "scoring",
                        f"Cannot score application in status {current_status!r}.",
                    )
                if daily_limit > 0:
                    inc_row = conn.execute(
                        f"""
                        INSERT INTO {s}.daily_usage (day, score_runs, cap_hit_audited, updated_at)
                        VALUES (%s, 1, FALSE, %s)
                        ON CONFLICT (day) DO UPDATE SET
                            score_runs = {s}.daily_usage.score_runs + 1,
                            updated_at = EXCLUDED.updated_at
                        WHERE {s}.daily_usage.score_runs < %s
                        RETURNING score_runs
                        """,
                        (day_date, now_dt, daily_limit),
                    ).fetchone()
                    if inc_row is None:
                        mark = conn.execute(
                            f"""
                            UPDATE {s}.daily_usage
                            SET cap_hit_audited = TRUE, updated_at = %s
                            WHERE day = %s AND cap_hit_audited = FALSE
                            RETURNING score_runs
                            """,
                            (now_dt, day_date),
                        ).fetchone()
                        if mark is not None:
                            need_cap_audit = True
                            cap_used = int(mark["score_runs"])
                        return app_row, "__DAILY_QUOTA_REACHED__"  # commit cap_hit_audited flag cleanly
                updated = conn.execute(
                    f"""
                    UPDATE {s}.applications
                    SET status = 'scoring', updated_at = %s
                    WHERE id = %s
                    RETURNING *
                    """,
                    (now_dt, application_id),
                ).fetchone()
            assert updated is not None
            return self._row_to_app(updated), current_status

        res_app, res_status = self._run_with_conn_retry(_op)
        if res_status == "__DAILY_QUOTA_REACHED__":
            if need_cap_audit:
                self.append_audit_event(
                    actor=actor,
                    action="daily_cap_hit",
                    entity="daily_usage",
                    entity_id=day_date.isoformat(),
                    request_id=request_id,
                    payload={"day": day_date.isoformat(), "limit": daily_limit, "used": cap_used},
                    ts=now_dt,
                )
            raise DailyQuotaReachedError()
        return res_app, res_status

    def save_drift_observation(self, obs: DriftObservationRecord) -> DriftObservationRecord:
        s = self.schema
        obs_dt = _as_utc_dt(datetime.fromisoformat(obs.created_at)) or utc_now_dt()

        def _op(conn: psycopg.Connection[Any]) -> DriftObservationRecord:
            with conn.transaction():
                conn.execute(
                    f"""
                    INSERT INTO {s}.drift_observations (
                        id, application_id, score_result_id, created_at, calibrated_probability, zone, inputs
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb)
                    """,
                    (
                        obs.observation_id,
                        obs.application_id,
                        obs.score_result_id,
                        obs_dt,
                        float(obs.calibrated_probability),
                        obs.zone,
                        json.dumps(obs.inputs, ensure_ascii=False),
                    ),
                )
            return replace(obs, inputs=dict(obs.inputs))

        return self._run_with_conn_retry(_op)

    def list_drift_observations(self, *, limit: int = 5000) -> list[DriftObservationRecord]:
        s = self.schema

        def _op(conn: psycopg.Connection[Any]) -> list[DriftObservationRecord]:
            rows = conn.execute(
                f"""
                SELECT id, application_id, score_result_id, created_at, calibrated_probability, zone, inputs
                FROM {s}.drift_observations
                ORDER BY seq DESC
                LIMIT %s
                """,
                (int(limit),),
            ).fetchall()
            return [
                DriftObservationRecord(
                    observation_id=str(r["id"]),
                    application_id=str(r["application_id"]),
                    score_result_id=str(r["score_result_id"]),
                    created_at=canonical_audit_ts(r["created_at"]),
                    calibrated_probability=float(r["calibrated_probability"]),
                    zone=str(r["zone"]),
                    inputs=dict(r["inputs"] or {}),
                )
                for r in reversed(rows)
            ]

        return self._run_with_conn_retry(_op)

    def release_scoring_claim(
        self,
        application_id: str,
        restore_status: str,
        *,
        now: datetime | None = None,
    ) -> None:
        s = self.schema
        now_dt = _as_utc_dt(now) or utc_now_dt()

        def _op(conn: psycopg.Connection[Any]) -> None:
            with conn.transaction():
                conn.execute(
                    f"""
                    UPDATE {s}.applications
                    SET status = %s, updated_at = %s
                    WHERE id = %s AND status = 'scoring'
                    """,
                    (restore_status, now_dt, application_id),
                )

        self._run_with_conn_retry(_op)

    def recover_stale_scoring_claims(
        self,
        *,
        stale_before: datetime,
        now: datetime | None = None,
    ) -> list[str]:
        s = self.schema
        cutoff = _as_utc_dt(stale_before) or utc_now_dt()
        now_dt = _as_utc_dt(now) or utc_now_dt()

        def _op(conn: psycopg.Connection[Any]) -> list[str]:
            with conn.transaction():
                rows = conn.execute(
                    f"""
                    SELECT id FROM {s}.applications
                    WHERE status = 'scoring' AND updated_at <= %s
                    FOR UPDATE SKIP LOCKED
                    """,
                    (cutoff,),
                ).fetchall()
                ids = [str(r["id"]) for r in rows]
                if ids:
                    conn.execute(
                        f"""
                        UPDATE {s}.applications
                        SET status = 'document_uploaded', updated_at = %s
                        WHERE id = ANY(%s) AND status = 'scoring'
                        """,
                        (now_dt, ids),
                    )
                return ids

        recovered = self._run_with_conn_retry(_op)
        for app_id in recovered:
            self.append_audit_event(
                actor="system",
                action="score_stale_recovered",
                entity="application",
                entity_id=app_id,
                request_id=f"stale-{uuid.uuid4().hex[:8]}",
                payload={"code": "scoring_stale_timeout", "stale_before": cutoff.isoformat()},
                ts=now_dt,
            )
        return recovered

    def get_last_score_error(self, application_id: str) -> str | None:
        s = self.schema

        def _op(conn: psycopg.Connection[Any]) -> str | None:
            app_row = conn.execute(
                f"SELECT status FROM {s}.applications WHERE id = %s",
                (application_id,),
            ).fetchone()
            if app_row is None or str(app_row["status"]) != "document_uploaded":
                return None
            ev_row = conn.execute(
                f"""
                SELECT action, payload FROM {s}.audit_log
                WHERE entity = 'application' AND entity_id = %s
                  AND action IN ('score_failed', 'score_stale_recovered', 'score_run', 'document_uploaded')
                ORDER BY seq DESC
                LIMIT 1
                """,
                (application_id,),
            ).fetchone()
            if ev_row is None:
                return None
            action = str(ev_row["action"])
            if action in ("score_failed", "score_stale_recovered"):
                payload = ev_row["payload"]
                if isinstance(payload, str):
                    payload = json.loads(payload)
                return str((payload or {}).get("code") or "scoring_failed")
            return None

        return self._run_with_conn_retry(_op)

    def save_score_result(
        self,
        application_id: str,
        score: ScoreRecord,
        *,
        new_status: str = "pending_review",
    ) -> ScoreRecord:
        s = self.schema

        def _op(conn: psycopg.Connection[Any]) -> ScoreRecord:
            with conn.transaction():
                app_row = conn.execute(
                    f"SELECT status FROM {s}.applications WHERE id = %s FOR UPDATE",
                    (application_id,),
                ).fetchone()
                if app_row is None:
                    raise NotFoundError(f"Application {application_id!r} not found.")
                current_status = str(app_row["status"])
                if new_status not in ALLOWED_TRANSITIONS.get(current_status, ()):
                    raise _invalid_state(
                        current_status,
                        new_status,
                        f"Cannot transition from {current_status!r} to {new_status!r}.",
                    )
                conn.execute(
                    f"UPDATE {s}.score_results SET is_current = FALSE WHERE application_id = %s",
                    (application_id,),
                )
                p = score.payload
                scored_dt = _as_utc_dt(score.scored_at) or utc_now_dt()
                inserted = conn.execute(
                    f"""
                    INSERT INTO {s}.score_results (
                        id, application_id, document_id, is_current, raw_probability,
                        calibrated_probability, zone, flags, verified_net_salary,
                        recommendation, requires_second_review, factors, supporting_rules,
                        memo, memo_source, errors, model_sha256, model_version,
                        calibrator_version, policy_version, thresholds, graph_thread_id,
                        input_coverage, score_status, payload, created_at
                    ) VALUES (
                        %s, %s, %s, TRUE, %s, %s, %s, %s::jsonb, %s, %s, %s,
                        %s::jsonb, %s::jsonb, %s, %s, %s::jsonb, %s, %s, %s, %s,
                        %s::jsonb, %s, %s, %s, %s::jsonb, %s
                    )
                    RETURNING *
                    """,
                    (
                        score.score_id,
                        application_id,
                        score.document_id,
                        score.raw_probability if score.raw_probability is not None else p.get("raw_probability"),
                        score.calibrated_probability if score.calibrated_probability is not None else p.get("calibrated_probability"),
                        str(p.get("zone", "unavailable")),
                        json.dumps(p.get("flags") or []),
                        p.get("verified_net_salary"),
                        str(p.get("recommendation", "manual_review")),
                        bool(p.get("requires_second_review", False)),
                        json.dumps(p.get("top_factors") or []),
                        json.dumps(p.get("supporting_rules") or []),
                        str(p.get("memo_text", "")),
                        str(p.get("memo_source", "template")),
                        json.dumps(p.get("errors") or []),
                        score.model_hash,
                        str(p.get("model_version", "")),
                        str(p.get("calibrator_version", "")),
                        score.policy_version,
                        json.dumps(score.thresholds or {}),
                        score.graph_thread_id,
                        score.input_coverage if score.input_coverage is not None else p.get("input_coverage"),
                        score.score_status or str(p.get("score_status", "scored")),
                        json.dumps(p, ensure_ascii=False),
                        scored_dt,
                    ),
                ).fetchone()
                conn.execute(
                    f"""
                    UPDATE {s}.applications
                    SET status = %s, active_thread_id = %s, updated_at = %s
                    WHERE id = %s
                    """,
                    (new_status, score.graph_thread_id, scored_dt, application_id),
                )
            assert inserted is not None
            return self._row_to_score(inserted)

        return self._run_with_conn_retry(_op)

    def get_score_result(self, application_id: str) -> ScoreRecord | None:
        s = self.schema

        def _op(conn: psycopg.Connection[Any]) -> ScoreRecord | None:
            row = conn.execute(
                f"""
                SELECT * FROM {s}.score_results
                WHERE application_id = %s AND is_current = TRUE
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (application_id,),
            ).fetchone()
            return self._row_to_score(row) if row is not None else None

        return self._run_with_conn_retry(_op)

    def update_status(self, application_id: str, new_status: str) -> ApplicationRecord:
        s = self.schema

        def _op(conn: psycopg.Connection[Any]) -> ApplicationRecord:
            with conn.transaction():
                app_row = conn.execute(
                    f"SELECT * FROM {s}.applications WHERE id = %s FOR UPDATE",
                    (application_id,),
                ).fetchone()
                if app_row is None:
                    raise NotFoundError(f"Application {application_id!r} not found.")
                current_status = str(app_row["status"])
                if new_status not in ALLOWED_TRANSITIONS.get(current_status, ()):
                    raise _invalid_state(
                        current_status,
                        new_status,
                        f"Invalid status transition from {current_status!r} to {new_status!r}.",
                    )
                updated = conn.execute(
                    f"""
                    UPDATE {s}.applications
                    SET status = %s, updated_at = %s
                    WHERE id = %s
                    RETURNING *
                    """,
                    (new_status, utc_now_dt(), application_id),
                ).fetchone()
            assert updated is not None
            return self._row_to_app(updated)

        return self._run_with_conn_retry(_op)

    def save_decision(
        self,
        application_id: str,
        decision: DecisionRecord,
        *,
        new_status: str,
    ) -> DecisionRecord:
        s = self.schema

        def _op(conn: psycopg.Connection[Any]) -> DecisionRecord:
            with conn.transaction():
                app_row = conn.execute(
                    f"SELECT status FROM {s}.applications WHERE id = %s FOR UPDATE",
                    (application_id,),
                ).fetchone()
                if app_row is None:
                    raise NotFoundError(f"Application {application_id!r} not found.")
                current_status = str(app_row["status"])
                if current_status not in ("pending_review", "awaiting_second_review"):
                    raise _invalid_state(
                        current_status,
                        new_status,
                        f"Cannot record decision while application is in status {current_status!r}.",
                    )
                if new_status not in ALLOWED_TRANSITIONS.get(current_status, ()):
                    raise _invalid_state(
                        current_status,
                        new_status,
                        f"Invalid status transition from {current_status!r} to {new_status!r}.",
                    )
                decided_dt = _as_utc_dt(decision.decided_at) or utc_now_dt()
                inserted = conn.execute(
                    f"""
                    INSERT INTO {s}.decisions (
                        id, application_id, score_result_id, graph_thread_id, action, reason,
                        officer_id, second_officer_id, requires_second_review, pending_stage,
                        final_action, first_review, second_review, status_after, audit_id, created_at
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s
                    )
                    RETURNING *
                    """,
                    (
                        decision.decision_id,
                        application_id,
                        decision.score_result_id,
                        decision.graph_thread_id,
                        decision.action,
                        decision.reason,
                        decision.officer_id,
                        decision.second_officer_id,
                        decision.requires_second_review,
                        decision.pending_stage,
                        decision.final_action,
                        json.dumps(decision.first_review) if decision.first_review else None,
                        json.dumps(decision.second_review) if decision.second_review else None,
                        new_status,
                        decision.audit_id,
                        decided_dt,
                    ),
                ).fetchone()
                conn.execute(
                    f"UPDATE {s}.applications SET status = %s, updated_at = %s WHERE id = %s",
                    (new_status, decided_dt, application_id),
                )
            assert inserted is not None
            return self._row_to_decision(inserted)

        return self._run_with_conn_retry(_op)

    def get_latest_decision(self, application_id: str) -> DecisionRecord | None:
        s = self.schema

        def _op(conn: psycopg.Connection[Any]) -> DecisionRecord | None:
            row = conn.execute(
                f"""
                SELECT * FROM {s}.decisions
                WHERE application_id = %s
                ORDER BY seq DESC
                LIMIT 1
                """,
                (application_id,),
            ).fetchone()
            return self._row_to_decision(row) if row is not None else None

        return self._run_with_conn_retry(_op)

    # --- Tamper-evident hash-chained audit log ---
    def append_audit_event(
        self,
        *,
        actor: str,
        action: str,
        entity: str,
        entity_id: str,
        request_id: str,
        payload: dict[str, Any],
        ts: datetime | None = None,
    ) -> AuditEntry:
        s = self.schema
        clean_payload = sanitize_audit_payload(payload)
        event_dt = _as_utc_dt(ts) or utc_now_dt()
        ts_str = canonical_audit_ts(event_dt)

        def _op(conn: psycopg.Connection[Any]) -> AuditEntry:
            with conn.transaction():
                conn.execute("SELECT pg_advisory_xact_lock(%s)", (self._audit_lock_key,))
                head_row = conn.execute(
                    f"SELECT hash FROM {s}.audit_log ORDER BY seq DESC LIMIT 1"
                ).fetchone()
                prev_hash = str(head_row["hash"]) if head_row is not None else GENESIS_HASH
                entry_hash = compute_audit_hash(
                    prev_hash,
                    ts=ts_str,
                    actor=actor,
                    action=action,
                    entity=entity,
                    entity_id=entity_id,
                    request_id=request_id,
                    payload=clean_payload,
                )
                row = conn.execute(
                    f"""
                    INSERT INTO {s}.audit_log (
                        ts, actor, action, entity, entity_id, request_id, payload, prev_hash, hash
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s)
                    RETURNING seq, ts
                    """,
                    (
                        event_dt,
                        actor,
                        action,
                        entity,
                        entity_id,
                        request_id,
                        json.dumps(clean_payload, ensure_ascii=False),
                        prev_hash,
                        entry_hash,
                    ),
                ).fetchone()
            assert row is not None
            return AuditEntry(
                seq=int(row["seq"]),
                ts=canonical_audit_ts(row["ts"]),
                actor=actor,
                action=action,
                entity=entity,
                entity_id=entity_id,
                request_id=request_id,
                payload=clean_payload,
                prev_hash=prev_hash,
                hash=entry_hash,
            )

        return self._run_with_conn_retry(_op)

    def list_audit_events(
        self,
        *,
        entity: str | None = None,
        entity_id: str | None = None,
    ) -> list[AuditEntry]:
        s = self.schema

        def _op(conn: psycopg.Connection[Any]) -> list[AuditEntry]:
            clauses: list[str] = []
            params: list[Any] = []
            if entity is not None:
                clauses.append("entity = %s")
                params.append(entity)
            if entity_id is not None:
                clauses.append("entity_id = %s")
                params.append(entity_id)
            where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
            rows = conn.execute(
                f"SELECT * FROM {s}.audit_log {where} ORDER BY seq ASC",
                params,
            ).fetchall()
            out: list[AuditEntry] = []
            for r in rows:
                payload = r["payload"]
                if isinstance(payload, str):
                    payload = json.loads(payload)
                out.append(
                    AuditEntry(
                        seq=int(r["seq"]),
                        ts=canonical_audit_ts(r["ts"]),
                        actor=str(r["actor"]),
                        action=str(r["action"]),
                        entity=str(r["entity"]),
                        entity_id=str(r["entity_id"]),
                        request_id=str(r["request_id"]),
                        payload=dict(payload or {}),
                        prev_hash=str(r["prev_hash"]),
                        hash=str(r["hash"]),
                    )
                )
            return out

        return self._run_with_conn_retry(_op)

    def purge_demo_data(self) -> list[str]:
        s = self.schema

        def _op(conn: psycopg.Connection[Any]) -> list[str]:
            with conn.transaction():
                rows = conn.execute(f"SELECT id FROM {s}.applications").fetchall()
                app_ids = [str(r["id"]) for r in rows]
                conn.execute(f"DELETE FROM {s}.drift_observations")
                conn.execute(f"DELETE FROM {s}.decisions")
                conn.execute(f"DELETE FROM {s}.score_results")
                conn.execute(f"DELETE FROM {s}.documents")
                conn.execute(f"DELETE FROM {s}.applications")
            return app_ids

        return self._run_with_conn_retry(_op)

    def close(self) -> None:
        if self._owns_pool and self._pool is not None:
            self._pool.close()


class _RetryableClosedConn(Exception):
    """Internal signal to retry once with a fresh connection from the pool."""
