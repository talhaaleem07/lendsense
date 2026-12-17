"""Repository Protocol with InMemoryRepository and SqliteRepository implementations."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Protocol

from api.errors import ConflictError, InvalidStateError, NotFoundError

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
    active_thread_id: str | None = None
    seq: int = 0


@dataclass
class DocumentRecord:
    document_id: str
    application_id: str
    version: int
    original_filename: str
    stored_path: str
    content_type: str
    size_bytes: int
    sha256: str
    page_count: int
    demo_marker_verified: bool
    uploaded_at: str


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
    """Portable persistence interface for applications, documents, scores, and decisions."""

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

    def add_document(self, application_id: str, doc: DocumentRecord) -> DocumentRecord:
        ...

    def get_latest_document(self, application_id: str) -> DocumentRecord | None:
        ...

    def claim_for_scoring(
        self, application_id: str, *, allow_rescore: bool = False
    ) -> tuple[ApplicationRecord, str]:
        ...

    def release_scoring_claim(self, application_id: str, restore_status: str) -> None:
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

    def close(self) -> None:
        ...


class InMemoryRepository:
    """Thread-safe in-memory repository for offline FastAPI unit/integration tests."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._seq = 0
        self._apps: dict[str, ApplicationRecord] = {}
        self._docs: dict[str, list[DocumentRecord]] = {}
        self._scores: dict[str, list[ScoreRecord]] = {}
        self._decisions: dict[str, list[DecisionRecord]] = {}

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
            # Invalidate prior score(s) when a new document version arrives.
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

    def claim_for_scoring(
        self, application_id: str, *, allow_rescore: bool = False
    ) -> tuple[ApplicationRecord, str]:
        with self._lock:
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
            prev_status = app.status
            app.status = "scoring"
            app.updated_at = utc_now_iso()
            return replace(app, model_inputs=dict(app.model_inputs)), prev_status

    def release_scoring_claim(self, application_id: str, restore_status: str) -> None:
        with self._lock:
            app = self._apps.get(application_id)
            if app is not None and app.status == "scoring":
                app.status = restore_status
                app.updated_at = utc_now_iso()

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
            stored = replace(score, is_current=True, payload=dict(score.payload))
            self._scores[application_id].append(stored)
            app.status = new_status
            app.active_thread_id = stored.graph_thread_id
            app.updated_at = stored.scored_at
            return replace(stored, payload=dict(stored.payload))

    def get_score_result(self, application_id: str) -> ScoreRecord | None:
        with self._lock:
            scores = self._scores.get(application_id) or []
            for sc in reversed(scores):
                if sc.is_current:
                    return replace(sc, payload=dict(sc.payload))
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

    def close(self) -> None:
        return None


class SqliteRepository:
    """Portable SQLite repository (models/api.sqlite) compatible with Day 20 Postgres schema."""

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
                    stored_path TEXT NOT NULL,
                    content_type TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    page_count INTEGER NOT NULL,
                    demo_marker_verified INTEGER NOT NULL,
                    uploaded_at TEXT NOT NULL,
                    FOREIGN KEY (application_id) REFERENCES applications (application_id)
                );

                CREATE INDEX IF NOT EXISTS idx_documents_app_version
                    ON documents (application_id, version DESC);

                CREATE TABLE IF NOT EXISTS scores (
                    score_id TEXT PRIMARY KEY,
                    application_id TEXT NOT NULL,
                    document_version INTEGER NOT NULL,
                    document_sha256 TEXT NOT NULL,
                    graph_thread_id TEXT NOT NULL,
                    is_current INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    model_hash TEXT NOT NULL,
                    policy_version TEXT NOT NULL,
                    scored_at TEXT NOT NULL,
                    FOREIGN KEY (application_id) REFERENCES applications (application_id)
                );

                CREATE INDEX IF NOT EXISTS idx_scores_app_current
                    ON scores (application_id, is_current, scored_at DESC);

                CREATE TABLE IF NOT EXISTS decisions (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    decision_id TEXT NOT NULL UNIQUE,
                    application_id TEXT NOT NULL,
                    graph_thread_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    action TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    officer_id TEXT NOT NULL,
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
                """
            )
            self._conn.commit()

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
            stored_path=row["stored_path"],
            content_type=row["content_type"],
            size_bytes=int(row["size_bytes"]),
            sha256=row["sha256"],
            page_count=int(row["page_count"]),
            demo_marker_verified=bool(row["demo_marker_verified"]),
            uploaded_at=row["uploaded_at"],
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
        )

    def create_application(self, record: ApplicationRecord) -> ApplicationRecord:
        with self._lock:
            try:
                cur = self._conn.execute(
                    """
                    INSERT INTO applications (
                        application_id, status, full_name, employer_name, designation,
                        employment_years, declared_monthly_income, requested_loan_amount,
                        loan_term_months, model_inputs_json, client_reference,
                        active_thread_id, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    document_id, application_id, version, original_filename, stored_path,
                    content_type, size_bytes, sha256, page_count, demo_marker_verified, uploaded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    stored.document_id,
                    stored.application_id,
                    stored.version,
                    stored.original_filename,
                    stored.stored_path,
                    stored.content_type,
                    stored.size_bytes,
                    stored.sha256,
                    stored.page_count,
                    1 if stored.demo_marker_verified else 0,
                    stored.uploaded_at,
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

    def claim_for_scoring(
        self, application_id: str, *, allow_rescore: bool = False
    ) -> tuple[ApplicationRecord, str]:
        with self._lock:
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
            now = utc_now_iso()
            placeholders = ",".join("?" for _ in allowed_sources)
            cur = self._conn.execute(
                f"""
                UPDATE applications
                SET status = 'scoring', updated_at = ?
                WHERE application_id = ? AND status IN ({placeholders})
                """,
                (now, application_id, *allowed_sources),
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

    def release_scoring_claim(self, application_id: str, restore_status: str) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE applications
                SET status = ?, updated_at = ?
                WHERE application_id = ? AND status = 'scoring'
                """,
                (restore_status, utc_now_iso(), application_id),
            )
            self._conn.commit()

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
                    score_id, application_id, document_version, document_sha256,
                    graph_thread_id, is_current, payload_json, model_hash,
                    policy_version, scored_at
                ) VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?, ?)
                """,
                (
                    score.score_id,
                    score.application_id,
                    score.document_version,
                    score.document_sha256,
                    score.graph_thread_id,
                    json.dumps(score.payload, ensure_ascii=False),
                    score.model_hash,
                    score.policy_version,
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
            return replace(score, is_current=True, payload=dict(score.payload))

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
                    decision_id, application_id, graph_thread_id, status, action,
                    reason, officer_id, requires_second_review, pending_stage,
                    final_action, first_review_json, second_review_json,
                    audit_id, decided_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    decision.decision_id,
                    decision.application_id,
                    decision.graph_thread_id,
                    new_status,
                    decision.action,
                    decision.reason,
                    decision.officer_id,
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

    def close(self) -> None:
        with self._lock:
            self._conn.close()
