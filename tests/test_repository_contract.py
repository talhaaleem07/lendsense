"""Shared Repository contract tests and RUN_DB_TESTS=1 Postgres verification."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
from typing import Any
import uuid

from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
import psycopg
import pytest
from typing_extensions import TypedDict

from api.audit import verify_audit_chain
from api.config import PROJECT_ROOT
from api.db import SchemaPostgresSaver, create_app_pool, create_checkpoint_pool
from api.errors import ConflictError, InvalidStateError
from api.manage import create_officer_account, purge_demo_records
from api.migrations_runner import (
    MigrationChecksumError,
    drop_temp_schema,
    run_migrations,
)
from api.repository import (
    ApplicationRecord,
    DecisionRecord,
    DocumentRecord,
    InMemoryRepository,
    OfficerRecord,
    PostgresRepository,
    Repository,
    ScoreRecord,
    SqliteRepository,
    utc_now_iso,
)
from api.security import hash_password
from src.policy_store import load_database_url

RUN_DB_TESTS = os.getenv("RUN_DB_TESTS") == "1"


def _make_temp_schema_name() -> str:
    return f"test_{uuid.uuid4().hex[:12]}"


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def contract_repo(request: pytest.FixtureRequest, tmp_path: Path):
    backend = request.param
    if backend == "memory":
        repo: Repository = InMemoryRepository()
        yield repo, "memory"
        repo.close()
        return

    if backend == "sqlite":
        repo = SqliteRepository(tmp_path / "contract.sqlite")
        yield repo, "sqlite"
        repo.close()
        return

    if not RUN_DB_TESTS:
        pytest.skip("Postgres repository contract test skipped unless RUN_DB_TESTS=1.")

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    db_url = load_database_url()
    schema = _make_temp_schema_name()
    run_migrations(db_url=db_url, schema=schema, setup_checkpointer=False)
    pool = create_app_pool(db_url=db_url, min_size=1, max_size=4)
    pool.open(wait=True, timeout=15.0)
    pg_repo = PostgresRepository(pool=pool, schema=schema)
    try:
        yield pg_repo, schema
    finally:
        pool.close()
        drop_temp_schema(schema, db_url=db_url)


def _seed_officers(repo: Repository) -> tuple[OfficerRecord, OfficerRecord]:
    now = utc_now_iso()
    off1 = repo.create_officer(
        OfficerRecord(
            id="OFF-C1",
            email="contract_off1@example.test",
            full_name="Contract One",
            password_hash=hash_password("ValidPass#1"),
            role="officer",
            active=True,
            failed_login_count=0,
            locked_until=None,
            created_at=now,
        )
    )
    off2 = repo.create_officer(
        OfficerRecord(
            id="OFF-C2",
            email="contract_off2@example.test",
            full_name="Contract Two",
            password_hash=hash_password("ValidPass#2"),
            role="senior_officer",
            active=True,
            failed_login_count=0,
            locked_until=None,
            created_at=now,
        )
    )
    return off1, off2


def test_shared_repository_contract(contract_repo: tuple[Repository, str]) -> None:
    """Identical behavioral contract across InMemoryRepository, SqliteRepository, and PostgresRepository."""
    repo, _label = contract_repo
    off1, off2 = _seed_officers(repo)

    # Case-insensitive officer lookup & lockout tracking
    assert repo.get_officer_by_email("CONTRACT_OFF1@example.test") is not None
    now_dt = datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc)
    for i in range(5):
        updated = repo.record_failed_login("contract_off1@example.test", now=now_dt + timedelta(seconds=i))
        assert updated is not None
    assert updated.failed_login_count == 5
    assert updated.locked_until is not None
    repo.record_successful_login(off1.id, now=now_dt + timedelta(minutes=20))
    reset_off = repo.get_officer_by_id(off1.id)
    assert reset_off is not None and reset_off.failed_login_count == 0 and reset_off.locked_until is None

    # Token revocation round-trip
    jti = f"jti-{uuid.uuid4().hex}"
    assert repo.is_token_revoked(jti) is False
    repo.revoke_token(jti=jti, officer_id=off1.id, expires_at=now_dt + timedelta(minutes=5))
    assert repo.is_token_revoked(jti) is True
    purged = repo.purge_expired_revocations(now=now_dt + timedelta(minutes=10))
    assert purged >= 1
    assert repo.is_token_revoked(jti) is False

    # Application create, list, claim before doc -> 409 invalid_state
    now_iso = utc_now_iso()
    app = ApplicationRecord(
        application_id="APP-CONT01",
        status="received",
        full_name="Ayesha Khan",
        employer_name="Demo Corp",
        designation="Analyst",
        employment_years=3.0,
        declared_monthly_income=90_000,
        requested_loan_amount=500_000,
        loan_term_months=24,
        model_inputs={"ext_source_1": 0.6},
        client_reference="REF-C1",
        created_by=off1.id,
        created_at=now_iso,
        updated_at=now_iso,
    )
    created = repo.create_application(app)
    assert created.status == "received"

    with pytest.raises(InvalidStateError) as exc_nodoc:
        repo.claim_for_scoring(app.application_id)
    assert "allowed_next_states" in exc_nodoc.value.details

    # Document bytea/blob round-trip + versioning
    pdf_bytes_v1 = b"%PDF-1.4\n%fake content v1\nSYNTHETIC DOCUMENT - DEMO ONLY\n%%EOF"
    doc1 = repo.add_document(
        app.application_id,
        DocumentRecord(
            document_id="DOC-C1",
            application_id=app.application_id,
            version=0,
            original_filename="slip1.pdf",
            content_type="application/pdf",
            size_bytes=len(pdf_bytes_v1),
            sha256="a" * 64,
            page_count=1,
            demo_marker_verified=True,
            uploaded_at=utc_now_iso(),
            content=pdf_bytes_v1,
            uploaded_by=off1.id,
        ),
    )
    assert doc1.version == 1
    loaded_doc = repo.get_latest_document(app.application_id)
    assert loaded_doc is not None and loaded_doc.content == pdf_bytes_v1

    # Claim for scoring -> double claim raises ConflictError -> release -> reclaim -> save_score
    claimed, prev = repo.claim_for_scoring(app.application_id)
    assert claimed.status == "scoring" and prev == "document_uploaded"
    with pytest.raises(ConflictError):
        repo.claim_for_scoring(app.application_id)
    repo.release_scoring_claim(app.application_id, prev)
    assert repo.get_application(app.application_id).status == "document_uploaded"

    repo.claim_for_scoring(app.application_id)
    score_rec = repo.save_score_result(
        app.application_id,
        ScoreRecord(
            score_id="SCR-C1",
            application_id=app.application_id,
            document_id=doc1.document_id,
            document_version=1,
            document_sha256=doc1.sha256,
            graph_thread_id=app.application_id,
            is_current=True,
            payload={
                "application_id": app.application_id,
                "document_version": 1,
                "document_sha256": doc1.sha256,
                "flags": [],
                "verified_net_salary": 90_000,
                "raw_probability": 0.11,
                "calibrated_probability": 0.12,
                "calibrated_risk_display": "12.00%",
                "zone": "low",
                "top_factors": [],
                "top_factors_note": "assoc",
                "recommendation": "approve_eligible",
                "applicable_rule_ids": ["R-5.1"],
                "supporting_rules": [],
                "memo_text": "Memo",
                "memo_source": "template",
                "requires_second_review": False,
                "pending_stage": "human_approval",
                "model_version": "xgb",
                "calibrator_version": "iso",
                "policy_version": "v1.1",
                "model_hash": "h" * 64,
                "scored_at": utc_now_iso(),
                "errors": [],
            },
            model_hash="h" * 64,
            policy_version="v1.1",
            thresholds={"t_low": 0.132, "t_high": 0.290},
            scored_at=utc_now_iso(),
        ),
        new_status="pending_review",
    )
    assert score_rec.is_current is True
    assert repo.get_score_result(app.application_id) is not None

    # Uploading v2 invalidates score
    pdf_bytes_v2 = b"%PDF-1.4\n%fake content v2\nSYNTHETIC DOCUMENT - DEMO ONLY\n%%EOF"
    doc2 = repo.add_document(
        app.application_id,
        DocumentRecord(
            document_id="DOC-C2",
            application_id=app.application_id,
            version=0,
            original_filename="slip2.pdf",
            content_type="application/pdf",
            size_bytes=len(pdf_bytes_v2),
            sha256="b" * 64,
            page_count=1,
            demo_marker_verified=True,
            uploaded_at=utc_now_iso(),
            content=pdf_bytes_v2,
            uploaded_by=off1.id,
        ),
    )
    assert doc2.version == 2
    assert repo.get_score_result(app.application_id) is None

    # Score v2 & save two-step decision
    repo.claim_for_scoring(app.application_id)
    sc2 = repo.save_score_result(
        app.application_id,
        ScoreRecord(
            score_id="SCR-C2",
            application_id=app.application_id,
            document_id=doc2.document_id,
            document_version=2,
            document_sha256=doc2.sha256,
            graph_thread_id=app.application_id,
            is_current=True,
            payload={
                "application_id": app.application_id,
                "document_version": 2,
                "document_sha256": doc2.sha256,
                "flags": [],
                "verified_net_salary": 90_000,
                "raw_probability": 0.35,
                "calibrated_probability": 0.36,
                "calibrated_risk_display": "36.00%",
                "zone": "high",
                "top_factors": [],
                "top_factors_note": "assoc",
                "recommendation": "recommend_decline",
                "applicable_rule_ids": ["R-5.3"],
                "supporting_rules": [],
                "memo_text": "Memo",
                "memo_source": "template",
                "requires_second_review": True,
                "pending_stage": "human_approval",
                "model_version": "xgb",
                "calibrator_version": "iso",
                "policy_version": "v1.1",
                "model_hash": "h" * 64,
                "scored_at": utc_now_iso(),
                "errors": [],
            },
            model_hash="h" * 64,
            policy_version="v1.1",
            thresholds={"t_low": 0.132, "t_high": 0.290},
            scored_at=utc_now_iso(),
        ),
        new_status="pending_review",
    )
    repo.save_decision(
        app.application_id,
        DecisionRecord(
            decision_id="DEC-C1",
            application_id=app.application_id,
            score_result_id=sc2.score_id,
            graph_thread_id=app.application_id,
            status="awaiting_second_review",
            action="decline",
            reason="High risk",
            officer_id=off1.id,
            requires_second_review=True,
            pending_stage="second_review",
            final_action=None,
            first_review={"officer_id": off1.id, "action": "decline", "reason": "High risk"},
            second_review=None,
            audit_id=None,
            decided_at=utc_now_iso(),
        ),
        new_status="awaiting_second_review",
    )
    repo.save_decision(
        app.application_id,
        DecisionRecord(
            decision_id="DEC-C2",
            application_id=app.application_id,
            score_result_id=sc2.score_id,
            graph_thread_id=app.application_id,
            status="decided",
            action="decline",
            reason="Concur",
            officer_id=off1.id,
            second_officer_id=off2.id,
            requires_second_review=True,
            pending_stage=None,
            final_action="decline",
            first_review={"officer_id": off1.id, "action": "decline", "reason": "High risk"},
            second_review={"officer_id": off2.id, "action": "decline", "reason": "Concur"},
            audit_id="AUD-TEST01",
            decided_at=utc_now_iso(),
        ),
        new_status="decided",
    )
    with pytest.raises(InvalidStateError):
        repo.update_status(app.application_id, "received")

    # Enriched list metadata (Day 21 A2)
    enriched, e_total = repo.list_applications_enriched(limit=10, offset=0)
    assert e_total >= 1
    e_row = next(x for x in enriched if x.record.application_id == app.application_id)
    assert e_row.latest_document_version == 2
    assert e_row.latest_zone == "high"
    assert e_row.latest_recommendation == "recommend_decline"
    assert e_row.requires_second_review is True

    # Audit append & verify
    e1 = repo.append_audit_event(
        actor=off1.id,
        action="application_created",
        entity="application",
        entity_id=app.application_id,
        request_id="req-1",
        payload={"float_val": 0.1234, "nested": {"ok": True}},
    )
    e2 = repo.append_audit_event(
        actor=off2.id,
        action="second_review",
        entity="application",
        entity_id=app.application_id,
        request_id="req-2",
        payload={"audit_id": "AUD-TEST01"},
    )
    assert e2.seq == e1.seq + 1
    ok, broken, msg = verify_audit_chain(repo.list_audit_events())
    assert ok is True, msg
    assert broken is None


@pytest.mark.skipif(not RUN_DB_TESTS, reason="Postgres DB tests require RUN_DB_TESTS=1")
def test_postgres_migrations_constraints_concurrency_audit_checkpointer_and_purge(
    tmp_path: Path,
) -> None:
    """Comprehensive temporary-schema DB tests against Neon Postgres."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    db_url = load_database_url()
    schema = _make_temp_schema_name()

    try:
        # 1. Migration idempotency + checksum tamper refusal
        res1 = run_migrations(db_url=db_url, schema=schema, setup_checkpointer=True)
        assert "001_init.sql" in res1["applied_now"]
        assert "checkpoints" in res1["tables"]
        res2 = run_migrations(db_url=db_url, schema=schema, setup_checkpointer=True)
        assert res2["applied_now"] == []
        assert "001_init.sql" in res2["already_applied"]

        bad_mig_dir = tmp_path / "migs"
        bad_mig_dir.mkdir()
        (bad_mig_dir / "001_init.sql").write_text("-- tampered sql", encoding="utf-8")
        with pytest.raises(MigrationChecksumError):
            run_migrations(db_url=db_url, schema=schema, migrations_dir=bad_mig_dir, setup_checkpointer=False)

        pool = create_app_pool(db_url=db_url, min_size=2, max_size=6)
        pool.open(wait=True, timeout=15.0)
        try:
            repo = PostgresRepository(pool=pool, schema=schema)
            off1 = create_officer_account(
                repo, email="db_off1@example.test", full_name="DB Officer", password="ValidPass#1", role="officer", officer_id="OFF-DB1"
            )
            off2 = create_officer_account(
                repo, email="db_sen1@example.test", full_name="DB Senior", password="ValidPass#2", role="senior_officer", officer_id="OFF-DB2"
            )
            now = utc_now_iso()
            app = ApplicationRecord(
                application_id="APP-DBRACE1",
                status="received",
                full_name="Test Applicant",
                employer_name="Demo Co",
                designation="Dev",
                employment_years=2.0,
                declared_monthly_income=80_000,
                requested_loan_amount=300_000,
                loan_term_months=24,
                model_inputs={"ext_source_1": 0.5},
                client_reference=None,
                created_by=off1.id,
                created_at=now,
                updated_at=now,
            )
            repo.create_application(app)
            pdf_bytes = b"%PDF-1.4\n%db test\nSYNTHETIC DOCUMENT - DEMO ONLY\n%%EOF"
            repo.add_document(
                app.application_id,
                DocumentRecord(
                    document_id="DOC-DB1",
                    application_id=app.application_id,
                    version=0,
                    original_filename="slip.pdf",
                    content_type="application/pdf",
                    size_bytes=len(pdf_bytes),
                    sha256="c" * 64,
                    page_count=1,
                    demo_marker_verified=True,
                    uploaded_at=utc_now_iso(),
                    content=pdf_bytes,
                    uploaded_by=off1.id,
                ),
            )

            # 2. Concurrent claim_for_scoring across 4 threads -> strictly 1 winner
            def _try_claim(_idx: int) -> str:
                try:
                    repo.claim_for_scoring(app.application_id)
                    return "won"
                except ConflictError:
                    return "conflict"

            with ThreadPoolExecutor(max_workers=4) as ex:
                outcomes = list(ex.map(_try_claim, range(4)))
            assert outcomes.count("won") == 1
            assert outcomes.count("conflict") == 3
            repo.release_scoring_claim(app.application_id, "document_uploaded")

            # 3. DB CHECK constraints enforcement
            with pool.connection() as conn:
                with pytest.raises(psycopg.errors.CheckViolation):
                    with conn.transaction():
                        conn.execute(
                            f"""
                            INSERT INTO {schema}.applications (
                                id, full_name, employer_name, employment_years,
                                declared_monthly_income, requested_loan_amount, loan_term_months,
                                model_inputs, status, created_by
                            ) VALUES ('APP-BAD', 'A', 'B', 1.0, 50000, 200000, 12, '{{}}'::jsonb, 'bogus_status', %s)
                            """,
                            (off1.id,),
                        )
                with pytest.raises(psycopg.errors.CheckViolation):
                    with conn.transaction():
                        conn.execute(
                            f"""
                            INSERT INTO {schema}.score_results (
                                id, application_id, document_id, raw_probability, calibrated_probability,
                                zone, flags, recommendation, requires_second_review, factors,
                                supporting_rules, memo, memo_source, errors, model_sha256,
                                model_version, calibrator_version, policy_version, thresholds,
                                graph_thread_id, payload
                            ) VALUES (
                                'SCR-BAD', %s, 'DOC-DB1', 1.5, 0.2, 'low', '[]'::jsonb,
                                'approve_eligible', false, '[]'::jsonb, '[]'::jsonb, 'm', 'template',
                                '[]'::jsonb, 'h', 'm', 'c', 'v1.1', '{{}}'::jsonb, 't', '{{}}'::jsonb
                            )
                            """,
                            (app.application_id,),
                        )

            # 4. Concurrent audit_log writes stay strictly linear under advisory lock
            def _write_audit(i: int) -> int:
                entry = repo.append_audit_event(
                    actor=off2.id,
                    action="concurrent_test",
                    entity="application",
                    entity_id=app.application_id,
                    request_id=f"req-c-{i}",
                    payload={"idx": i, "prob": 0.12345},
                )
                return entry.seq

            with ThreadPoolExecutor(max_workers=5) as ex:
                seqs = list(ex.map(_write_audit, range(10)))
            assert len(set(seqs)) == 10
            all_entries = repo.list_audit_events()
            ok, broken_seq, msg = verify_audit_chain(all_entries)
            assert ok is True, msg
            assert broken_seq is None

            # 5. Audit trigger blocks UPDATE, DELETE, TRUNCATE
            with pool.connection() as conn:
                for sql in (
                    f"UPDATE {schema}.audit_log SET actor = 'evil' WHERE seq = 1",
                    f"DELETE FROM {schema}.audit_log WHERE seq = 1",
                    f"TRUNCATE TABLE {schema}.audit_log",
                ):
                    with pytest.raises(psycopg.errors.RaiseException):
                        with conn.transaction():
                            conn.execute(sql)

            # 6. PostgresSaver interrupt + resume across two fresh saver instances (simulated restart)
            class _MiniState(TypedDict, total=False):
                step1: str
                decision: str

            def _node1(_st: _MiniState) -> dict[str, Any]:
                return {"step1": "done"}

            def _node2(_st: _MiniState) -> dict[str, Any]:
                ans = interrupt({"stage": "human_approval"})
                return {"decision": str(ans)}

            builder = StateGraph(_MiniState)
            builder.add_node("n1", _node1)
            builder.add_node("n2", _node2)
            builder.add_edge(START, "n1")
            builder.add_edge("n1", "n2")
            builder.add_edge("n2", END)

            cp_pool1 = create_checkpoint_pool(db_url=db_url, schema=schema, min_size=1, max_size=2)
            cp_pool1.open(wait=True, timeout=15.0)
            try:
                g1 = builder.compile(checkpointer=SchemaPostgresSaver(cp_pool1, schema=schema))
                out1 = g1.invoke({"step1": "init"}, {"configurable": {"thread_id": app.application_id}})
                assert "__interrupt__" in out1
            finally:
                cp_pool1.close()

            cp_pool2 = create_checkpoint_pool(db_url=db_url, schema=schema, min_size=1, max_size=2)
            cp_pool2.open(wait=True, timeout=15.0)
            try:
                g2 = builder.compile(checkpointer=SchemaPostgresSaver(cp_pool2, schema=schema))
                snap = g2.get_state({"configurable": {"thread_id": app.application_id}})
                assert snap.next == ("n2",)
                out2 = g2.invoke(Command(resume="approved"), {"configurable": {"thread_id": app.application_id}})
                assert out2["decision"] == "approved"
            finally:
                cp_pool2.close()

            # 7. purge-demo-data deletes apps/docs/scores/decisions/checkpoints/drift_observations, keeps officers/audit/daily_usage/policy_rules
            from datetime import datetime, timezone
            from api.errors import DailyQuotaReachedError
            from api.repository import DriftObservationRecord

            repo.claim_for_scoring(app.application_id)
            repo.save_score_result(
                app.application_id,
                ScoreRecord(
                    score_id="SCR-DB1",
                    application_id=app.application_id,
                    document_id="DOC-DB1",
                    document_version=0,
                    document_sha256="c" * 64,
                    graph_thread_id=app.application_id,
                    is_current=True,
                    payload={"calibrated_probability": 0.14, "zone": "medium"},
                    model_hash="h" * 64,
                    policy_version="v1.1",
                    thresholds={"t_low": 0.132, "t_high": 0.290},
                    scored_at=utc_now_iso(),
                ),
                new_status="pending_review",
            )
            repo.save_drift_observation(
                DriftObservationRecord(
                    observation_id="DRF-TEST0001",
                    application_id=app.application_id,
                    score_result_id="SCR-DB1",
                    created_at=utc_now_iso(),
                    calibrated_probability=0.14,
                    zone="medium",
                    inputs={"EXT_SOURCE_2": 0.55},
                )
            )
            assert len(repo.list_drift_observations()) == 1

            # Concurrent daily_usage atomic cap test (daily_limit=1 across 2 threads)
            for idx in (1, 2):
                c_app = ApplicationRecord(
                    application_id=f"APP-CAP{idx}",
                    status="received",
                    full_name="Cap Applicant",
                    employer_name="Demo Co",
                    designation="Dev",
                    employment_years=2.0,
                    declared_monthly_income=80_000,
                    requested_loan_amount=300_000,
                    loan_term_months=24,
                    model_inputs={"ext_source_1": 0.5},
                    client_reference=None,
                    created_by=off1.id,
                    created_at=now,
                    updated_at=now,
                )
                repo.create_application(c_app)
                repo.add_document(
                    c_app.application_id,
                    DocumentRecord(
                        document_id=f"DOC-CAP{idx}",
                        application_id=c_app.application_id,
                        version=1,
                        original_filename="c.pdf",
                        content_type="application/pdf",
                        size_bytes=len(pdf_bytes),
                        sha256="c" * 64,
                        page_count=1,
                        demo_marker_verified=True,
                        uploaded_at=utc_now_iso(),
                        content=pdf_bytes,
                        uploaded_by=off1.id,
                    ),
                )
            today_dt = datetime.now(timezone.utc)
            today_utc = today_dt.date()

            def _try_cap_claim(aid: str) -> str:
                try:
                    repo.claim_for_scoring(aid, daily_limit=1, now=today_dt)
                    return "ok"
                except DailyQuotaReachedError:
                    return "quota"

            with ThreadPoolExecutor(max_workers=2) as ex:
                cap_outcomes = list(ex.map(_try_cap_claim, ["APP-CAP1", "APP-CAP2"]))
            assert sorted(cap_outcomes) == ["ok", "quota"]

            # Re-running run_migrations is idempotent
            res_again = run_migrations(db_url=db_url, schema=schema, setup_checkpointer=True)
            assert res_again["applied_now"] == []

            purged = purge_demo_records(
                repo,
                demo_mode=True,
                yes_i_am_sure=True,
                db_url=db_url,
                schema=schema,
            )
            assert app.application_id in purged
            assert repo.get_application(app.application_id) is None
            assert len(repo.list_drift_observations()) == 0
            with pool.connection() as conn:
                du_row = conn.execute(f"SELECT score_runs FROM {schema}.daily_usage WHERE day = %s", (today_utc,)).fetchone()
                assert du_row is not None and int(du_row["score_runs"]) == 1
            assert len(repo.list_officers()) == 2
            assert len(repo.list_audit_events()) > 0
            with pool.connection() as conn:
                tbl_row = conn.execute("SELECT to_regclass('public.policy_rules') AS tbl").fetchone()
                if tbl_row is not None and tbl_row["tbl"] is not None:
                    pr_row = conn.execute("SELECT COUNT(*) AS cnt FROM public.policy_rules").fetchone()
                    assert pr_row is not None and int(pr_row["cnt"]) == 56

            # 8. Tamper simulation: disable trigger in test schema, modify row seq=2, verify-audit pinpoints seq=2
            with pool.connection() as conn:
                with conn.transaction():
                    conn.execute(f"ALTER TABLE {schema}.audit_log DISABLE TRIGGER ALL")
                    conn.execute(
                        f"UPDATE {schema}.audit_log SET payload = '{{\"tampered\": true}}'::jsonb WHERE seq = 2"
                    )
                    conn.execute(f"ALTER TABLE {schema}.audit_log ENABLE TRIGGER ALL")
            tampered_entries = repo.list_audit_events()
            ok_tamper, broken_at, reason = verify_audit_chain(tampered_entries)
            assert ok_tamper is False
            assert broken_at == 2
            assert "seq=2" in reason
        finally:
            pool.close()
    finally:
        drop_temp_schema(schema, db_url=db_url)
