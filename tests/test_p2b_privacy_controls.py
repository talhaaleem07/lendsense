"""Tests for P2b production privacy & security controls."""

from __future__ import annotations

import base64
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import io
import json
import logging
import os
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pytest
from reportlab.pdfgen import canvas

from agent.memo import build_memo_facts, build_template_memo, validate_memo_text
from api.config import PRODUCTION_ACK_LLM_DATA_VALUE, PRODUCTION_ACK_PII_VALUE, load_settings
from api.crypto import DocumentCryptoError, DocumentKeyring, decode_aes256_key, parse_encryption_keyring
from api.db import create_app_pool
from api.errors import API_LOGGER_NAME, scrub_sensitive_text
from api.migrations_runner import run_migrations
from api.repository import OfficerRecord, PostgresRepository
from api.security import create_access_token, hash_password
from src.extract import redact_sensitive
from tests.test_api import _build_test_client
from tests.test_security_day20 import TEST_ONLY_JWT_SECRET

RUN_DB_TESTS = os.getenv("RUN_DB_TESTS", "").strip() == "1"


def _b64_key(seed_byte: bytes) -> str:
    return base64.b64encode(seed_byte * 32).decode("ascii")


def _make_pdf(text: str) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.drawString(50, 750, text)
    c.showPage()
    c.save()
    return buf.getvalue()


def _prod_overrides(**extra: str) -> dict[str, str]:
    base = {
        "DEPLOYMENT_MODE": "production",
        "SAMPLES_ENABLED": "false",
        "DEMO_LOGIN_HINT": "false",
        "PRODUCTION_ACK_LLM_DATA": PRODUCTION_ACK_LLM_DATA_VALUE,
        "PRODUCTION_ACK_PII": PRODUCTION_ACK_PII_VALUE,
        "DOCUMENT_ENCRYPTION_KEY": _b64_key(b"K"),
        "DOCUMENT_ENCRYPTION_KEY_ID": "k1",
        "MIN_INPUT_COVERAGE": "0.5",
        "VISIBILITY_SCOPE": "own_and_assigned",
    }
    base.update(extra)
    return base


# ---------------------------------------------------------------------------
# A. Encryption at rest (AES-256-GCM + key rotation + startup fail-closed)
# ---------------------------------------------------------------------------
def test_aes256_gcm_roundtrip_tamper_wrong_key_and_rotation() -> None:
    k1 = _b64_key(b"A")
    k2 = _b64_key(b"B")
    assert len(decode_aes256_key(k1)) == 32

    kid1, keys1 = parse_encryption_keyring(primary_key_b64=k1, primary_key_id="k1")
    kr1 = DocumentKeyring(active_key_id=kid1, keys=keys1)
    assert kr1.enabled
    plaintext = b"%PDF-1.4\nhello world salary slip\n%%EOF"
    enc = kr1.encrypt(plaintext)
    assert enc.key_id == "k1"
    assert enc.ciphertext != plaintext
    assert kr1.decrypt(enc.ciphertext, key_id=enc.key_id, nonce=enc.nonce, tag=enc.tag) == plaintext

    # Tampered ciphertext fails
    bad_ct = bytes([enc.ciphertext[0] ^ 0xFF]) + enc.ciphertext[1:]
    with pytest.raises(DocumentCryptoError):
        kr1.decrypt(bad_ct, key_id=enc.key_id, nonce=enc.nonce, tag=enc.tag)

    # Wrong key fails
    kid_w, keys_w = parse_encryption_keyring(primary_key_b64=k2, primary_key_id="k1")
    kr_wrong = DocumentKeyring(active_key_id=kid_w, keys=keys_w)
    with pytest.raises(DocumentCryptoError):
        kr_wrong.decrypt(enc.ciphertext, key_id=enc.key_id, nonce=enc.nonce, tag=enc.tag)

    # Key rotation: active k2, k1 still in keyring
    kid_r, keys_r = parse_encryption_keyring(
        primary_key_b64=k2,
        primary_key_id="k2",
        retired_keyring_raw=f"k1:{k1},k2:{k2}",
    )
    kr_rot = DocumentKeyring(active_key_id=kid_r, keys=keys_r)
    assert kr_rot.decrypt(enc.ciphertext, key_id=enc.key_id, nonce=enc.nonce, tag=enc.tag) == plaintext
    enc2 = kr_rot.encrypt(plaintext)
    assert enc2.key_id == "k2"
    assert kr_rot.decrypt(enc2.ciphertext, key_id=enc2.key_id, nonce=enc2.nonce, tag=enc2.tag) == plaintext

    # Legacy null key_id passthrough
    assert kr_rot.decrypt(plaintext, key_id=None, nonce=None, tag=None) == plaintext


def test_production_startup_requires_valid_encryption_key(tmp_path: Path) -> None:
    base = {
        "ARTIFACTS_DIR": str(tmp_path / "artifacts"),
        "UPLOAD_DIR": str(tmp_path / "uploads"),
        "AUDIT_DIR": str(tmp_path / "audit"),
        "DB_PATH": str(tmp_path / "app.db"),
        "CHECKPOINT_DB_PATH": str(tmp_path / "cp.db"),
        "JWT_SECRET": "test-only-jwt-secret-at-least-32-chars-long",
        "DEPLOYMENT_MODE": "production",
        "SAMPLES_ENABLED": "false",
        "DEMO_LOGIN_HINT": "false",
        "PRODUCTION_ACK_LLM_DATA": PRODUCTION_ACK_LLM_DATA_VALUE,
        "PRODUCTION_ACK_PII": PRODUCTION_ACK_PII_VALUE,
    }
    with pytest.raises(ValueError, match="DOCUMENT_ENCRYPTION_KEY"):
        load_settings(load_env=False, overrides=base)

    with pytest.raises(ValueError, match="DOCUMENT_ENCRYPTION_KEY"):
        load_settings(load_env=False, overrides={**base, "DOCUMENT_ENCRYPTION_KEY": "not-valid-base64"})

    with pytest.raises(ValueError, match="32"):
        load_settings(
            load_env=False,
            overrides={**base, "DOCUMENT_ENCRYPTION_KEY": base64.b64encode(b"short").decode()},
        )


def test_secret_scrubbing_redacts_new_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCUMENT_ENCRYPTION_KEY", "supersecretvalue")
    monkeypatch.setenv("AUDIT_PII_KEY", "anothersecret")
    raw = "DOCUMENT_ENCRYPTION_KEY=supersecretvalue AUDIT_PII_KEY=anothersecret"
    scrubbed = scrub_sensitive_text(raw)
    assert "supersecretvalue" not in scrubbed
    assert "anothersecret" not in scrubbed


def test_production_upload_encrypts_at_rest_and_cleans_temp_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, cfg, repo, hdrs = _build_test_client(
        tmp_path / "prod_enc",
        monkeypatch,
        settings_overrides=_prod_overrides(MIN_INPUT_COVERAGE="0.0"),
        cal_prob=0.10,
        zone="low",
    )
    pdf_bytes = _make_pdf("Northwind Engineering Salary Slip Net Salary PKR 120000")
    with TestClient(app) as client:
        created = client.post(
            "/applications",
            headers=hdrs["OFF-01"],
            json={
                "full_name": "Amina Khan",
                "employer_name": "Northwind Engineering",
                "employment_years": 3.0,
                "declared_monthly_income": 120000,
                "requested_loan_amount": 300000,
                "loan_term_months": 12,
                "model_inputs": {},
            },
        )
        assert created.status_code == 201, created.text
        app_id = created.json()["application_id"]

        up = client.post(
            f"/applications/{app_id}/documents",
            headers=hdrs["OFF-01"],
            files={"file": ("slip.pdf", pdf_bytes, "application/pdf")},
        )
        assert up.status_code == 201, up.text
        assert up.json()["encrypted"] is True

        stored_doc = repo.get_latest_document(app_id)
        assert stored_doc is not None
        assert stored_doc.enc_key_id == "k1"
        assert stored_doc.enc_nonce is not None
        assert stored_doc.enc_tag is not None
        assert b"%PDF-" not in stored_doc.content

        scored = client.post(f"/applications/{app_id}/score", headers=hdrs["OFF-01"])
        assert scored.status_code == 200, scored.text
        # Temp PDF must always be cleaned up after scoring
        assert list(Path(cfg.upload_dir).glob("*.pdf")) == []


# ---------------------------------------------------------------------------
# B. Retention & Deletion
# ---------------------------------------------------------------------------
def test_retention_purge_and_senior_officer_delete_endpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, cfg, repo, hdrs = _build_test_client(
        tmp_path / "ret",
        monkeypatch,
        settings_overrides=_prod_overrides(MIN_INPUT_COVERAGE="0.0"),
        cal_prob=0.10,
        zone="low",
    )
    pdf_bytes = _make_pdf("Northwind Engineering Salary Slip Net Salary PKR 120000")
    with TestClient(app) as client:
        created = client.post(
            "/applications",
            headers=hdrs["OFF-01"],
            json={
                "full_name": "Bilal Ahmed",
                "employer_name": "Northwind Engineering",
                "employment_years": 4.0,
                "declared_monthly_income": 120000,
                "requested_loan_amount": 300000,
                "loan_term_months": 12,
                "model_inputs": {},
            },
        )
        app_id = created.json()["application_id"]
        up = client.post(
            f"/applications/{app_id}/documents",
            headers=hdrs["OFF-01"],
            files={"file": ("slip.pdf", pdf_bytes, "application/pdf")},
        )
        assert up.status_code == 201

        # Officer cannot delete document or application
        del_forbidden = client.request(
            "DELETE",
            f"/applications/{app_id}/documents/1",
            headers=hdrs["OFF-01"],
            json={"reason": "Customer withdrew request"},
        )
        assert del_forbidden.status_code == 403

        # Senior officer deletion requires valid reason
        del_bad = client.request(
            "DELETE",
            f"/applications/{app_id}/documents/1",
            headers=hdrs["OFF-02"],
            json={"reason": "no"},
        )
        assert del_bad.status_code == 422

        # Purge expired documents in future cutoff
        purged = repo.purge_expired_documents(
            older_than=datetime.now(timezone.utc) + timedelta(days=1),
            now=datetime.now(timezone.utc),
        )
        assert len(purged) == 1
        doc_after = repo.get_latest_document(app_id)
        assert doc_after is not None
        assert doc_after.content == b""
        assert doc_after.content_purged_at is not None
        assert doc_after.sha256

        # Scoring after purge fails cleanly
        rescore = client.post(f"/applications/{app_id}/score", headers=hdrs["OFF-02"])
        assert rescore.status_code == 409

        # Senior officer can delete document version and application
        del_doc = client.request(
            "DELETE",
            f"/applications/{app_id}/documents/1",
            headers=hdrs["OFF-02"],
            json={"reason": "Retention cleanup requested"},
        )
        assert del_doc.status_code == 200
        assert del_doc.json()["deleted"] is True

        del_app = client.request(
            "DELETE",
            f"/applications/{app_id}",
            headers=hdrs["OFF-02"],
            json={"reason": "Applicant erasure request"},
        )
        assert del_app.status_code == 200
        assert client.get(f"/applications/{app_id}", headers=hdrs["OFF-02"]).status_code == 404

        # Audit chain contains no raw applicant names/emails
        all_audit = repo.list_audit_events()
        audit_blob = json.dumps([e.payload for e in all_audit])
        assert "Bilal Ahmed" not in audit_blob
        assert "@" not in audit_blob


# ---------------------------------------------------------------------------
# C. Visibility Scope + Assignment
# ---------------------------------------------------------------------------
def test_visibility_scope_own_and_assigned_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _cfg, repo, hdrs = _build_test_client(
        tmp_path / "vis",
        monkeypatch,
        settings_overrides=_prod_overrides(MIN_INPUT_COVERAGE="0.0", VISIBILITY_SCOPE="own_and_assigned"),
        cal_prob=0.10,
        zone="low",
    )
    repo.create_officer(
        OfficerRecord(
            id="OFF-03",
            email="officer3@example.test",
            full_name="Officer Three",
            password_hash=hash_password("TestPass#26"),
            role="officer",
            active=True,
            failed_login_count=0,
            locked_until=None,
            created_at="2026-01-01T00:00:00+00:00",
        )
    )
    tok3, _jti3, _exp3, _dt3 = create_access_token(
        subject="OFF-03", role="officer", secret=TEST_ONLY_JWT_SECRET
    )
    hdrs["OFF-03"] = {"Authorization": f"Bearer {tok3}"}
    pdf_bytes = _make_pdf("Northwind Engineering Salary Slip Net Salary PKR 120000")
    with TestClient(app) as client:
        created = client.post(
            "/applications",
            headers=hdrs["OFF-01"],
            json={
                "full_name": "Zara Malik",
                "employer_name": "Northwind Engineering",
                "employment_years": 3.0,
                "declared_monthly_income": 120000,
                "requested_loan_amount": 300000,
                "loan_term_months": 12,
                "model_inputs": {},
            },
        )
        app_id = created.json()["application_id"]
        assert (
            client.post(
                f"/applications/{app_id}/documents",
                headers=hdrs["OFF-01"],
                files={"file": ("slip.pdf", pdf_bytes, "application/pdf")},
            ).status_code
            == 201
        )
        assert client.post(f"/applications/{app_id}/score", headers=hdrs["OFF-01"]).status_code == 200

        # Officer2 (not creator, not assigned) -> hidden in list and 404 on every endpoint
        list_o2 = client.get("/applications", headers=hdrs["OFF-03"])
        assert list_o2.status_code == 200
        assert all(it["application_id"] != app_id for it in list_o2.json()["items"])

        for method, path, body in (
            ("GET", f"/applications/{app_id}", None),
            ("POST", f"/applications/{app_id}/score", None),
            ("GET", f"/applications/{app_id}/review", None),
            ("GET", f"/applications/{app_id}/audit", None),
            ("POST", f"/applications/{app_id}/decision", {"action": "approve", "reason": "ok"}),
        ):
            r = client.request(method, path, headers=hdrs["OFF-03"], json=body)
            assert r.status_code == 404, f"{method} {path} -> {r.status_code}"

        # Admin -> 403 on application endpoints
        assert client.get(f"/applications/{app_id}", headers=hdrs["ADM-01"]).status_code == 403

        # Senior officer sees it and assigns to officer2
        assert client.get(f"/applications/{app_id}", headers=hdrs["OFF-02"]).status_code == 200
        assign = client.post(
            f"/applications/{app_id}/assign",
            headers=hdrs["OFF-02"],
            json={"assigned_to": "OFF-03"},
        )
        assert assign.status_code == 200
        assert assign.json()["assigned_to"] == "OFF-03"

        # Now officer2 can access it
        assert client.get(f"/applications/{app_id}", headers=hdrs["OFF-03"]).status_code == 200
        assert client.get(f"/applications/{app_id}/review", headers=hdrs["OFF-03"]).status_code == 200


# ---------------------------------------------------------------------------
# D & E. Pre-LLM Redaction & Log Hygiene
# ---------------------------------------------------------------------------
def test_redact_sensitive_positive_and_negative() -> None:
    sample = (
        "Employee: Sana Tariq\n"
        "Employer: Northwind Systems\n"
        "CNIC: 35202-1234567-1 and 3520212345671\n"
        "Email: sana.tariq@example.test\n"
        "IBAN: PK36SCBL0000001123456702\n"
        "Phone: +92-300-1234567 / 03001234567\n"
        "Account: 1234-5678-9012-3456\n"
        "Employee Ref: 98765432101\n"
        "Pay Period: January 2026\n"
        "Issue Date: 2026-01-31\n"
        "Gross Salary: PKR 145,000.00\n"
        "Net Salary: PKR 125,000\n"
    )
    out = redact_sensitive(sample)
    assert "35202-1234567-1" not in out
    assert "3520212345671" not in out
    assert "sana.tariq@example.test" not in out
    assert "PK36SCBL0000001123456702" not in out
    assert "1234567" not in out
    assert "1234-5678-9012-3456" not in out
    assert "98765432101" not in out

    # Negative checks: salary amounts, names, dates, pay period preserved
    assert "Sana Tariq" in out
    assert "Northwind Systems" in out
    assert "January 2026" in out
    assert "2026-01-31" in out
    assert "PKR 145,000.00" in out
    assert "PKR 125,000" in out


def test_production_log_and_audit_hygiene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    sentinel_name = "SENTINEL_BORROWER_X99"
    sentinel_email = "sentinel.borrower@example.test"
    sentinel_cnic = "35202-9988776-5"

    app, _cfg, repo, hdrs = _build_test_client(
        tmp_path / "hyg",
        monkeypatch,
        settings_overrides=_prod_overrides(MIN_INPUT_COVERAGE="0.0"),
        cal_prob=0.10,
        zone="low",
    )
    pdf_bytes = _make_pdf(
        f"Salary Slip {sentinel_name} CNIC {sentinel_cnic} Email {sentinel_email} Net Salary PKR 120000"
    )
    with caplog.at_level(logging.INFO, logger=API_LOGGER_NAME):
        with TestClient(app) as client:
            created = client.post(
                "/applications",
                headers=hdrs["OFF-01"],
                json={
                    "full_name": sentinel_name,
                    "employer_name": "Northwind Engineering",
                    "employment_years": 3.0,
                    "declared_monthly_income": 120000,
                    "requested_loan_amount": 300000,
                    "loan_term_months": 12,
                    "model_inputs": {},
                },
            )
            app_id = created.json()["application_id"]
            client.post(
                f"/applications/{app_id}/documents",
                headers=hdrs["OFF-01"],
                files={"file": ("slip.pdf", pdf_bytes, "application/pdf")},
            )
            client.post(f"/applications/{app_id}/score", headers=hdrs["OFF-01"])

    log_text = "\n".join(r.getMessage() for r in caplog.records)
    assert sentinel_name not in log_text
    assert sentinel_email not in log_text
    assert sentinel_cnic not in log_text

    audit_blob = json.dumps([e.payload for e in repo.list_audit_events()])
    assert sentinel_name not in audit_blob
    assert sentinel_email not in audit_blob
    assert sentinel_cnic not in audit_blob

    drift_blob = json.dumps([asdict(d) for d in repo.list_drift_observations()])
    assert sentinel_name not in drift_blob
    assert sentinel_cnic not in drift_blob


# ---------------------------------------------------------------------------
# F. Coverage Gate
# ---------------------------------------------------------------------------
def test_coverage_gate_below_and_above_threshold_and_demo_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Production mode with MIN_INPUT_COVERAGE=0.5 -> ~13/205 triggers gate
    app_gated, _cfg, repo_gated, hdrs = _build_test_client(
        tmp_path / "cov_gated",
        monkeypatch,
        settings_overrides=_prod_overrides(MIN_INPUT_COVERAGE="0.5"),
        cal_prob=0.10,
        zone="low",
    )
    pdf_bytes = _make_pdf("Northwind Engineering Salary Slip Net Salary PKR 120000")
    with TestClient(app_gated) as client:
        created = client.post(
            "/applications",
            headers=hdrs["OFF-01"],
            json={
                "full_name": "Nadia Raza",
                "employer_name": "Northwind Engineering",
                "employment_years": 3.0,
                "declared_monthly_income": 120000,
                "requested_loan_amount": 300000,
                "loan_term_months": 12,
                "model_inputs": {},
            },
        )
        app_id = created.json()["application_id"]
        client.post(
            f"/applications/{app_id}/documents",
            headers=hdrs["OFF-01"],
            files={"file": ("slip.pdf", pdf_bytes, "application/pdf")},
        )
        scored = client.post(f"/applications/{app_id}/score", headers=hdrs["OFF-01"])
        assert scored.status_code == 200, scored.text
        body = scored.json()
        assert body["score_status"] == "insufficient_inputs"
        assert body["calibrated_probability"] is None
        assert body["raw_probability"] is None
        assert body["calibrated_risk_display"] == "Insufficient inputs"
        assert body["zone"] == "unavailable"
        assert body["recommendation"] == "manual_review"
        assert "insufficient_model_inputs" in body["rule_reasons"]
        assert "%" not in body["memo_text"]

        review = client.get(f"/applications/{app_id}/review", headers=hdrs["OFF-01"])
        assert review.status_code == 200
        rbody = review.json()
        assert rbody["score_status"] == "insufficient_inputs"
        assert rbody["calibrated_probability"] is None
        assert rbody["calibrated_risk_display"] == "Insufficient inputs"

        gated_events = [e for e in repo_gated.list_audit_events() if e.action == "score_coverage_gated"]
        assert len(gated_events) == 1
        assert gated_events[0].payload["risk_shown"] is False
        assert gated_events[0].payload["calibrated_probability_audit"] == pytest.approx(0.10)

    # 2. Above threshold: MIN_INPUT_COVERAGE=0.05 with >= 11 inputs -> scored normally
    app_ok, _cfg2, _repo2, hdrs2 = _build_test_client(
        tmp_path / "cov_ok",
        monkeypatch,
        settings_overrides=_prod_overrides(MIN_INPUT_COVERAGE="0.05"),
        cal_prob=0.10,
        zone="low",
    )
    with TestClient(app_ok) as client:
        created = client.post(
            "/applications",
            headers=hdrs2["OFF-01"],
            json={
                "full_name": "Nadia Raza",
                "employer_name": "Northwind Engineering",
                "employment_years": 3.0,
                "declared_monthly_income": 120000,
                "requested_loan_amount": 300000,
                "loan_term_months": 12,
                "model_inputs": {"ext_source_2": 0.72, "ext_source_3": 0.65},
            },
        )
        app_id2 = created.json()["application_id"]
        client.post(
            f"/applications/{app_id2}/documents",
            headers=hdrs2["OFF-01"],
            files={"file": ("slip.pdf", pdf_bytes, "application/pdf")},
        )
        scored2 = client.post(f"/applications/{app_id2}/score", headers=hdrs2["OFF-01"])
        assert scored2.status_code == 200
        assert scored2.json()["score_status"] == "scored"
        assert scored2.json()["calibrated_probability"] == pytest.approx(0.10)


def test_gated_memo_passes_memo_post_checks() -> None:
    state: dict[str, Any] = {
        "application_id": "APP-GATE-1",
        "application_date": "2026-01-31",
        "form": {
            "full_name": "Nadia Raza",
            "employer_name": "Northwind",
            "declared_monthly_income": 120000,
            "requested_loan_amount": 300000,
            "loan_term_months": 12,
        },
        "extraction": {"employer_name": "Northwind"},
        "verification": {"verified_net_salary": 120000, "flags": [], "eligibility_findings": []},
        "score": {
            "score_status": "insufficient_inputs",
            "input_coverage": 13 / 205,
            "supplied_inputs_count": 13,
            "total_model_features": 205,
            "calibrated_probability": 0.10,
            "zone": "low",
        },
        "explanation": {"top_factors": []},
        "policy": {
            "recommendation": "manual_review",
            "requires_second_review": False,
            "applicable_rule_ids": ["R-1.3", "R-1.4"],
            "rule_reasons": {"insufficient_model_inputs": "Insufficient model inputs."},
        },
    }
    facts = build_memo_facts(state)
    assert facts["calibrated_risk_pct"] == "N/A"
    memo = build_template_memo(facts)
    assert "%" not in memo
    assert "insufficient_model_inputs" in memo
    assert validate_memo_text(memo, facts) == []


# ---------------------------------------------------------------------------
# Postgres Temp Schema Migration 005 Test
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not RUN_DB_TESTS, reason="Set RUN_DB_TESTS=1 to test migration 005 on temp schema.")
def test_migration_005_privacy_controls_temp_schema(tmp_path: Path) -> None:
    import uuid

    db_url = os.environ["DATABASE_URL"]
    schema = f"test_{uuid.uuid4().hex[:10]}"
    pool = create_app_pool(db_url=db_url, min_size=1, max_size=2)
    pool.open(wait=True, timeout=15.0)
    try:
        summary = run_migrations(db_url=db_url, schema=schema, setup_checkpointer=False)
        assert "005_privacy_controls.sql" in summary["applied_now"]
        repo = PostgresRepository(pool=pool, schema=schema)
        with pool.connection() as conn:
            cols_doc = {
                r[0]
                for r in conn.execute(
                    "SELECT column_name FROM information_schema.columns WHERE table_schema = %s AND table_name = 'documents'",
                    (schema,),
                ).fetchall()
            }
            assert {"enc_key_id", "enc_nonce", "enc_tag", "content_purged_at"}.issubset(cols_doc)
            cols_app = {
                r[0]
                for r in conn.execute(
                    "SELECT column_name FROM information_schema.columns WHERE table_schema = %s AND table_name = 'applications'",
                    (schema,),
                ).fetchall()
            }
            assert "assigned_to" in cols_app
            cols_score = {
                r[0]
                for r in conn.execute(
                    "SELECT column_name FROM information_schema.columns WHERE table_schema = %s AND table_name = 'score_results'",
                    (schema,),
                ).fetchall()
            }
            assert {"input_coverage", "score_status"}.issubset(cols_score)
            assert repo.list_officers() == []
    finally:
        with pool.connection() as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        pool.close()
