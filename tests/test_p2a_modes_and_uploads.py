"""P2a tests: deployment modes, fail-closed startup, hardened PDF validation, /config, and path guard."""

from __future__ import annotations

import io
import os
from pathlib import Path
import uuid

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver
import psycopg
from psycopg import sql
from pypdf import PdfWriter
import pytest
from reportlab.pdfgen import canvas

from api.config import (
    PRODUCTION_ACK_LLM_DATA_VALUE,
    PRODUCTION_ACK_PII_VALUE,
    PROJECT_ROOT,
    load_settings,
)
from api.db import create_app_pool, validate_schema_name
from api.deps import ServiceOverrides
from api.main import create_app
from api.manage import create_officer_account
from api.migrations_runner import run_migrations
from api.repository import InMemoryRepository, OfficerRecord, PostgresRepository, utc_now_iso
from api.security import hash_password
from api.storage import ScanResult
from src import extract
from src.policy_docs import parse_rules
from src.policy_store import FakeEmbeddingClient, InMemoryPolicyStore, ingest_policy_to_store, load_database_url
from tests.test_security_day20 import (
    TEST_ONLY_JWT_SECRET,
    FakeLLMClient,
    _clean_extraction_json,
    _make_fake_scorer,
    _make_test_settings,
)

RUN_DB_TESTS = os.getenv("RUN_DB_TESTS", "").strip() == "1"


def _prod_ack_overrides(**extra: str) -> dict[str, str]:
    base = {
        "DEPLOYMENT_MODE": "production",
        "SAMPLES_ENABLED": "false",
        "DEMO_LOGIN_HINT": "false",
        "PRODUCTION_ACK_LLM_DATA": PRODUCTION_ACK_LLM_DATA_VALUE,
        "PRODUCTION_ACK_PII": PRODUCTION_ACK_PII_VALUE,
        "DOCUMENT_ENCRYPTION_KEY": __import__("base64").b64encode(b"P" * 32).decode("ascii"),
        "MIN_INPUT_COVERAGE": "0.0",
    }
    base.update(extra)
    return base


def _make_text_pdf(pages: int = 1, text: str = "Northwind Engineering Salary Slip PKR 120000") -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    for i in range(pages):
        c.drawString(50, 750, f"Page {i + 1}: {text}")
        c.showPage()
    c.save()
    return buf.getvalue()


def _make_encrypted_pdf() -> bytes:
    writer = PdfWriter()
    writer.append(io.BytesIO(_make_text_pdf(1)))
    writer.encrypt("user-pw", "owner-pw")
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def _build_mode_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    settings_overrides: dict[str, str] | None = None,
    document_scanner: object | None = None,
):
    monkeypatch.setattr(extract, "ALLOWED_SLIP_DIRS", extract.ALLOWED_SLIP_DIRS)
    settings = _make_test_settings(tmp_path, **(settings_overrides or {}))
    repo = InMemoryRepository()
    repo.create_officer(
        OfficerRecord(
            id="OFF-P2A",
            email="officer1@example.test",
            full_name="Officer One",
            password_hash=hash_password("ValidPass#1"),
            role="officer",
            active=True,
            failed_login_count=0,
            locked_until=None,
            created_at=utc_now_iso(),
        )
    )
    rules = parse_rules(Path("policy/lending_policy.md").read_text(encoding="utf-8"))
    store = InMemoryPolicyStore()
    embedder = FakeEmbeddingClient(output_dim=64)
    ingest_policy_to_store(store=store, rules=rules, embedder=embedder)
    app = create_app(
        settings=settings,
        services=ServiceOverrides(
            repository=repo,
            llm_client=FakeLLMClient(responses=[_clean_extraction_json()]),
            embedder=embedder,
            policy_store=store,
            fake_scorer=_make_fake_scorer(),
            checkpointer=MemorySaver(),
            enable_rag_answer=False,
            use_db_pool=False,
            document_scanner=document_scanner,  # type: ignore[arg-type]
        ),
    )
    return app, settings, repo


def test_deployment_modes_legacy_alias_and_fail_closed_startup(tmp_path: Path) -> None:
    base = {
        "JWT_SECRET": TEST_ONLY_JWT_SECRET,
        "UPLOAD_DIR": str(tmp_path / "uploads"),
        "API_DB_PATH": str(tmp_path / "api.sqlite"),
        "CHECKPOINT_DB_PATH": str(tmp_path / "cp.sqlite"),
        "AUDIT_DIR": str(tmp_path / "audit"),
    }

    # Default is demo (2 MB / 3 pages)
    s_default = load_settings(load_env=False, overrides=base)
    assert s_default.deployment_mode == "demo"
    assert s_default.demo_mode is True
    assert s_default.samples_enabled is True
    assert s_default.max_upload_bytes == 2 * 1024 * 1024
    assert s_default.max_pdf_pages == 3

    # Legacy DEMO_MODE=true -> demo
    s_alias_demo = load_settings(load_env=False, overrides={**base, "DEMO_MODE": "true"})
    assert s_alias_demo.deployment_mode == "demo"

    # Conflicting DEPLOYMENT_MODE and DEMO_MODE -> ValueError
    with pytest.raises(ValueError, match="conflict"):
        load_settings(load_env=False, overrides={**base, "DEPLOYMENT_MODE": "production", "DEMO_MODE": "true"})

    # Production without acks -> fail closed
    for missing_overrides in (
        {"DEPLOYMENT_MODE": "production", "SAMPLES_ENABLED": "false"},
        {"DEPLOYMENT_MODE": "production", "SAMPLES_ENABLED": "false", "PRODUCTION_ACK_LLM_DATA": "wrong"},
        {
            "DEPLOYMENT_MODE": "production",
            "SAMPLES_ENABLED": "false",
            "PRODUCTION_ACK_LLM_DATA": PRODUCTION_ACK_LLM_DATA_VALUE,
        },
        {**_prod_ack_overrides(), "DEMO_LOGIN_HINT": "true"},
        {**_prod_ack_overrides(), "SAMPLES_ENABLED": "true"},
    ):
        with pytest.raises(ValueError):
            load_settings(load_env=False, overrides={**base, **missing_overrides})

    # Valid production -> 5 MB / 10 pages defaults
    s_prod = load_settings(load_env=False, overrides={**base, **_prod_ack_overrides()})
    assert s_prod.deployment_mode == "production"
    assert s_prod.demo_mode is False
    assert s_prod.samples_enabled is False
    assert s_prod.max_upload_bytes == 5 * 1024 * 1024
    assert s_prod.max_pdf_pages == 10

    # mlruns/ is blocked for upload_dir and extract.register_allowed_slip_dir
    with pytest.raises(ValueError):
        load_settings(load_env=False, overrides={**base, "UPLOAD_DIR": str(PROJECT_ROOT / "mlruns")})
    with pytest.raises(ValueError):
        extract.register_allowed_slip_dir(PROJECT_ROOT / "mlruns")


def test_upload_validation_matrix_dedupe_quota_scanner_and_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, settings, _repo = _build_mode_app(
        tmp_path,
        monkeypatch,
        settings_overrides=_prod_ack_overrides(MAX_DOCUMENTS_PER_APP="2", MAX_PDF_PAGES="4"),
    )
    with TestClient(app) as client:
        # Public /config
        cfg = client.get("/config")
        assert cfg.status_code == 200
        cfg_json = cfg.json()
        assert cfg_json["deployment_mode"] == "production"
        assert cfg_json["demo_mode"] is False
        assert cfg_json["samples_enabled"] is False
        assert cfg_json["max_pdf_pages"] == 4
        assert cfg_json["password_policy"]["min_length"] == 8

        tok = client.post("/auth/login", json={"email": "officer1@example.test", "password": "ValidPass#1"}).json()["access_token"]
        hdr = {"Authorization": f"Bearer {tok}"}
        aid = client.post(
            "/applications",
            headers=hdr,
            json={
                "full_name": "Nadia Tahir",
                "employer_name": "Northwind Engineering",
                "designation": "Engineer",
                "employment_years": 3.0,
                "declared_monthly_income": 120000,
                "requested_loan_amount": 400000,
                "loan_term_months": 24,
                "model_inputs": {},
            },
        ).json()["application_id"]

        # 1. Encrypted PDF -> document_encrypted
        r_enc = client.post(
            f"/applications/{aid}/documents",
            headers=hdr,
            files={"file": ("enc.pdf", _make_encrypted_pdf(), "application/pdf")},
        )
        assert r_enc.status_code == 422 and r_enc.json()["error"]["code"] == "document_encrypted"

        # 2. Active content (/JavaScript and /EmbeddedFile) -> document_active_content
        js_pdf = _make_text_pdf(1) + b"\n% /JavaScript /OpenAction << /S /JavaScript >>\n"
        r_js = client.post(
            f"/applications/{aid}/documents",
            headers=hdr,
            files={"file": ("js.pdf", js_pdf, "application/pdf")},
        )
        assert r_js.status_code == 422 and r_js.json()["error"]["code"] == "document_active_content"

        emb_pdf = _make_text_pdf(1) + b"\n% /EmbeddedFile\n"
        r_emb = client.post(
            f"/applications/{aid}/documents",
            headers=hdr,
            files={"file": ("emb.pdf", emb_pdf, "application/pdf")},
        )
        assert r_emb.status_code == 422 and r_emb.json()["error"]["code"] == "document_active_content"

        # 3. Too many pages (>4) -> document_too_many_pages
        r_pages = client.post(
            f"/applications/{aid}/documents",
            headers=hdr,
            files={"file": ("p5.pdf", _make_text_pdf(5), "application/pdf")},
        )
        assert r_pages.status_code == 422 and r_pages.json()["error"]["code"] == "document_too_many_pages"

        # 4. Empty / scanned PDF -> document_no_text
        r_notext = client.post(
            f"/applications/{aid}/documents",
            headers=hdr,
            files={"file": ("scan.pdf", _make_text_pdf(1, text="   "), "application/pdf")},
        )
        assert r_notext.status_code == 422 and r_notext.json()["error"]["code"] == "document_no_text"

        # 5. Valid real PDF without demo marker succeeds in production + SHA-256 dedupe + quota
        real_pdf_1 = _make_text_pdf(1, text="Employee: Nadia Tahir Employer: Northwind Engineering Net Salary: PKR 120000 Month: 2026-11")
        r_ok1 = client.post(
            f"/applications/{aid}/documents",
            headers=hdr,
            files={"file": ("../../slip_nov.pdf", real_pdf_1, "application/pdf")},
        )
        assert r_ok1.status_code == 201
        d1 = r_ok1.json()
        assert d1["version"] == 1
        assert d1["demo_marker_verified"] is False
        assert d1["original_filename"] == "slip_nov.pdf"

        # Dedupe: uploading identical bytes returns existing version 1
        r_dup = client.post(
            f"/applications/{aid}/documents",
            headers=hdr,
            files={"file": ("copy.pdf", real_pdf_1, "application/pdf")},
        )
        assert r_dup.status_code == 201
        assert r_dup.json()["document_id"] == d1["document_id"]
        assert r_dup.json()["version"] == 1

        # Second distinct PDF -> version 2
        real_pdf_2 = _make_text_pdf(1, text="Employee: Nadia Tahir Employer: Northwind Engineering Net Salary: PKR 125000 Month: 2026-12")
        r_ok2 = client.post(
            f"/applications/{aid}/documents",
            headers=hdr,
            files={"file": ("slip_dec.pdf", real_pdf_2, "application/pdf")},
        )
        assert r_ok2.status_code == 201 and r_ok2.json()["version"] == 2

        # Third distinct PDF hits max_documents_per_app=2 -> document_quota_exceeded
        real_pdf_3 = _make_text_pdf(1, text="Employee: Nadia Tahir Employer: Northwind Engineering Net Salary: PKR 130000 Month: 2027-01")
        r_quota = client.post(
            f"/applications/{aid}/documents",
            headers=hdr,
            files={"file": ("slip_jan.pdf", real_pdf_3, "application/pdf")},
        )
        assert r_quota.status_code == 422 and r_quota.json()["error"]["code"] == "document_quota_exceeded"

        # Scoring works end-to-end in production mode (upload_dir registered!)
        r_score = client.post(f"/applications/{aid}/score", headers=hdr)
        assert r_score.status_code == 200
        assert not any("extract" in e for e in r_score.json()["errors"])
        assert r_score.json()["verified_net_salary"] == 100000
        assert list(settings.upload_dir.glob("*.pdf")) == []


def test_document_scanner_rejection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class _RejectScanner:
        def scan(self, content: bytes, *, upload_dir: Path) -> ScanResult:
            _ = (content, upload_dir)
            return ScanResult(clean=False, reason="eicar_detected")

    app, _s, _r = _build_mode_app(
        tmp_path,
        monkeypatch,
        settings_overrides=_prod_ack_overrides(),
        document_scanner=_RejectScanner(),
    )
    with TestClient(app) as client:
        tok = client.post("/auth/login", json={"email": "officer1@example.test", "password": "ValidPass#1"}).json()["access_token"]
        hdr = {"Authorization": f"Bearer {tok}"}
        aid = client.post(
            "/applications",
            headers=hdr,
            json={
                "full_name": "Nadia Tahir",
                "employer_name": "Northwind Engineering",
                "designation": "Engineer",
                "employment_years": 3.0,
                "declared_monthly_income": 120000,
                "requested_loan_amount": 400000,
                "loan_term_months": 24,
                "model_inputs": {},
            },
        ).json()["application_id"]
        r_scan = client.post(
            f"/applications/{aid}/documents",
            headers=hdr,
            files={"file": ("slip.pdf", _make_text_pdf(1), "application/pdf")},
        )
        assert r_scan.status_code == 422 and r_scan.json()["error"]["code"] == "document_scan_rejected"


@pytest.mark.skipif(not RUN_DB_TESTS, reason="Set RUN_DB_TESTS=1 to run Postgres production upload test.")
def test_migration_004_and_production_http_upload_temp_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_url = load_database_url()
    schema = validate_schema_name(f"test_{uuid.uuid4().hex[:12]}")
    try:
        s1 = run_migrations(db_url=db_url, schema=schema, setup_checkpointer=False)
        assert "004_document_limits.sql" in s1["applied_now"]
        s2 = run_migrations(db_url=db_url, schema=schema, setup_checkpointer=False)
        assert s2["applied_now"] == []

        pool = create_app_pool(db_url=db_url, min_size=1, max_size=2)
        pool.open(wait=True, timeout=15.0)
        try:
            repo = PostgresRepository(pool=pool, schema=schema, owns_pool=False)
            create_officer_account(
                repo,
                email="prod_check@example.test",
                full_name="Prod Check",
                password="ValidPass#1",
                role="officer",
                officer_id="OFF-P2ADB",
            )
            monkeypatch.setattr(extract, "ALLOWED_SLIP_DIRS", extract.ALLOWED_SLIP_DIRS)
            settings = _make_test_settings(tmp_path, **_prod_ack_overrides(DB_SCHEMA=schema))
            rules = parse_rules(Path("policy/lending_policy.md").read_text(encoding="utf-8"))
            store = InMemoryPolicyStore()
            embedder = FakeEmbeddingClient(output_dim=64)
            ingest_policy_to_store(store=store, rules=rules, embedder=embedder)
            app = create_app(
                settings=settings,
                services=ServiceOverrides(
                    repository=repo,
                    llm_client=FakeLLMClient(responses=[_clean_extraction_json()]),
                    embedder=embedder,
                    policy_store=store,
                    fake_scorer=_make_fake_scorer(),
                    checkpointer=MemorySaver(),
                    enable_rag_answer=False,
                    use_db_pool=False,
                ),
            )
            with TestClient(app) as client:
                tok = client.post("/auth/login", json={"email": "prod_check@example.test", "password": "ValidPass#1"}).json()["access_token"]
                hdr = {"Authorization": f"Bearer {tok}"}
                aid = client.post(
                    "/applications",
                    headers=hdr,
                    json={
                        "full_name": "Nadia Tahir",
                        "employer_name": "Northwind Engineering",
                        "designation": "Engineer",
                        "employment_years": 3.0,
                        "declared_monthly_income": 120000,
                        "requested_loan_amount": 400000,
                        "loan_term_months": 24,
                        "model_inputs": {},
                    },
                ).json()["application_id"]
                # 5-page PDF without demo marker succeeds under migration 004 + production mode
                r_up = client.post(
                    f"/applications/{aid}/documents",
                    headers=hdr,
                    files={"file": ("five_pages.pdf", _make_text_pdf(5), "application/pdf")},
                )
                assert r_up.status_code == 201
                assert r_up.json()["page_count"] == 5
        finally:
            pool.close()
    finally:
        with psycopg.connect(db_url, autocommit=True) as conn:
            conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema)))
