"""Comprehensive offline test suite for LendSense Day 19 FastAPI service."""

from __future__ import annotations

import hashlib
import io
import json
import logging
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any
import uuid

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver
import psycopg
import pytest
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from api.config import PROJECT_ROOT, Settings, load_settings
from api.db import PooledPolicyStore
from api.deps import ServiceOverrides, authenticated_officer
from api.errors import API_LOGGER_NAME, InvalidStateError, JsonLogFormatter
from api.export_openapi import export_openapi_schema
from api.main import DEMO_MARKER, create_app
from api.repository import ApplicationRecord, InMemoryRepository, SqliteRepository, utc_now_iso
from api.schemas import ErrorResponse
from src import extract
from src.llm import FakeLLMClient, TransientAPIError
from src.policy_docs import parse_rules
from src.policy_store import DatabaseConnectionError, FakeEmbeddingClient, InMemoryPolicyStore, ingest_policy_to_store


def _make_pdf_bytes(*, pages: int = 1, text_lines: list[str] | None = None) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    lines = text_lines if text_lines is not None else [
        "Northwind Test Software",
        "Employee Name: Mariam Baig",
        "Employer: Northwind Test Software",
        "Salary Month: Oct 2026",
        "Gross Salary: PKR 115,000",
        "Total Deductions: PKR 15,000",
        "Net Salary: PKR 100,000",
        DEMO_MARKER,
    ]
    for p in range(pages):
        y = 780
        c.drawString(72, y, f"Page {p + 1}")
        y -= 20
        for line in lines:
            c.drawString(72, y, line)
            y -= 18
        c.showPage()
    c.save()
    return buf.getvalue()


def _valid_app_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "full_name": "Mariam Baig",
        "employer_name": "Northwind Test Software",
        "designation": "Production Supervisor",
        "employment_years": 3.4,
        "declared_monthly_income": 100_000,
        "requested_loan_amount": 500_000,
        "loan_term_months": 24,
        "model_inputs": {
            "ext_source_1": 0.62,
            "ext_source_2": 0.68,
            "ext_source_3": 0.59,
            "credit_utilization": 0.25,
            "late_payment_share": 0.02,
            "debt_to_income_ratio": 0.23,
            "previous_refusals": 0,
            "bureau_loans_count": 2,
            "active_credit_lines": 1,
            "savings_buffer_months": 2.5,
        },
        "client_reference": "CRM-001",
    }
    payload.update(overrides)
    return payload


def _make_fake_store_and_embedder() -> tuple[InMemoryPolicyStore, FakeEmbeddingClient]:
    rules = parse_rules((PROJECT_ROOT / "policy" / "lending_policy.md").read_text(encoding="utf-8"))
    store = InMemoryPolicyStore()
    embedder = FakeEmbeddingClient(output_dim=64)
    ingest_policy_to_store(store=store, rules=rules, embedder=embedder)
    return store, embedder


def _make_fake_scorer(
    *,
    raw_prob: float = 0.071234,
    cal_prob: float = 0.084321,
    zone: str = "low",
):
    def _scorer(_row_df: Any) -> dict[str, Any]:
        return {
            "raw_probability": raw_prob,
            "calibrated_probability": cal_prob,
            "zone": zone,
            "zone_action": "approve" if zone == "low" else ("review" if zone == "medium" else "reject"),
            "model_version": "fake_xgb_v1",
            "calibrator_version": "fake_iso_v1",
            "t_low": 0.131983,
            "t_high": 0.290179,
            "top_factors": [
                {
                    "feature": "EXT_SOURCE_2",
                    "friendly_name": "External Risk Score 2",
                    "value": 0.68,
                    "contribution": -0.35,
                    "abs_contribution": 0.35,
                    "direction": "lowers risk",
                }
            ],
        }

    return _scorer


def _clean_extraction_json(
    *,
    name: str = "Mariam Baig",
    employer: str = "Northwind Test Software",
    net: int = 100_000,
    month: str = "2026-10",
) -> str:
    return json.dumps(
        {
            "employee_name": name,
            "employer_name": employer,
            "net_salary": net,
            "salary_month": month,
            "gross_salary": net + 15_000,
            "total_deductions": 15_000,
        }
    )


def _make_test_settings(tmp_path: Path, **overrides: Any) -> Settings:
    upload_dir = tmp_path / "uploads"
    base_overrides: dict[str, Any] = {
        "UPLOAD_DIR": str(upload_dir),
        "API_DB_PATH": str(tmp_path / "api.sqlite"),
        "CHECKPOINT_DB_PATH": str(tmp_path / "checkpoints.sqlite"),
        "AUDIT_DIR": str(tmp_path / "agent_runs"),
        "CORS_ORIGINS": "http://localhost:3000",
    }
    base_overrides.update(overrides)
    return load_settings(load_env=False, overrides=base_overrides)


def _build_test_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    llm_responses: list[str | Exception] | None = None,
    llm_client: Any = None,
    raw_prob: float = 0.071234,
    cal_prob: float = 0.084321,
    zone: str = "low",
    settings_overrides: dict[str, Any] | None = None,
    use_fake_scorer: bool = True,
) -> tuple[Any, Settings, InMemoryRepository]:
    # Isolate ALLOWED_SLIP_DIRS mutations across tests
    monkeypatch.setattr(extract, "ALLOWED_SLIP_DIRS", extract.ALLOWED_SLIP_DIRS)
    settings = _make_test_settings(tmp_path, **(settings_overrides or {}))
    store, embedder = _make_fake_store_and_embedder()
    repo = InMemoryRepository()
    client = llm_client or FakeLLMClient(responses=llm_responses or [_clean_extraction_json()])
    overrides = ServiceOverrides(
        repository=repo,
        llm_client=client,
        embedder=embedder,
        policy_store=store,
        fake_scorer=_make_fake_scorer(raw_prob=raw_prob, cal_prob=cal_prob, zone=zone)
        if use_fake_scorer
        else None,
        checkpointer=MemorySaver(),
        enable_rag_answer=False,
        use_db_pool=False,
    )
    app = create_app(settings=settings, services=overrides)
    return app, settings, repo


def _copy_core_artifacts_to_tmp(tmp_path: Path) -> Path:
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    src_models = PROJECT_ROOT / "models"
    orig_manifest = json.loads((src_models / "frozen_hashes.json").read_text(encoding="utf-8"))
    core_keys = (
        "xgb_final",
        "final_model_meta",
        "calibrator_isotonic",
        "policy_thresholds",
        "categories",
    )
    new_artifacts: dict[str, Any] = {}
    for k in core_keys:
        entry = dict(orig_manifest["artifacts"][k])
        src_file = PROJECT_ROOT / entry["relative_path"]
        dst_file = models_dir / src_file.name
        shutil.copy2(src_file, dst_file)
        entry["relative_path"] = f"models/{src_file.name}"
        entry["path"] = str(dst_file)
        new_artifacts[k] = entry
    manifest_path = models_dir / "frozen_hashes.json"
    manifest_path.write_text(json.dumps({"artifacts": new_artifacts}, indent=2), encoding="utf-8")
    return models_dir


# ---------------------------------------------------------------------------
# (1) /health & startup artifact verification
# ---------------------------------------------------------------------------
def test_health_ok_and_tampered_artifact_behavior(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(extract, "ALLOWED_SLIP_DIRS", extract.ALLOWED_SLIP_DIRS)
    models_dir = _copy_core_artifacts_to_tmp(tmp_path)
    store, embedder = _make_fake_store_and_embedder()

    settings_ok = _make_test_settings(
        tmp_path,
        FROZEN_HASHES_PATH=str(models_dir / "frozen_hashes.json"),
        XGB_MODEL_PATH=str(models_dir / "xgb_final.json"),
        CALIBRATOR_PATH=str(models_dir / "calibrator_isotonic.joblib"),
        POLICY_THRESHOLDS_PATH=str(models_dir / "policy_thresholds.json"),
        FINAL_META_PATH=str(models_dir / "final_model_meta.json"),
        CATEGORIES_PATH=str(models_dir / "categories.json"),
    )
    app_ok = create_app(
        settings=settings_ok,
        services=ServiceOverrides(
            repository=InMemoryRepository(),
            llm_client=FakeLLMClient(responses=[_clean_extraction_json()]),
            embedder=embedder,
            policy_store=store,
            checkpointer=MemorySaver(),
            enable_rag_answer=False,
            use_db_pool=False,
        ),
    )
    with TestClient(app_ok) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert body["artifacts_verified"] is True
        assert body["policy_version"] == "v1.1"
        assert "GEMINI_API_KEY" not in resp.text
        assert "DATABASE_URL" not in resp.text
        assert str(tmp_path) not in resp.text

    # Tamper with xgb_final.json -> fail fast unless ALLOW_DEGRADED=1
    (models_dir / "xgb_final.json").write_text('{"tampered": true}', encoding="utf-8")
    app_strict = create_app(
        settings=settings_ok,
        services=ServiceOverrides(
            repository=InMemoryRepository(),
            llm_client=FakeLLMClient(responses=["{}"]),
            embedder=embedder,
            policy_store=store,
            checkpointer=MemorySaver(),
            use_db_pool=False,
        ),
    )
    with pytest.raises(RuntimeError, match="frozen artifact verification failed"):
        with TestClient(app_strict):
            pass

    # ALLOW_DEGRADED=1 starts degraded and returns 503 on /score
    settings_deg = _make_test_settings(
        tmp_path,
        ALLOW_DEGRADED="1",
        FROZEN_HASHES_PATH=str(models_dir / "frozen_hashes.json"),
        XGB_MODEL_PATH=str(models_dir / "xgb_final.json"),
        CALIBRATOR_PATH=str(models_dir / "calibrator_isotonic.joblib"),
        POLICY_THRESHOLDS_PATH=str(models_dir / "policy_thresholds.json"),
        FINAL_META_PATH=str(models_dir / "final_model_meta.json"),
        CATEGORIES_PATH=str(models_dir / "categories.json"),
    )
    app_deg = create_app(
        settings=settings_deg,
        services=ServiceOverrides(
            repository=InMemoryRepository(),
            llm_client=FakeLLMClient(responses=["{}"]),
            embedder=embedder,
            policy_store=store,
            checkpointer=MemorySaver(),
            use_db_pool=False,
        ),
    )
    with TestClient(app_deg) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "degraded"
        assert h.json()["model_loaded"] is False
        assert h.json()["artifacts_verified"] is False

        created = client.post("/applications", json=_valid_app_payload())
        assert created.status_code == 201
        app_id = created.json()["application_id"]
        up = client.post(
            f"/applications/{app_id}/documents",
            files={"file": ("slip.pdf", _make_pdf_bytes(), "application/pdf")},
        )
        assert up.status_code == 201
        sc = client.post(f"/applications/{app_id}/score")
        assert sc.status_code == 503
        ErrorResponse.model_validate(sc.json())
        assert sc.json()["error"]["code"] == "service_unavailable"


# ---------------------------------------------------------------------------
# (2) Application create / list / get validation & pagination
# ---------------------------------------------------------------------------
def test_applications_crud_validation_and_pagination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _settings, _repo = _build_test_client(tmp_path, monkeypatch)
    with TestClient(app) as client:
        # Sanitization of control chars + whitespace collapsing
        clean_resp = client.post(
            "/applications",
            json=_valid_app_payload(
                full_name="  Mariam\x00\t  Baig\n ",
                employer_name=" Northwind   Test Software ",
            ),
        )
        assert clean_resp.status_code == 201
        data = clean_resp.json()
        assert data["application_id"].startswith("APP-")
        assert data["status"] == "received"
        assert data["full_name"] == "Mariam Baig"
        assert data["employer_name"] == "Northwind Test Software"

        # Invalid cases -> 422 validation_error without echoing raw values
        invalid_payloads: list[dict[str, Any]] = [
            _valid_app_payload(extra_unknown="boom"),
            _valid_app_payload(declared_monthly_income=0),
            _valid_app_payload(declared_monthly_income=1_000_000_001),
            _valid_app_payload(declared_monthly_income=50_000.5),
            _valid_app_payload(declared_monthly_income=True),
            _valid_app_payload(requested_loan_amount=-10),
            _valid_app_payload(employment_years=61.0),
            _valid_app_payload(employment_years=float("nan")) if False else _valid_app_payload(loan_term_months=601),
            _valid_app_payload(full_name="X" * 121),
            _valid_app_payload(full_name="  \x00\t  "),
            _valid_app_payload(client_reference="R" * 65),
            _valid_app_payload(model_inputs={"unknown_feature": 0.5}),
            _valid_app_payload(model_inputs={"ext_source_1": 1.5}),
            _valid_app_payload(model_inputs={"previous_refusals": True}),
        ]
        for bad in invalid_payloads:
            r = client.post("/applications", json=bad)
            assert r.status_code == 422
            err = ErrorResponse.model_validate(r.json())
            assert err.error.code == "validation_error"
            for detail_item in r.json()["error"]["details"]:
                assert set(detail_item.keys()) == {"field", "type", "message"}
            assert "boom" not in r.text

        # Raw JSON NaN / Infinity rejection
        nan_raw = json.dumps(_valid_app_payload()).replace("0.62", "NaN")
        r_nan = client.post(
            "/applications",
            content=nan_raw,
            headers={"Content-Type": "application/json"},
        )
        assert r_nan.status_code == 422

        # Create 2 more for pagination + filtering
        a2 = client.post("/applications", json=_valid_app_payload(client_reference="REF-2")).json()
        a3 = client.post("/applications", json=_valid_app_payload(client_reference="REF-3")).json()
        assert a2["application_id"] != a3["application_id"]

        list_p1 = client.get("/applications?limit=2&offset=0")
        assert list_p1.status_code == 200
        assert list_p1.json()["total"] == 3
        assert len(list_p1.json()["items"]) == 2

        list_p2 = client.get("/applications?limit=2&offset=2")
        assert list_p2.status_code == 200
        assert len(list_p2.json()["items"]) == 1

        # Ordering stable and no duplicate IDs across pages
        ids = [i["application_id"] for i in list_p1.json()["items"]] + [
            i["application_id"] for i in list_p2.json()["items"]
        ]
        assert len(set(ids)) == 3

        assert client.get("/applications?limit=101").status_code == 422
        assert client.get("/applications?status=received").json()["total"] == 3
        assert client.get("/applications?status=decided").json()["total"] == 0

        # 404 on unknown application
        not_found = client.get("/applications/APP-DOESNOTEXIST")
        assert not_found.status_code == 404
        assert not_found.json()["error"]["code"] == "not_found"


# ---------------------------------------------------------------------------
# (3) Document upload validation, versioning, and score invalidation
# ---------------------------------------------------------------------------
def test_document_upload_demo_validation_and_versioning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, settings, _repo = _build_test_client(tmp_path, monkeypatch)
    with TestClient(app) as client:
        app_id = client.post("/applications", json=_valid_app_payload()).json()["application_id"]

        # Rejections before any LLM call
        r_empty = client.post(
            f"/applications/{app_id}/documents",
            files={"file": ("empty.pdf", b"", "application/pdf")},
        )
        assert r_empty.status_code == 422
        assert r_empty.json()["error"]["code"] == "demo_document_rejected"

        r_txt = client.post(
            f"/applications/{app_id}/documents",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert r_txt.status_code == 415
        assert r_txt.json()["error"]["code"] == "unsupported_media_type"

        r_spoof = client.post(
            f"/applications/{app_id}/documents",
            files={"file": ("spoof.pdf", b"not actually a pdf", "application/pdf")},
        )
        assert r_spoof.status_code == 415
        assert r_spoof.json()["error"]["code"] == "unsupported_media_type"

        r_big = client.post(
            f"/applications/{app_id}/documents",
            files={"file": ("big.pdf", b"%PDF-1.4\n" + b"0" * (settings.max_upload_bytes + 5), "application/pdf")},
        )
        assert r_big.status_code == 413
        assert r_big.json()["error"]["code"] == "payload_too_large"

        r_4pages = client.post(
            f"/applications/{app_id}/documents",
            files={"file": ("four.pdf", _make_pdf_bytes(pages=4), "application/pdf")},
        )
        assert r_4pages.status_code == 422
        assert r_4pages.json()["error"]["code"] == "demo_document_rejected"

        no_marker_pdf = _make_pdf_bytes(
            pages=1,
            text_lines=["Northwind Test Software", "Employee Name: Mariam Baig", "Net Salary: PKR 100,000"],
        )
        r_nomarker = client.post(
            f"/applications/{app_id}/documents",
            files={"file": ("real_looking.pdf", no_marker_pdf, "application/pdf")},
        )
        assert r_nomarker.status_code == 422
        assert r_nomarker.json()["error"]["code"] == "demo_document_rejected"

        # Valid upload with path-traversal filename -> stored under UUID, filename sanitized
        valid_pdf = _make_pdf_bytes(pages=1)
        r_ok = client.post(
            f"/applications/{app_id}/documents",
            files={"file": ("../../etc/slip_001.pdf", valid_pdf, "application/pdf")},
        )
        assert r_ok.status_code == 201
        doc1 = r_ok.json()
        assert doc1["version"] == 1
        assert doc1["original_filename"] == "slip_001.pdf"
        assert doc1["demo_marker_verified"] is True
        assert doc1["sha256"] == hashlib.sha256(valid_pdf).hexdigest()
        stored_files = list(settings.upload_dir.glob("*.pdf"))
        assert len(stored_files) == 1
        assert str(settings.upload_dir) not in json.dumps(doc1)

        # Score v1 -> pending_review
        s1 = client.post(f"/applications/{app_id}/score")
        assert s1.status_code == 200
        assert client.get(f"/applications/{app_id}/review").status_code == 200

        # Upload v2 -> invalidates previous score and returns status to document_uploaded
        r_v2 = client.post(
            f"/applications/{app_id}/documents",
            files={"file": ("slip_v2.pdf", _make_pdf_bytes(pages=2), "application/pdf")},
        )
        assert r_v2.status_code == 201
        assert r_v2.json()["version"] == 2
        detail = client.get(f"/applications/{app_id}").json()
        assert detail["status"] == "document_uploaded"
        assert detail["latest_score"] is None
        assert client.get(f"/applications/{app_id}/review").status_code == 409

        # Score v2 & approve -> terminal state rejects new upload with 409
        assert client.post(f"/applications/{app_id}/score").status_code == 200
        dec = client.post(
            f"/applications/{app_id}/decision",
            json={"action": "approve", "reason": "Verified clean", "officer_id": "OFF-01"},
        )
        assert dec.status_code == 200
        assert dec.json()["status"] == "decided"

        r_term = client.post(
            f"/applications/{app_id}/documents",
            files={"file": ("slip_v3.pdf", valid_pdf, "application/pdf")},
        )
        assert r_term.status_code == 409
        assert r_term.json()["error"]["code"] == "invalid_state"


# ---------------------------------------------------------------------------
# (4), (5), (10) Scoring, cache hit/force, conflict, timeout, degraded LLM, review, score integrity
# ---------------------------------------------------------------------------
def test_scoring_idempotency_conflict_timeout_degraded_and_score_integrity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected_prob = 0.084321987
    expected_raw = 0.071234567
    app, _settings, repo = _build_test_client(
        tmp_path, monkeypatch, raw_prob=expected_raw, cal_prob=expected_prob
    )
    with TestClient(app) as client:
        app_id = client.post("/applications", json=_valid_app_payload()).json()["application_id"]

        # 409 before document
        r_nodoc = client.post(f"/applications/{app_id}/score")
        assert r_nodoc.status_code == 409
        assert r_nodoc.json()["error"]["code"] == "invalid_state"
        assert client.get(f"/applications/{app_id}/review").status_code == 409

        # Upload & score
        client.post(
            f"/applications/{app_id}/documents",
            files={"file": ("slip.pdf", _make_pdf_bytes(), "application/pdf")},
        )
        s1 = client.post(f"/applications/{app_id}/score")
        assert s1.status_code == 200
        assert s1.headers["x-cache"] == "miss"
        body1 = s1.json()
        assert body1["calibrated_probability"] == expected_prob
        assert body1["raw_probability"] == expected_raw
        assert body1["calibrated_risk_display"] == "8.43%"
        assert body1["recommendation"] == "approve_eligible"
        assert body1["memo_source"] == "template" or len(body1["memo_text"]) > 30

        # Idempotent cache hit
        s2 = client.post(f"/applications/{app_id}/score")
        assert s2.status_code == 200
        assert s2.headers["x-cache"] == "hit"
        assert s2.json()["calibrated_probability"] == expected_prob

        # Force re-score
        s3 = client.post(f"/applications/{app_id}/score?force=true")
        assert s3.status_code == 200
        assert s3.headers["x-cache"] == "miss"

        # Review packet reflects exact probability and associations note
        rev = client.get(f"/applications/{app_id}/review")
        assert rev.status_code == 200
        rev_body = rev.json()
        assert rev_body["calibrated_probability"] == expected_prob
        assert "associations" in rev_body["top_factors_note"].lower()
        assert rev_body["pending_stage"] == "human_approval"
        assert set(rev_body["allowed_actions"]) == {"approve", "decline", "request_documents", "escalate"}

        # Already scoring -> 409 conflict
        app_conflict = client.post("/applications", json=_valid_app_payload()).json()["application_id"]
        client.post(
            f"/applications/{app_conflict}/documents",
            files={"file": ("slip.pdf", _make_pdf_bytes(), "application/pdf")},
        )
        repo.claim_for_scoring(app_conflict)
        c_resp = client.post(f"/applications/{app_conflict}/score")
        assert c_resp.status_code == 409
        assert c_resp.json()["error"]["code"] == "conflict"

    # Timeout releases application cleanly -> 504
    def _slow_responder(_sys: str, _usr: str, _idx: int) -> str:
        time.sleep(0.35)
        return _clean_extraction_json()

    app_to, _s2, repo_to = _build_test_client(
        tmp_path / "to",
        monkeypatch,
        llm_client=FakeLLMClient(responder=_slow_responder),
        settings_overrides={"SCORE_TIMEOUT_SECONDS": "0.05"},
    )
    with TestClient(app_to) as client_to:
        aid = client_to.post("/applications", json=_valid_app_payload()).json()["application_id"]
        client_to.post(
            f"/applications/{aid}/documents",
            files={"file": ("slip.pdf", _make_pdf_bytes(), "application/pdf")},
        )
        r_to = client_to.post(f"/applications/{aid}/score")
        assert r_to.status_code == 504
        assert r_to.json()["error"]["code"] == "timeout"
        assert repo_to.get_application(aid).status == "document_uploaded"

    # Failing LLM degrades to template memo and records errors without failing HTTP 200
    app_fail, _s3, _r3 = _build_test_client(
        tmp_path / "fail_llm",
        monkeypatch,
        llm_responses=[TransientAPIError("Simulated Gemini outage")],
        cal_prob=0.21567891,
        zone="medium",
    )
    with TestClient(app_fail) as client_fail:
        aid = client_fail.post("/applications", json=_valid_app_payload()).json()["application_id"]
        client_fail.post(
            f"/applications/{aid}/documents",
            files={"file": ("slip.pdf", _make_pdf_bytes(), "application/pdf")},
        )
        r_deg = client_fail.post(f"/applications/{aid}/score")
        assert r_deg.status_code == 200
        deg_body = r_deg.json()
        assert deg_body["calibrated_probability"] == 0.21567891
        assert deg_body["memo_source"] == "template"
        assert len(deg_body["errors"]) >= 1


# ---------------------------------------------------------------------------
# (6) Decision refusals, quarantine, four-eyes second review, and auth hook
# ---------------------------------------------------------------------------
def test_decisions_refusals_four_eyes_and_state_machine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Case A: Missing field -> request_documents -> refuse approve without 'override' & override without reason
    missing_json = json.dumps(
        {
            "employee_name": "Mariam Baig",
            "employer_name": "Northwind Test Software",
            "net_salary": 100_000,
            "salary_month": None,
            "gross_salary": 115_000,
            "total_deductions": 15_000,
        }
    )
    app_a, _sa, repo_a = _build_test_client(tmp_path / "a", monkeypatch, llm_responses=[missing_json])
    with TestClient(app_a) as client:
        aid = client.post("/applications", json=_valid_app_payload()).json()["application_id"]
        client.post(
            f"/applications/{aid}/documents",
            files={"file": ("slip.pdf", _make_pdf_bytes(), "application/pdf")},
        )
        sc = client.post(f"/applications/{aid}/score").json()
        assert sc["recommendation"] == "request_documents"

        # Override without reason -> 422 decision_refused, status unchanged
        r_no_reason = client.post(
            f"/applications/{aid}/decision",
            json={"action": "decline", "reason": "", "officer_id": "OFF-01"},
        )
        assert r_no_reason.status_code == 422
        assert r_no_reason.json()["error"]["code"] == "decision_refused"
        assert repo_a.get_application(aid).status == "pending_review"

        # Approve against request_documents without 'override' -> 422 decision_refused
        r_bad_app = client.post(
            f"/applications/{aid}/decision",
            json={"action": "approve", "reason": "Looks good to me", "officer_id": "OFF-01"},
        )
        assert r_bad_app.status_code == 422
        assert r_bad_app.json()["error"]["code"] == "decision_refused"
        assert repo_a.get_application(aid).status == "pending_review"

        # Invalid direct state transition -> 409 with allowed_next_states
        with pytest.raises(InvalidStateError) as exc_info:
            repo_a.update_status(aid, "received")
        assert "allowed_next_states" in exc_info.value.details

        # Valid decision -> documents_requested
        r_ok = client.post(
            f"/applications/{aid}/decision",
            json={"action": "request_documents", "reason": "Need month", "officer_id": "OFF-01"},
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["status"] == "documents_requested"
        assert r_ok.json()["audit_id"].startswith("AUD-")

    # Case B: High-risk >= 1.5M requires four-eyes second review with different officer_id
    app_b, _sb, repo_b = _build_test_client(
        tmp_path / "b",
        monkeypatch,
        llm_responses=[_clean_extraction_json()],
        raw_prob=0.35,
        cal_prob=0.35,
        zone="high",
    )
    with TestClient(app_b) as client_b:
        aid_b = client_b.post(
            "/applications",
            json=_valid_app_payload(requested_loan_amount=2_000_000),
        ).json()["application_id"]
        client_b.post(
            f"/applications/{aid_b}/documents",
            files={"file": ("slip.pdf", _make_pdf_bytes(), "application/pdf")},
        )
        sc_b = client_b.post(f"/applications/{aid_b}/score").json()
        assert sc_b["recommendation"] == "recommend_decline"
        assert sc_b["requires_second_review"] is True

        d1 = client_b.post(
            f"/applications/{aid_b}/decision",
            json={"action": "decline", "reason": "High default risk.", "officer_id": "OFF-01"},
        )
        assert d1.status_code == 200
        assert d1.json()["status"] == "awaiting_second_review"
        assert d1.json()["pending_stage"] == "second_review"
        assert d1.json()["audit_id"] is None

        # Review packet now reflects second_review stage
        rev_b = client_b.get(f"/applications/{aid_b}/review").json()
        assert rev_b["pending_stage"] == "second_review"
        assert rev_b["first_review"]["officer_id"] == "OFF-01"

        # Same officer rejected at second_review
        d2_same = client_b.post(
            f"/applications/{aid_b}/decision",
            json={"action": "decline", "reason": "Concur.", "officer_id": "OFF-01"},
        )
        assert d2_same.status_code == 422
        assert d2_same.json()["error"]["code"] == "decision_refused"
        assert repo_b.get_application(aid_b).status == "awaiting_second_review"

        # Different officer succeeds via Day 20 authenticated_officer override
        app_b.dependency_overrides[authenticated_officer] = lambda: "JWT-OFF-02"
        d2_ok = client_b.post(
            f"/applications/{aid_b}/decision",
            json={"action": "decline", "reason": "Concur with decline."},
        )
        assert d2_ok.status_code == 200
        assert d2_ok.json()["status"] == "decided"
        assert d2_ok.json()["second_review"]["officer_id"] == "JWT-OFF-02"
        assert d2_ok.json()["audit_id"].startswith("AUD-")
        assert "\\" not in json.dumps(d2_ok.json())


# ---------------------------------------------------------------------------
# (7), (8), (12) ErrorResponse, X-Request-ID, Log Redaction, CORS
# ---------------------------------------------------------------------------
def test_error_response_request_id_log_privacy_and_cors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    app, _settings, repo = _build_test_client(tmp_path, monkeypatch)

    # Inject a poisoned secret/SQL/path error on get_application to verify 500 redaction
    def _boom(_app_id: str):
        dummy_key = "AI" + "zaSyDummySecretKey1234567890"
        raise RuntimeError(
            "FATAL D:\\lendsense\\models\\secret.sqlite SELECT * FROM users "
            f"postgresql://admin:SuperSecretPass@ep-foo.neon.tech/neondb {dummy_key}"
        )

    logger = logging.getLogger(API_LOGGER_NAME)
    caplog.set_level(logging.INFO, logger=API_LOGGER_NAME)
    log_stream = io.StringIO()
    mem_handler = logging.StreamHandler(log_stream)
    mem_handler.setFormatter(JsonLogFormatter())
    logger.addHandler(mem_handler)
    # Temporarily propagate so pytest caplog captures records too
    orig_prop = logger.propagate
    logger.propagate = True
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            # Valid client request ID preserved
            r1 = client.get("/health", headers={"X-Request-ID": "req-client-123"})
            assert r1.headers["x-request-id"] == "req-client-123"

            # Malicious client request ID replaced
            r2 = client.get("/health", headers={"X-Request-ID": "bad\r\nid/../<script>"})
            assert r2.headers["x-request-id"] != "bad\r\nid/../<script>"
            uuid.UUID(r2.headers["x-request-id"])

            # Create application with distinctive body strings to verify they are NOT logged
            secret_name = "DistinctiveSecretApplicantNameXYZ"
            client.post("/applications", json=_valid_app_payload(full_name=secret_name))

            # CORS allowed vs disallowed
            cors_ok = client.options(
                "/health",
                headers={
                    "Origin": "http://localhost:3000",
                    "Access-Control-Request-Method": "GET",
                },
            )
            assert cors_ok.headers.get("access-control-allow-origin") == "http://localhost:3000"

            cors_bad = client.options(
                "/health",
                headers={
                    "Origin": "https://evil.example.com",
                    "Access-Control-Request-Method": "GET",
                },
            )
            assert "access-control-allow-origin" not in cors_bad.headers

            # Force unexpected 500
            monkeypatch.setattr(repo, "get_application", _boom)
            r500 = client.get("/applications/APP-12345678", headers={"X-Request-ID": "err-id-500"})
            assert r500.status_code == 500
            assert r500.headers["x-request-id"] == "err-id-500"
            err_body = ErrorResponse.model_validate(r500.json())
            assert err_body.error.code == "internal_error"
            assert err_body.error.request_id == "err-id-500"
            text_500 = r500.text
            for forbidden_tok in ("Traceback", "secret.sqlite", "SELECT", "SuperSecretPass", "AI" + "za", "neon.tech"):
                assert forbidden_tok not in text_500
    finally:
        logger.removeHandler(mem_handler)
        logger.propagate = orig_prop

    # Verify captured JSON log lines contain required fields and zero request bodies or secrets
    raw_lines = [ln for ln in log_stream.getvalue().splitlines() if ln.strip()]
    assert len(raw_lines) >= 4
    parsed_logs = [json.loads(ln) for ln in raw_lines]
    assert any(entry.get("request_id") == "req-client-123" and entry.get("status") == 200 for entry in parsed_logs)
    assert any(entry.get("request_id") == "err-id-500" and entry.get("status") == 500 for entry in parsed_logs)
    log_text = log_stream.getvalue()
    assert secret_name not in log_text
    assert "SuperSecretPass" not in log_text
    assert ("AI" + "za") not in log_text
    assert "neon.tech" not in log_text

    # Wildcard CORS rejected at config time
    with pytest.raises(ValueError, match="wildcard"):
        load_settings(load_env=False, overrides={"CORS_ORIGINS": "*"})


# ---------------------------------------------------------------------------
# (9) Extraction Path Guard (register_allowed_slip_dir + DEMO_MODE gating)
# ---------------------------------------------------------------------------
def test_extraction_path_guard_registration_and_demo_mode_gating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(extract, "ALLOWED_SLIP_DIRS", extract.ALLOWED_SLIP_DIRS)
    upload_dir = tmp_path / "custom_uploads"
    reg = extract.register_allowed_slip_dir(upload_dir)
    assert reg == upload_dir.resolve()

    good_pdf = upload_dir / "valid_slip.pdf"
    good_pdf.write_bytes(_make_pdf_bytes())
    assert extract.validate_slip_path(good_pdf) == good_pdf.resolve()

    # Forbidden registrations
    for bad_reg in (
        PROJECT_ROOT / "data",
        PROJECT_ROOT / "data" / "sub",
        PROJECT_ROOT / "models",
        PROJECT_ROOT / "models" / "sub",
        PROJECT_ROOT,
        PROJECT_ROOT.parent,
    ):
        with pytest.raises(ValueError):
            extract.register_allowed_slip_dir(bad_reg)

    # Traversal, forbidden roots, symlink escape, and non-PDF still rejected
    outside = tmp_path / "outside.pdf"
    outside.write_bytes(_make_pdf_bytes())
    non_pdf = upload_dir / "payload.txt"
    non_pdf.write_text("hi", encoding="utf-8")

    for bad_path in (
        PROJECT_ROOT / "data" / "train.parquet",
        PROJECT_ROOT / "models" / "xgb_final.json",
        upload_dir / ".." / "outside.pdf",
        outside,
        non_pdf,
    ):
        with pytest.raises(ValueError):
            extract.validate_slip_path(bad_path)

    # Symlink-style escape out of registered upload_dir
    escaped_link = upload_dir / "symlink_escape.pdf"
    orig_resolve = Path.resolve

    def _mock_resolve(self: Path, strict: bool = False) -> Path:
        if self == escaped_link:
            return (PROJECT_ROOT / "models" / "xgb_final.json").resolve()
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", _mock_resolve)
    with pytest.raises(ValueError, match="outside allowed"):
        extract.validate_slip_path(escaped_link)
    monkeypatch.undo()

    # DEMO_MODE=false must NOT register UPLOAD_DIR at startup
    monkeypatch.setattr(extract, "ALLOWED_SLIP_DIRS", (extract.DEMO_SLIPS_DIR, extract.DEMO_ADVERSARIAL_SLIPS_DIR))
    non_demo_uploads = tmp_path / "non_demo_uploads"
    _app, _cfg, _repo = _build_test_client(
        tmp_path / "nondemo",
        monkeypatch,
        settings_overrides={"DEMO_MODE": "false", "UPLOAD_DIR": str(non_demo_uploads)},
    )
    with TestClient(_app):
        assert non_demo_uploads.resolve() not in extract.ALLOWED_SLIP_DIRS


# ---------------------------------------------------------------------------
# (11) OpenAPI export + SqliteRepository + A1 + A2 + A3 tests
# ---------------------------------------------------------------------------
def test_openapi_export_contains_all_paths_and_warnings(tmp_path: Path) -> None:
    out_file = tmp_path / "openapi.json"
    export_openapi_schema(out_file)
    spec = json.loads(out_file.read_text(encoding="utf-8"))
    for p in (
        "/health",
        "/applications",
        "/applications/{application_id}",
        "/applications/{application_id}/documents",
        "/applications/{application_id}/score",
        "/applications/{application_id}/review",
        "/applications/{application_id}/decision",
    ):
        assert p in spec["paths"]
    desc = spec["info"]["description"]
    assert "NO AUTHENTICATION" in desc
    assert "DEMO MODE ONLY" in desc
    assert "ADVISORY OUTPUT ONLY" in desc
    assert "--workers 1" in desc
    assert spec["components"]["schemas"]["DecisionRequest"]["properties"]["officer_id"]["deprecated"] is True


def test_sqlite_repository_roundtrip(tmp_path: Path) -> None:
    db_file = tmp_path / "api.sqlite"
    repo = SqliteRepository(db_file)
    now = utc_now_iso()
    rec = ApplicationRecord(
        application_id="APP-SQLITE01",
        status="received",
        full_name="Test User",
        employer_name="Demo Co",
        designation="Analyst",
        employment_years=2.5,
        declared_monthly_income=80_000,
        requested_loan_amount=300_000,
        loan_term_months=24,
        model_inputs={"ext_source_1": 0.5},
        client_reference=None,
        created_at=now,
        updated_at=now,
    )
    repo.create_application(rec)
    repo.close()

    repo2 = SqliteRepository(db_file)
    try:
        loaded = repo2.get_application("APP-SQLITE01")
        assert loaded is not None
        assert loaded.full_name == "Test User"
        assert loaded.model_inputs == {"ext_source_1": 0.5}
        items, total = repo2.list_applications(status="received", limit=10, offset=0)
        assert total == 1
        assert items[0].application_id == "APP-SQLITE01"
    finally:
        repo2.close()


def test_a1_api_main_subprocess_with_heavy_packages_blocked() -> None:
    script = """
import importlib.abc, sys
BLOCKED = {'torch', 'mlflow', 'optuna', 'matplotlib', 'pyarrow', 'jupyter', 'notebook', 'nbformat'}
class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split('.')[0] in BLOCKED:
            raise ImportError(f'Blocked: {fullname}')
sys.meta_path.insert(0, Blocker())

import tempfile
from pathlib import Path
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver
import api.main
from api.config import load_settings
from api.deps import ServiceOverrides
from api.repository import InMemoryRepository
from src.llm import FakeLLMClient
from src.policy_docs import parse_rules
from src.policy_store import FakeEmbeddingClient, InMemoryPolicyStore, ingest_policy_to_store

assert api.main.app is not None
with tempfile.TemporaryDirectory() as td:
    settings = load_settings(load_env=False, overrides={
        'UPLOAD_DIR': str(Path(td) / 'uploads'),
        'API_DB_PATH': str(Path(td) / 'api.sqlite'),
        'CHECKPOINT_DB_PATH': str(Path(td) / 'cp.sqlite'),
        'AUDIT_DIR': str(Path(td) / 'runs'),
    })
    store = InMemoryPolicyStore()
    embedder = FakeEmbeddingClient(output_dim=64)
    rules = parse_rules(Path('policy/lending_policy.md').read_text(encoding='utf-8'))
    ingest_policy_to_store(store=store, rules=rules, embedder=embedder)
    test_app = api.main.create_app(
        settings=settings,
        services=ServiceOverrides(
            repository=InMemoryRepository(),
            llm_client=FakeLLMClient(responses=['{}']),
            embedder=embedder,
            policy_store=store,
            checkpointer=MemorySaver(),
            use_db_pool=False,
        ),
    )
    with TestClient(test_app) as client:
        r = client.get('/health')
        assert r.status_code == 200
        assert r.json()['status'] == 'ok'
"""
    proc = subprocess.run([sys.executable, "-c", script], cwd=PROJECT_ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, f"A1 blocked-imports check failed:\n{proc.stderr}\n{proc.stdout}"


def test_a2_pooled_policy_store_reuse_stale_retry_and_shutdown() -> None:
    class _FakeCursor:
        def __init__(self, conn: "_FakeConn") -> None:
            self._conn = conn

        def __enter__(self) -> "_FakeCursor":
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def execute(self, _sql: str, _params: Any = None) -> None:
            self._conn.query_count += 1
            if self._conn.fail_with is not None:
                raise self._conn.fail_with

        def fetchall(self) -> list[tuple[Any, ...]]:
            return [
                ("R-4.2", 4, "Docs", "Freshness", "Must be within 3 months", ["stale_document"], "v1.1", "fake", 0.91)
            ]

    class _FakeConn:
        def __init__(self, conn_id: int, fail_with: Exception | None = None) -> None:
            self.conn_id = conn_id
            self.fail_with = fail_with
            self.closed = False
            self.broken = False
            self.query_count = 0

        def cursor(self) -> _FakeCursor:
            return _FakeCursor(self)

        def close(self) -> None:
            self.closed = True

    class _FakePool:
        def __init__(self, conns: list[_FakeConn]) -> None:
            self._conns = list(conns)
            self.created = len(conns)
            self.closed = False
            self.checkout_ids: list[int] = []

        def connection(self):
            pool = self

            class _Ctx:
                def __enter__(self) -> _FakeConn:
                    while pool._conns and pool._conns[0].closed:
                        pool._conns.pop(0)
                    if not pool._conns:
                        pool.created += 1
                        pool._conns.append(_FakeConn(pool.created))
                    self.conn = pool._conns.pop(0)
                    pool.checkout_ids.append(self.conn.conn_id)
                    return self.conn

                def __exit__(self, exc_type: Any, *_args: Any) -> None:
                    if not self.conn.closed and exc_type is None:
                        pool._conns.insert(0, self.conn)

            return _Ctx()

        def close(self) -> None:
            self.closed = True

    # 1. Reuse same connection across repeated search() calls
    reuse_pool = _FakePool([_FakeConn(1)])
    store = PooledPolicyStore(pool=reuse_pool)
    r1 = store.search([0.1] * 4, k=3)
    r2 = store.search([0.2] * 4, k=3)
    assert len(r1) == 1 and r1[0]["rule_id"] == "R-4.2"
    assert len(r2) == 1
    assert reuse_pool.checkout_ids == [1, 1]
    assert reuse_pool.created == 1

    # 2. Stale connection raises OperationalError -> closed & retried ONCE transparently on fresh conn #2
    stale_conn = _FakeConn(1, fail_with=psycopg.OperationalError("SSL connection has been closed unexpectedly"))
    healthy_conn = _FakeConn(2)
    retry_pool = _FakePool([stale_conn, healthy_conn])
    retry_store = PooledPolicyStore(pool=retry_pool)
    rows = retry_store.search([0.1] * 4, k=3)
    assert len(rows) == 1
    assert stale_conn.closed is True
    assert retry_pool.checkout_ids == [1, 2]

    # 3. Persistent connection failure fails cleanly without infinite retries or URL leaks
    bad_pool = _FakePool(
        [
            _FakeConn(1, fail_with=psycopg.OperationalError("postgresql://u:secret@bad.neon.tech/db closed")),
            _FakeConn(2, fail_with=psycopg.OperationalError("postgresql://u:secret@bad.neon.tech/db closed")),
            _FakeConn(3),
        ]
    )
    bad_store = PooledPolicyStore(pool=bad_pool)
    with pytest.raises(DatabaseConnectionError) as exc_info:
        bad_store.search([0.1] * 4, k=3)
    assert "secret" not in str(exc_info.value)
    assert bad_pool.checkout_ids == [1, 2]


def test_a2_pool_closed_on_app_shutdown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class _ShutdownPool:
        def __init__(self) -> None:
            self.opened = False
            self.closed = False

        def open(self, wait: bool = True, timeout: float = 15.0) -> None:
            self.opened = True

        def close(self) -> None:
            self.closed = True

    fake_pool = _ShutdownPool()
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@localhost/fake")
    monkeypatch.setattr("api.deps.create_neon_pool", lambda **_kwargs: fake_pool)
    monkeypatch.setattr(extract, "ALLOWED_SLIP_DIRS", extract.ALLOWED_SLIP_DIRS)

    settings = _make_test_settings(tmp_path)
    app = create_app(
        settings=settings,
        services=ServiceOverrides(
            repository=InMemoryRepository(),
            llm_client=FakeLLMClient(responses=["{}"]),
            embedder=FakeEmbeddingClient(output_dim=64),
            checkpointer=MemorySaver(),
            use_db_pool=True,
        ),
    )
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert fake_pool.opened is True
        assert fake_pool.closed is False
    assert fake_pool.closed is True


def test_score_integrity_multiple_probabilities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Assert API returns exact scorer probability unchanged across low/medium/high bands."""
    cases = [
        (0.039876543, 0.041234567, "low"),
        (0.191234567, 0.215678912, "medium"),
        (0.451234567, 0.489012345, "high"),
    ]
    for idx, (raw_p, cal_p, zone) in enumerate(cases):
        app, _s, _r = _build_test_client(
            tmp_path / f"case_{idx}",
            monkeypatch,
            raw_prob=raw_p,
            cal_prob=cal_p,
            zone=zone,
        )
        with TestClient(app) as client:
            aid = client.post("/applications", json=_valid_app_payload()).json()["application_id"]
            client.post(
                f"/applications/{aid}/documents",
                files={"file": ("slip.pdf", _make_pdf_bytes(), "application/pdf")},
            )
            sc = client.post(f"/applications/{aid}/score").json()
            rev = client.get(f"/applications/{aid}/review").json()
            assert sc["raw_probability"] == raw_p
            assert sc["calibrated_probability"] == cal_p
            assert sc["zone"] == zone
            assert rev["calibrated_probability"] == cal_p
            assert rev["raw_probability"] == raw_p


def test_a3_single_worker_and_checkpoint_backend_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(NotImplementedError, match="Day 20"):
        load_settings(load_env=False, overrides={"CHECKPOINT_BACKEND": "postgres"})

    monkeypatch.setenv("WEB_CONCURRENCY", "2")
    with pytest.raises(RuntimeError, match="single worker"):
        load_settings(load_env=False)
    monkeypatch.delenv("WEB_CONCURRENCY", raising=False)

    monkeypatch.setenv("UVICORN_WORKERS", "4")
    with pytest.raises(RuntimeError, match="single worker"):
        load_settings(load_env=False)
