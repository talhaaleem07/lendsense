"""P7 integration verification: demo mode (6 sample flows) vs production mode end-to-end."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

from fastapi.testclient import TestClient
from reportlab.pdfgen import canvas

from api.config import PRODUCTION_ACK_LLM_DATA_VALUE, PRODUCTION_ACK_PII_VALUE
from api.repository import OfficerRecord
from api.security import create_access_token, hash_password
from tests.test_api import _build_test_client
from tests.test_security_day20 import TEST_ONLY_JWT_SECRET

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_JSON = REPO_ROOT / "web" / "public" / "demo" / "samples.json"
SLIPS_DIR = REPO_ROOT / "web" / "public" / "demo" / "slips"


def _make_pdf(text: str) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.drawString(50, 750, text)
    c.showPage()
    c.save()
    return buf.getvalue()


def _prod_env() -> dict[str, str]:
    return {
        "DEPLOYMENT_MODE": "production",
        "SAMPLES_ENABLED": "false",
        "DEMO_LOGIN_HINT": "false",
        "PRODUCTION_ACK_LLM_DATA": PRODUCTION_ACK_LLM_DATA_VALUE,
        "PRODUCTION_ACK_PII": PRODUCTION_ACK_PII_VALUE,
        "DOCUMENT_ENCRYPTION_KEY": base64.b64encode(b"Z" * 32).decode("ascii"),
        "DOCUMENT_ENCRYPTION_KEY_ID": "k-p7",
        "MIN_INPUT_COVERAGE": "0.5",
        "VISIBILITY_SCOPE": "own_and_assigned",
    }


def test_demo_mode_six_sample_flows_end_to_end(tmp_path, monkeypatch):
    samples = json.loads(SAMPLES_JSON.read_text(encoding="utf-8"))
    assert len(samples) == 6

    app, _cfg, _repo, hdrs = _build_test_client(tmp_path, monkeypatch)
    officer_hdr = hdrs["OFF-01"]

    with TestClient(app) as client:
        cfg = client.get("/config")
        assert cfg.status_code == 200
        cfg_json = cfg.json()
        assert cfg_json["deployment_mode"] == "demo"
        assert cfg_json["demo_mode"] is True
        assert cfg_json["samples_enabled"] is True

        for sample in samples:
            r_create = client.post("/applications", json=sample["form"], headers=officer_hdr)
            assert r_create.status_code == 201, f"{sample['sample_id']}: {r_create.text}"
            app_id = r_create.json()["application_id"]

            slip_bytes = (SLIPS_DIR / sample["slip_filename"]).read_bytes()
            r_up = client.post(
                f"/applications/{app_id}/documents",
                files={"file": (sample["slip_filename"], slip_bytes, "application/pdf")},
                headers=officer_hdr,
            )
            assert r_up.status_code == 201, f"{sample['sample_id']} upload: {r_up.text}"
            assert r_up.json()["demo_marker_verified"] is True

            r_score = client.post(f"/applications/{app_id}/score", headers=officer_hdr)
            assert r_score.status_code == 200, f"{sample['sample_id']} score: {r_score.text}"
            assert r_score.json()["score_status"] == "scored"


def test_production_mode_end_to_end_without_demo_marker(tmp_path, monkeypatch):
    pdf_bytes = _make_pdf(
        "Acme Textiles Payroll\nEmployee: Sana Tariq\nCNIC 35202-1234567-9\nNet Salary: PKR 210,000"
    )
    app, _cfg, repo, hdrs = _build_test_client(
        tmp_path, monkeypatch, settings_overrides=_prod_env()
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
    officer1_hdr = hdrs["OFF-01"]
    officer3_hdr = {"Authorization": f"Bearer {tok3}"}
    senior_hdr = hdrs["OFF-02"]

    with TestClient(app) as client:
        cfg = client.get("/config")
        assert cfg.status_code == 200
        cfg_json = cfg.json()
        assert cfg_json["deployment_mode"] == "production"
        assert cfg_json["demo_mode"] is False
        assert cfg_json["samples_enabled"] is False

        r_create = client.post(
            "/applications",
            json={
                "full_name": "Sana Tariq",
                "employer_name": "Acme Textiles",
                "employment_years": 4.0,
                "declared_monthly_income": 210_000,
                "requested_loan_amount": 500_000,
                "loan_term_months": 24,
                "model_inputs": {},
            },
            headers=officer1_hdr,
        )
        assert r_create.status_code == 201
        app_id = r_create.json()["application_id"]

        # Upload succeeds WITHOUT the demo marker
        r_up = client.post(
            f"/applications/{app_id}/documents",
            files={"file": ("real_slip.pdf", pdf_bytes, "application/pdf")},
            headers=officer1_hdr,
        )
        assert r_up.status_code == 201, r_up.text
        ver = r_up.json()["version"]
        assert r_up.json()["demo_marker_verified"] is False

        # Stored bytes are encrypted; streaming endpoint decrypts for authorized officer
        stored_doc = repo.get_document_by_version(app_id, ver)
        assert stored_doc is not None
        assert stored_doc.enc_key_id == "k-p7"
        assert stored_doc.content != pdf_bytes

        r_file = client.get(f"/applications/{app_id}/documents/{ver}/file", headers=officer1_hdr)
        assert r_file.status_code == 200
        assert r_file.content == pdf_bytes

        # Visibility scope blocks unassigned officer3
        assert client.get(f"/applications/{app_id}", headers=officer3_hdr).status_code == 404

        # Coverage gate (<50% of 205 features) routes to insufficient_inputs / manual_review
        r_score = client.post(f"/applications/{app_id}/score", headers=officer1_hdr)
        assert r_score.status_code == 200, r_score.text
        score_json = r_score.json()
        assert score_json["score_status"] == "insufficient_inputs"
        assert score_json["recommendation"] == "manual_review"

        # Senior officer can review & decide
        r_dec = client.post(
            f"/applications/{app_id}/decision",
            json={"action": "request_documents", "reason": "Insufficient model inputs; request bureau report."},
            headers=senior_hdr,
        )
        assert r_dec.status_code == 200, r_dec.text
