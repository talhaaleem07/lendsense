"""Tests for P5 API additions: GET /applications (q, zone, sort) and document file streaming."""

from __future__ import annotations

import base64
import io

from fastapi.testclient import TestClient
from reportlab.pdfgen import canvas

from api.config import PRODUCTION_ACK_LLM_DATA_VALUE, PRODUCTION_ACK_PII_VALUE
from api.repository import OfficerRecord
from api.security import create_access_token, hash_password
from tests.test_api import _build_test_client
from tests.test_security_day20 import TEST_ONLY_JWT_SECRET


def _make_pdf(text: str) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.drawString(50, 750, text)
    c.showPage()
    c.save()
    return buf.getvalue()


def _prod_env(**extra: str) -> dict[str, str]:
    base = {
        "DEPLOYMENT_MODE": "production",
        "SAMPLES_ENABLED": "false",
        "DEMO_LOGIN_HINT": "false",
        "PRODUCTION_ACK_LLM_DATA": PRODUCTION_ACK_LLM_DATA_VALUE,
        "PRODUCTION_ACK_PII": PRODUCTION_ACK_PII_VALUE,
        "DOCUMENT_ENCRYPTION_KEY": base64.b64encode(b"P" * 32).decode("ascii"),
        "DOCUMENT_ENCRYPTION_KEY_ID": "k1",
        "MIN_INPUT_COVERAGE": "0.5",
        "VISIBILITY_SCOPE": "own_and_assigned",
    }
    base.update(extra)
    return base


def _create_application_payload() -> dict[str, object]:
    return {
        "full_name": "Amina Tariq",
        "employer_name": "Crescent Textiles Ltd",
        "designation": "Operations Lead",
        "employment_years": 4.5,
        "declared_monthly_income": 180_000,
        "requested_loan_amount": 500_000,
        "loan_term_months": 24,
        "client_reference": "REF-P5-001",
    }


def test_list_applications_q_zone_and_sort(tmp_path, monkeypatch):
    app, _cfg, _repo, hdrs = _build_test_client(tmp_path, monkeypatch)
    headers = hdrs["OFF-01"]
    with TestClient(app) as client:
        p1 = _create_application_payload()
        p1["full_name"] = "Zainab Malik"
        p1["client_reference"] = "REF-ZAINAB-01"
        p1["requested_loan_amount"] = 250_000
        r1 = client.post("/applications", json=p1, headers=headers)
        assert r1.status_code == 201, r1.text

        p2 = _create_application_payload()
        p2["full_name"] = "Bilal Ahmed"
        p2["client_reference"] = "REF-BILAL-02"
        p2["requested_loan_amount"] = 900_000
        r2 = client.post("/applications", json=p2, headers=headers)
        assert r2.status_code == 201, r2.text

        # Search by q (full_name)
        q_name = client.get("/applications?q=zainab", headers=headers)
        assert q_name.status_code == 200
        items = q_name.json()["items"]
        assert len(items) == 1
        assert items[0]["full_name"] == "Zainab Malik"

        # Search by q (client_reference)
        q_ref = client.get("/applications?q=REF-BILAL", headers=headers)
        assert q_ref.status_code == 200
        assert len(q_ref.json()["items"]) == 1
        assert q_ref.json()["items"][0]["full_name"] == "Bilal Ahmed"

        # Sort by amount descending
        sorted_amt = client.get("/applications?sort=amount", headers=headers)
        assert sorted_amt.status_code == 200
        amounts = [item["requested_loan_amount"] for item in sorted_amt.json()["items"]]
        assert amounts[0] >= amounts[1]

        # Zone filter (no scored apps yet -> 0 matches for low)
        zone_low = client.get("/applications?zone=low", headers=headers)
        assert zone_low.status_code == 200
        assert zone_low.json()["total"] == 0


def test_document_file_streaming_headers_audit_and_scope(tmp_path, monkeypatch):
    pdf_bytes = _make_pdf("SYNTHETIC DOCUMENT - DEMO ONLY\nNet Salary: PKR 150,000")
    app, _cfg, _repo, hdrs = _build_test_client(tmp_path, monkeypatch)
    officer1_hdr = hdrs["OFF-01"]
    admin_hdr = hdrs["ADM-01"]

    with TestClient(app) as client:
        r = client.post("/applications", json=_create_application_payload(), headers=officer1_hdr)
        assert r.status_code == 201
        app_id = r.json()["application_id"]

        up = client.post(
            f"/applications/{app_id}/documents",
            files={"file": ("slip.pdf", pdf_bytes, "application/pdf")},
            headers=officer1_hdr,
        )
        assert up.status_code == 201, up.text
        ver = up.json()["version"]

        # Officer downloads file
        dl = client.get(f"/applications/{app_id}/documents/{ver}/file", headers=officer1_hdr)
        assert dl.status_code == 200
        assert dl.content == pdf_bytes
        assert dl.headers["content-type"].startswith("application/pdf")
        assert dl.headers["content-disposition"] == 'inline; filename="slip.pdf"'
        assert dl.headers["x-content-type-options"] == "nosniff"
        assert dl.headers["content-security-policy"] == "sandbox"
        assert dl.headers["cache-control"] == "no-store"

        # Audit trail records document_viewed
        audit = client.get(f"/applications/{app_id}/audit", headers=officer1_hdr)
        assert audit.status_code == 200
        actions = [ev["action"] for ev in audit.json()["events"]]
        assert "document_viewed" in actions

        # Admin is 403
        admin_dl = client.get(f"/applications/{app_id}/documents/{ver}/file", headers=admin_hdr)
        assert admin_dl.status_code == 403

        # Missing version is 404
        missing_dl = client.get(f"/applications/{app_id}/documents/99/file", headers=officer1_hdr)
        assert missing_dl.status_code == 404


def test_document_file_decrypts_in_production_and_enforces_visibility_scope(tmp_path, monkeypatch):
    pdf_bytes = _make_pdf("Production Slip\nEmployee: Test\nNet Salary: PKR 220,000")
    app, _cfg, repo, hdrs = _build_test_client(tmp_path, monkeypatch, settings_overrides=_prod_env())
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
        r = client.post("/applications", json=_create_application_payload(), headers=officer1_hdr)
        assert r.status_code == 201
        app_id = r.json()["application_id"]

        up = client.post(
            f"/applications/{app_id}/documents",
            files={"file": ("prod-slip.pdf", pdf_bytes, "application/pdf")},
            headers=officer1_hdr,
        )
        assert up.status_code == 201, up.text
        ver = up.json()["version"]

        # Owner officer1 can read decrypted bytes
        dl1 = client.get(f"/applications/{app_id}/documents/{ver}/file", headers=officer1_hdr)
        assert dl1.status_code == 200
        assert dl1.content == pdf_bytes

        # Unassigned officer3 gets 404 under own_and_assigned
        dl3 = client.get(f"/applications/{app_id}/documents/{ver}/file", headers=officer3_hdr)
        assert dl3.status_code == 404

        # Senior officer can read decrypted bytes
        dl_sr = client.get(f"/applications/{app_id}/documents/{ver}/file", headers=senior_hdr)
        assert dl_sr.status_code == 200
        assert dl_sr.content == pdf_bytes


def test_list_applications_my_queue_for_officer_and_senior(tmp_path, monkeypatch):
    app, _cfg, repo, hdrs = _build_test_client(tmp_path, monkeypatch)
    officer_hdr = hdrs["OFF-01"]
    senior_hdr = hdrs["OFF-02"]

    with TestClient(app) as client:
        r_pend = client.post("/applications", json=_create_application_payload(), headers=officer_hdr)
        r_2nd = client.post("/applications", json=_create_application_payload(), headers=officer_hdr)
        r_esc = client.post("/applications", json=_create_application_payload(), headers=officer_hdr)
        assert r_pend.status_code == 201 and r_2nd.status_code == 201 and r_esc.status_code == 201

        id_pend = r_pend.json()["application_id"]
        id_2nd = r_2nd.json()["application_id"]
        id_esc = r_esc.json()["application_id"]

        for aid, final_st in ((id_pend, "pending_review"), (id_2nd, "awaiting_second_review"), (id_esc, "escalated")):
            for st in ("document_uploaded", "scoring", "pending_review"):
                repo.update_status(aid, st)
            if final_st != "pending_review":
                repo.update_status(aid, final_st)

        q_off = client.get("/applications?my_queue=true", headers=officer_hdr)
        assert q_off.status_code == 200
        assert {x["application_id"] for x in q_off.json()["items"]} == {id_pend}

        q_sr = client.get("/applications?my_queue=true", headers=senior_hdr)
        assert q_sr.status_code == 200
        assert {x["application_id"] for x in q_sr.json()["items"]} == {id_2nd, id_esc}
