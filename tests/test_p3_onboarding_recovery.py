"""Tests for P3 staff onboarding, password recovery, EmailSender, and admin user management."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import re
import time
from typing import Any
from unittest.mock import MagicMock, patch
import uuid

from fastapi.testclient import TestClient
import pytest

from api.config import load_settings
from api.db import create_app_pool
from api.email import ConsoleEmailSender, SmtpEmailSender, build_action_link, mask_token_in_link
from api.errors import API_LOGGER_NAME, scrub_sensitive_text
from api.main import create_app
from api.migrations_runner import run_migrations
from api.repository import InMemoryRepository, OfficerRecord, PostgresRepository, utc_now_iso
from api.security import hash_password
from tests.test_security_day20 import TEST_ONLY_JWT_SECRET, _make_fake_scorer, _make_test_settings, FakeLLMClient, _clean_extraction_json

RUN_DB_TESTS = os.getenv("RUN_DB_TESTS", "").strip() == "1"


class _CapturingEmailSender:
    """In-memory EmailSender capturing dispatched invite and reset links for tests."""

    def __init__(self) -> None:
        self.invites: list[dict[str, Any]] = []
        self.resets: list[dict[str, Any]] = []

    def send_invite(self, *, to_email: str, full_name: str, link: str, expires_hours: int) -> None:
        self.invites.append({"to_email": to_email, "full_name": full_name, "link": link, "expires_hours": expires_hours})

    def send_password_reset(self, *, to_email: str, full_name: str, link: str, expires_minutes: int) -> None:
        self.resets.append({"to_email": to_email, "full_name": full_name, "link": link, "expires_minutes": expires_minutes})


def _extract_token(link: str) -> str:
    m = re.search(r"[?&]token=([^&\s]+)", link)
    assert m is not None, f"Token not found in link: {link}"
    return m.group(1)


# ---------------------------------------------------------------------------
# EmailSender & Link Builder Tests
# ---------------------------------------------------------------------------
def test_console_email_sender_masks_token_in_production(caplog: pytest.LogCaptureFixture) -> None:
    link = build_action_link("https://app.example.test/", "/accept-invite", "SecretTokenValue1234567890")
    assert link == "https://app.example.test/accept-invite?token=SecretTokenValue1234567890"
    assert mask_token_in_link(link) == "https://app.example.test/accept-invite?token=[REDACTED]"

    prod_sender = ConsoleEmailSender(logger_name=API_LOGGER_NAME, unmask_in_dev=False)
    with caplog.at_level(logging.INFO, logger=API_LOGGER_NAME):
        prod_sender.send_invite(
            to_email="staff@example.test",
            full_name="Staff One",
            link=link,
            expires_hours=72,
        )
    logs = "\n".join(r.getMessage() for r in caplog.records)
    assert "SecretTokenValue1234567890" not in logs
    assert "staff@example.test" not in logs
    assert "token=[REDACTED]" in logs

    caplog.clear()
    dev_sender = ConsoleEmailSender(logger_name=API_LOGGER_NAME, unmask_in_dev=True)
    with caplog.at_level(logging.INFO, logger=API_LOGGER_NAME):
        dev_sender.send_password_reset(
            to_email="staff@example.test",
            full_name="Staff One",
            link=link,
            expires_minutes=60,
        )
    dev_logs = "\n".join(r.getMessage() for r in caplog.records)
    assert "SecretTokenValue1234567890" in dev_logs


def test_smtp_email_sender_uses_starttls_and_configured_host() -> None:
    sender = SmtpEmailSender(
        host="smtp.example.test",
        port=587,
        username="mailer@example.test",
        password="dummy-smtp-password",
        from_addr="no-reply@example.test",
    )
    fake_smtp = MagicMock()
    fake_smtp.__enter__ = MagicMock(return_value=fake_smtp)
    fake_smtp.__exit__ = MagicMock(return_value=False)

    with patch("api.email.smtplib.SMTP", return_value=fake_smtp) as smtp_cls:
        sender.send_invite(
            to_email="newstaff@example.test",
            full_name="New Staff",
            link="https://app.example.test/accept-invite?token=Tok123",
            expires_hours=72,
        )

    smtp_cls.assert_called_once_with("smtp.example.test", 587, timeout=15.0)
    fake_smtp.starttls.assert_called_once()
    fake_smtp.login.assert_called_once_with("mailer@example.test", "dummy-smtp-password")
    fake_smtp.send_message.assert_called_once()
    sent_msg = fake_smtp.send_message.call_args[0][0]
    assert sent_msg["To"] == "newstaff@example.test"
    assert "https://app.example.test/accept-invite?token=Tok123" in sent_msg.get_content()


def test_scrub_sensitive_text_redacts_smtp_and_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SMTP_PASSWORD", "smtp-secret-999")
    raw = "Error sending https://app.example.test/reset-password?token=AbCdEfGhIjKlMnOpQrStUvWxYz SMTP_PASSWORD=smtp-secret-999"
    scrubbed = scrub_sensitive_text(raw)
    assert "AbCdEfGhIjKlMnOpQrStUvWxYz" not in scrubbed
    assert "smtp-secret-999" not in scrubbed


# ---------------------------------------------------------------------------
# Token Lifecycle, Invite, Accept, Forgot, Reset, Session Revocation, Last-Admin
# ---------------------------------------------------------------------------
def test_p3_full_token_lifecycle_and_admin_protections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    now_ts = [time.time()]
    sender = _CapturingEmailSender()

    settings = _make_test_settings(
        tmp_path / "p3",
        WEB_BASE_URL="https://portal.example.test",
        RATE_LIMIT_FORGOT_PASSWORD_PER_MIN="5",
    )
    repo = InMemoryRepository()
    from tests.test_api import _make_fake_store_and_embedder, _seed_test_officers
    from api.deps import ServiceOverrides

    store, embedder = _make_fake_store_and_embedder()
    hdrs = _seed_test_officers(repo)
    app = create_app(
        settings,
        services=ServiceOverrides(
            repository=repo,
            llm_client=FakeLLMClient(responses=[_clean_extraction_json()]),
            embedder=embedder,
            policy_store=store,
            fake_scorer=_make_fake_scorer(raw_prob=0.07, cal_prob=0.08, zone="low"),
            clock=lambda: now_ts[0],
            email_sender=sender,
        ),
    )

    with caplog.at_level(logging.INFO, logger=API_LOGGER_NAME):
        with TestClient(app) as client:
            # 1. Admin invites new officer (even with spoofed Host header, link uses WEB_BASE_URL)
            inv1 = client.post(
                "/admin/users",
                headers={**hdrs["ADM-01"], "Host": "evil.attacker.test"},
                json={"email": "New.Officer@Example.Test", "full_name": "New Officer", "role": "officer"},
            )
            assert inv1.status_code == 201, inv1.text
            u = inv1.json()
            assert u["email"] == "new.officer@example.test"
            assert u["status"] == "invited"
            assert u["active"] is False
            assert "token" not in inv1.text
            assert len(sender.invites) == 1
            assert sender.invites[0]["link"].startswith("https://portal.example.test/accept-invite?token=")
            tok1 = _extract_token(sender.invites[0]["link"])

            # Invited user cannot log in yet
            pre_login = client.post(
                "/auth/login",
                json={"email": "new.officer@example.test", "password": "ValidPass#26"},
            )
            assert pre_login.status_code == 401

            # 2. Resend invite invalidates tok1
            res_inv = client.post(
                f"/admin/users/{u['officer_id']}/resend-invite",
                headers=hdrs["ADM-01"],
            )
            assert res_inv.status_code == 200
            assert len(sender.invites) == 2
            tok2 = _extract_token(sender.invites[1]["link"])
            assert tok2 != tok1

            # Old tok1 is now invalid
            use_old = client.post(
                "/auth/accept-invite",
                json={"token": tok1, "new_password": "ValidPass#26"},
            )
            assert use_old.status_code == 422

            # Wrong purpose (invite token sent to reset-password) fails
            wrong_purpose = client.post(
                "/auth/reset-password",
                json={"token": tok2, "new_password": "ValidPass#26"},
            )
            assert wrong_purpose.status_code == 422

            # Password policy enforced on accept-invite (without burning tok2)
            weak_pw = client.post(
                "/auth/accept-invite",
                json={"token": tok2, "new_password": "short"},
            )
            assert weak_pw.status_code == 422
            assert weak_pw.json()["error"]["code"] == "too_short"

            # Accept invite with valid policy password succeeds
            ok_accept = client.post(
                "/auth/accept-invite",
                json={"token": tok2, "new_password": "ValidPass#26"},
            )
            assert ok_accept.status_code == 200

            # Reusing tok2 fails
            reuse = client.post(
                "/auth/accept-invite",
                json={"token": tok2, "new_password": "OtherPass#26"},
            )
            assert reuse.status_code == 422

            # 3. Login succeeds & updates last_login_at
            login1 = client.post(
                "/auth/login",
                json={"email": "new.officer@example.test", "password": "ValidPass#26"},
            )
            assert login1.status_code == 200
            jwt1 = login1.json()["access_token"]
            assert client.get("/auth/me", headers={"Authorization": f"Bearer {jwt1}"}).status_code == 200

            users_list = client.get("/admin/users", headers=hdrs["ADM-01"])
            assert users_list.status_code == 200
            found = [x for x in users_list.json()["items"] if x["officer_id"] == u["officer_id"]][0]
            assert found["status"] == "active"
            assert found["last_login_at"] is not None

            # 4. Enumeration-safe forgot-password: unknown email returns identical 200 & sends nothing
            fp_unknown = client.post(
                "/auth/forgot-password",
                json={"email": "nobody@example.test"},
            )
            fp_active = client.post(
                "/auth/forgot-password",
                json={"email": "new.officer@example.test"},
            )
            assert fp_unknown.status_code == 200
            assert fp_active.status_code == 200
            assert fp_unknown.json() == fp_active.json()
            assert len(sender.resets) == 1
            reset_tok = _extract_token(sender.resets[0]["link"])

            # 5. Advance clock 2s, reset password -> revokes jwt1
            now_ts[0] += 2.0
            rp_ok = client.post(
                "/auth/reset-password",
                json={"token": reset_tok, "new_password": "NewPass#99"},
            )
            assert rp_ok.status_code == 200

            # Old session jwt1 is now revoked (401)
            assert client.get("/auth/me", headers={"Authorization": f"Bearer {jwt1}"}).status_code == 401

            # New login with NewPass#99 works
            now_ts[0] += 2.0
            login2 = client.post(
                "/auth/login",
                json={"email": "new.officer@example.test", "password": "NewPass#99"},
            )
            assert login2.status_code == 200

            # 6. Last-admin protection & role/deactivate/reactivate (while ADM-01 JWT is still valid)
            self_deact = client.post("/admin/users/ADM-01/deactivate", headers=hdrs["ADM-01"])
            assert self_deact.status_code == 409

            last_demote = client.patch(
                "/admin/users/ADM-01/role",
                headers=hdrs["ADM-01"],
                json={"role": "officer"},
            )
            assert last_demote.status_code == 409

            # Promote new officer to senior_officer, deactivate & reactivate
            prom = client.patch(
                f"/admin/users/{u['officer_id']}/role",
                headers=hdrs["ADM-01"],
                json={"role": "senior_officer"},
            )
            assert prom.status_code == 200
            assert prom.json()["role"] == "senior_officer"

            deact = client.post(f"/admin/users/{u['officer_id']}/deactivate", headers=hdrs["ADM-01"])
            assert deact.status_code == 200
            assert deact.json()["status"] == "disabled"
            assert client.get("/auth/me", headers={"Authorization": f"Bearer {login2.json()['access_token']}"}).status_code == 401

            react = client.post(f"/admin/users/{u['officer_id']}/reactivate", headers=hdrs["ADM-01"])
            assert react.status_code == 200
            assert react.json()["status"] == "active"

            # 7. Expired reset token (>60 min) fails
            fp2 = client.post(
                "/auth/forgot-password",
                json={"email": "new.officer@example.test"},
            )
            assert fp2.status_code == 200
            reset_tok2 = _extract_token(sender.resets[1]["link"])
            now_ts[0] += 3700.0  # > 60 minutes
            rp_exp = client.post(
                "/auth/reset-password",
                json={"token": reset_tok2, "new_password": "NewPass#77"},
            )
            assert rp_exp.status_code == 422

            # 8. Rate limit on forgot-password (limit=5 per min)
            for _ in range(5):
                client.post("/auth/forgot-password", json={"email": "ratelimited@example.test"})
            rl_resp = client.post("/auth/forgot-password", json={"email": "ratelimited@example.test"})
            assert rl_resp.status_code == 429

    # 9. Audit & logs must contain zero raw tokens and zero raw emails
    audit_blob = str([e.payload for e in repo.list_audit_events()])
    assert tok1 not in audit_blob
    assert tok2 not in audit_blob
    assert reset_tok not in audit_blob
    assert "new.officer@example.test" not in audit_blob
    assert "nobody@example.test" not in audit_blob

    log_blob = "\n".join(r.getMessage() for r in caplog.records)
    assert tok1 not in log_blob
    assert tok2 not in log_blob
    assert reset_tok not in log_blob
    assert "new.officer@example.test" not in log_blob


# ---------------------------------------------------------------------------
# Postgres Temp-Schema End-to-End Test (RUN_DB_TESTS=1)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not RUN_DB_TESTS, reason="Set RUN_DB_TESTS=1 to run P3 Postgres temp-schema e2e test.")
def test_p3_postgres_temp_schema_e2e(tmp_path: Path) -> None:
    db_url = os.environ["DATABASE_URL"]
    schema = f"test_{uuid.uuid4().hex[:10]}"
    pool = create_app_pool(db_url=db_url, min_size=1, max_size=2)
    pool.open(wait=True, timeout=30.0)
    sender = _CapturingEmailSender()
    now_ts = [time.time()]

    try:
        summary = run_migrations(db_url=db_url, schema=schema, setup_checkpointer=False)
        assert "006_staff_onboarding.sql" in summary["applied_now"]

        repo = PostgresRepository(pool=pool, schema=schema)
        repo.create_officer(
            OfficerRecord(
                id="ADM-PG",
                email="admin.pg@example.test",
                full_name="PG Admin",
                password_hash=hash_password("AdminPass#26"),
                role="admin",
                active=True,
                failed_login_count=0,
                locked_until=None,
                created_at=utc_now_iso(),
                status="active",
            )
        )

        settings = load_settings(
            load_env=False,
            overrides={
                "ARTIFACTS_DIR": str(tmp_path / "artifacts"),
                "UPLOAD_DIR": str(tmp_path / "uploads"),
                "AUDIT_DIR": str(tmp_path / "audit"),
                "JWT_SECRET": TEST_ONLY_JWT_SECRET,
                "REQUIRE_GATEWAY_KEY": "false",
                "REPOSITORY_BACKEND": "postgres",
                "CHECKPOINT_BACKEND": "memory",
                "DB_SCHEMA": schema,
                "DATABASE_URL": db_url,
                "WEB_BASE_URL": "https://portal.example.test",
                "ALLOW_DEGRADED": "true",
            },
        )
        from api.deps import ServiceOverrides

        app = create_app(
            settings,
            services=ServiceOverrides(
                repository=repo,
                clock=lambda: now_ts[0],
                email_sender=sender,
            ),
        )
        with TestClient(app) as client:
            adm_login = client.post(
                "/auth/login",
                json={"email": "admin.pg@example.test", "password": "AdminPass#26"},
            )
            assert adm_login.status_code == 200
            adm_hdr = {"Authorization": f"Bearer {adm_login.json()['access_token']}"}

            inv = client.post(
                "/admin/users",
                headers=adm_hdr,
                json={"email": "pg.staff@example.test", "full_name": "PG Staff", "role": "officer"},
            )
            assert inv.status_code == 201
            inv_tok = _extract_token(sender.invites[0]["link"])

            acc = client.post(
                "/auth/accept-invite",
                json={"token": inv_tok, "new_password": "StaffPass#26"},
            )
            assert acc.status_code == 200

            login1 = client.post(
                "/auth/login",
                json={"email": "pg.staff@example.test", "password": "StaffPass#26"},
            )
            assert login1.status_code == 200
            jwt1 = login1.json()["access_token"]

            fp = client.post("/auth/forgot-password", json={"email": "pg.staff@example.test"})
            assert fp.status_code == 200
            rst_tok = _extract_token(sender.resets[0]["link"])

            now_ts[0] += 3.0
            rp = client.post(
                "/auth/reset-password",
                json={"token": rst_tok, "new_password": "StaffRst#26"},
            )
            assert rp.status_code == 200
            assert client.get("/auth/me", headers={"Authorization": f"Bearer {jwt1}"}).status_code == 401

            now_ts[0] += 2.0
            login2 = client.post(
                "/auth/login",
                json={"email": "pg.staff@example.test", "password": "StaffRst#26"},
            )
            assert login2.status_code == 200
    finally:
        with pool.connection() as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        pool.close()
