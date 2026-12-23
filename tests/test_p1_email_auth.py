"""P1 tests: email auth, password policy, change-password, audit HMAC, parity, and migration 003."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import uuid

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver
import psycopg
from psycopg import sql
import pytest

from api.config import PROJECT_ROOT
from api.db import create_app_pool, validate_schema_name
from api.main import create_app
from api.manage import create_officer_account
from api.migrations_runner import run_migrations
from api.repository import InMemoryRepository, OfficerRecord, PostgresRepository, utc_now_iso
from api.security import (
    PASSWORD_DENYLIST_ENABLED,
    PASSWORD_MAX_LENGTH,
    PASSWORD_MIN_LENGTH,
    PASSWORD_REQUIRE_SPECIAL,
    PASSWORD_REQUIRE_UPPERCASE,
    PASSWORD_SPECIAL_CHARS,
    PasswordPolicyConfig,
    PasswordPolicyViolation,
    _hash_password_raw,
    hash_password,
    normalize_and_validate_email,
    validate_password_policy,
)
from src.policy_docs import parse_rules
from src.policy_store import InMemoryPolicyStore, FakeEmbeddingClient, ingest_policy_to_store, load_database_url
from tests.test_security_day20 import (
    FakeLLMClient,
    _clean_extraction_json,
    _make_fake_scorer,
    _make_test_settings,
)

RUN_DB_TESTS = os.getenv("RUN_DB_TESTS", "").strip() == "1"


def _build_p1_app(tmp_path: Path, *, settings_overrides: dict[str, str] | None = None):
    settings = _make_test_settings(tmp_path, **(settings_overrides or {}))
    repo = InMemoryRepository()
    now = utc_now_iso()
    repo.create_officer(
        OfficerRecord(
            id="OFF-P1",
            email="officer1@example.test",
            full_name="Officer One",
            password_hash=hash_password("ValidPass#1"),
            role="officer",
            active=True,
            failed_login_count=0,
            locked_until=None,
            created_at=now,
        )
    )
    repo.create_officer(
        OfficerRecord(
            id="OFF-INACT",
            email="inactive@example.test",
            full_name="Inactive Officer",
            password_hash=hash_password("ValidPass#1"),
            role="officer",
            active=False,
            failed_login_count=0,
            locked_until=None,
            created_at=now,
        )
    )
    repo.create_officer(
        OfficerRecord(
            id="OFF-LEG",
            email="legacy@example.test",
            full_name="Legacy Officer",
            # 20-char legacy password bypassing creation policy
            password_hash=_hash_password_raw("legacy-twenty-charpw"),
            role="officer",
            active=True,
            failed_login_count=0,
            locked_until=None,
            created_at=now,
        )
    )
    rules = parse_rules(Path("policy/lending_policy.md").read_text(encoding="utf-8"))
    store = InMemoryPolicyStore()
    embedder = FakeEmbeddingClient(output_dim=64)
    ingest_policy_to_store(store=store, rules=rules, embedder=embedder)
    app = create_app(
        settings=settings,
        services=pytest.importorskip("api.deps").ServiceOverrides(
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
    return app, settings, repo


def test_email_normalization_and_validation() -> None:
    assert normalize_and_validate_email("  Officer1@Example.TEST ") == "officer1@example.test"
    # NFKC fullwidth normalization
    assert normalize_and_validate_email("Ｏｆｆｉｃｅｒ１＠ｅｘａｍｐｌｅ．ｔｅｓｔ") == "officer1@example.test"

    for bad in (
        "",
        "   ",
        "no-at-sign.example.test",
        "bad user@example.test",
        "user\n@example.test",
        "user\x00@example.test",
        "user@localhost",
        "user..name@example.test",
        f"{'a' * 245}@example.test",
    ):
        with pytest.raises(ValueError):
            normalize_and_validate_email(bad)


def test_password_policy_boundaries_and_denylist() -> None:
    # 8 and 12 char boundaries pass
    assert validate_password_policy("Abcdef1!") == "Abcdef1!"
    assert validate_password_policy("Abcdefghij1!") == "Abcdefghij1!"

    cases = [
        ("Abcde1!", "too_short"),
        ("Abcdefghijk1!", "too_long"),
        ("abcdef1!", "missing_uppercase"),
        ("Abcdef12", "missing_special"),
        ("!@#$%^&*", "missing_uppercase"),
        ("Password1!", "common_password"),
        ("Lendsense!", "common_password"),
    ]
    for pw, expected_code in cases:
        with pytest.raises(PasswordPolicyViolation) as exc_info:
            validate_password_policy(pw)
        assert exc_info.value.code == expected_code
        assert pw not in str(exc_info.value)

    # Denylist can be disabled via config
    no_deny = PasswordPolicyConfig(denylist_enabled=False)
    assert validate_password_policy("Password1!", policy=no_deny) == "Password1!"


def test_enumeration_safe_login_and_legacy_20_char_password(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dummy_calls: list[str] = []
    import api.main as api_main

    orig_dummy = api_main.dummy_password_verify

    def _spy_dummy(pw: str) -> bool:
        dummy_calls.append(pw)
        return orig_dummy(pw)

    monkeypatch.setattr(api_main, "dummy_password_verify", _spy_dummy)

    app, _s, _r = _build_p1_app(tmp_path, settings_overrides={"RATE_LIMIT_LOGIN_PER_MIN": "50"})
    with TestClient(app) as client:
        r_unk = client.post("/auth/login", json={"email": "unknown@example.test", "password": "ValidPass#1"})
        r_bad = client.post("/auth/login", json={"email": "officer1@example.test", "password": "WrongPass#1"})
        r_ina = client.post("/auth/login", json={"email": "inactive@example.test", "password": "ValidPass#1"})
        assert r_unk.status_code == 401
        assert r_bad.status_code == 401
        assert r_ina.status_code == 401
        assert r_unk.json()["error"]["message"] == r_bad.json()["error"]["message"] == r_ina.json()["error"]["message"]
        # Unknown and inactive both execute dummy scrypt verification
        assert len(dummy_calls) == 2

        # Legacy 20-char password works at login
        r_leg = client.post("/auth/login", json={"email": "legacy@example.test", "password": "legacy-twenty-charpw"})
        assert r_leg.status_code == 200
        assert r_leg.json()["email"] == "legacy@example.test"

        # Old username field is rejected (extra=forbid -> 422)
        r_old = client.post("/auth/login", json={"username": "officer1", "password": "ValidPass#1"})
        assert r_old.status_code == 422


def test_change_password_and_audit_redaction(tmp_path: Path) -> None:
    app, _s, repo = _build_p1_app(tmp_path, settings_overrides={"RATE_LIMIT_LOGIN_PER_MIN": "50"})
    with TestClient(app) as client:
        pol = client.get("/auth/password-policy")
        assert pol.status_code == 200
        assert pol.json()["min_length"] == PASSWORD_MIN_LENGTH
        assert pol.json()["max_length"] == PASSWORD_MAX_LENGTH
        assert pol.json()["special_chars"] == PASSWORD_SPECIAL_CHARS

        tok = client.post("/auth/login", json={"email": "officer1@example.test", "password": "ValidPass#1"}).json()["access_token"]
        hdr = {"Authorization": f"Bearer {tok}"}

        # Wrong current password -> 401
        r_wrong = client.post(
            "/auth/change-password",
            headers=hdr,
            json={"current_password": "WrongPass#1", "new_password": "NewValid#2"},
        )
        assert r_wrong.status_code == 401

        # Weak new password -> 422 with machine code
        r_weak = client.post(
            "/auth/change-password",
            headers=hdr,
            json={"current_password": "ValidPass#1", "new_password": "short"},
        )
        assert r_weak.status_code == 422
        assert r_weak.json()["error"]["code"] == "too_short"

        # Valid change -> 200 + token revoked
        r_ok = client.post(
            "/auth/change-password",
            headers=hdr,
            json={"current_password": "ValidPass#1", "new_password": "NewValid#2"},
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["changed"] is True
        assert r_ok.json()["revoked"] is True

        assert client.get("/auth/me", headers=hdr).status_code == 401
        assert client.post("/auth/login", json={"email": "officer1@example.test", "password": "ValidPass#1"}).status_code == 401
        assert client.post("/auth/login", json={"email": "officer1@example.test", "password": "NewValid#2"}).status_code == 200

    # Audit log must never contain raw email
    events = repo.list_audit_events()
    assert any(e.action == "password_changed" for e in events)
    for ev in events:
        serialized = json.dumps(ev.payload)
        assert "officer1@example.test" not in serialized
        if ev.action in ("login_success", "password_changed"):
            assert "email_hmac" in ev.payload


def test_cli_officer_helpers_and_openapi_no_username() -> None:
    repo = InMemoryRepository()
    created = create_officer_account(
        repo,  # type: ignore[arg-type]
        email="  CLI.User@Example.TEST ",
        full_name="CLI User",
        password="CliValid#1",
        role="officer",
        officer_id="OFF-CLI1",
    )
    assert created.email == "cli.user@example.test"
    updated = repo.set_officer_email("OFF-CLI1", "Updated.User@Example.TEST")
    assert updated.email == "updated.user@example.test"
    events = repo.list_audit_events()
    assert any(e.action == "officer_created" for e in events)
    assert "cli.user@example.test" not in json.dumps(events[0].payload)

    openapi_text = (PROJECT_ROOT / "reports" / "openapi.json").read_text(encoding="utf-8")
    assert '"username"' not in openapi_text


def test_python_web_openapi_password_policy_parity(tmp_path: Path) -> None:
    ts_text = (PROJECT_ROOT / "web" / "src" / "lib" / "password-policy.ts").read_text(encoding="utf-8")
    min_m = re.search(r"export const PASSWORD_MIN_LENGTH = (\d+);", ts_text)
    max_m = re.search(r"export const PASSWORD_MAX_LENGTH = (\d+);", ts_text)
    upp_m = re.search(r"export const PASSWORD_REQUIRE_UPPERCASE = (true|false);", ts_text)
    spc_m = re.search(r"export const PASSWORD_REQUIRE_SPECIAL = (true|false);", ts_text)
    den_m = re.search(r"export const PASSWORD_DENYLIST_ENABLED = (true|false);", ts_text)
    assert min_m and max_m and upp_m and spc_m and den_m

    assert int(min_m.group(1)) == PASSWORD_MIN_LENGTH
    assert int(max_m.group(1)) == PASSWORD_MAX_LENGTH
    assert (upp_m.group(1) == "true") is PASSWORD_REQUIRE_UPPERCASE
    assert (spc_m.group(1) == "true") is PASSWORD_REQUIRE_SPECIAL
    assert (den_m.group(1) == "true") is PASSWORD_DENYLIST_ENABLED

    # Also verify /auth/password-policy endpoint matches
    app, _s, _r = _build_p1_app(tmp_path)
    with TestClient(app) as client:
        data = client.get("/auth/password-policy").json()
        assert data["min_length"] == PASSWORD_MIN_LENGTH
        assert data["max_length"] == PASSWORD_MAX_LENGTH
        assert data["special_chars"] == PASSWORD_SPECIAL_CHARS


@pytest.mark.skipif(not RUN_DB_TESTS, reason="Set RUN_DB_TESTS=1 to run Postgres migration 003 test.")
def test_migration_003_idempotency_temp_schema() -> None:
    db_url = load_database_url()
    schema = validate_schema_name(f"test_{uuid.uuid4().hex[:12]}")
    try:
        s1 = run_migrations(db_url=db_url, schema=schema, setup_checkpointer=False)
        assert "003_email_auth.sql" in s1["applied_now"]
        s2 = run_migrations(db_url=db_url, schema=schema, setup_checkpointer=False)
        assert s2["applied_now"] == []

        pool = create_app_pool(db_url=db_url, min_size=1, max_size=2)
        pool.open(wait=True, timeout=15.0)
        try:
            repo = PostgresRepository(pool=pool, schema=schema, owns_pool=False)
            off = create_officer_account(
                repo,
                email="mig003@example.test",
                full_name="Mig Officer",
                password="ValidPass#1",
                role="officer",
                officer_id="OFF-MIG1",
            )
            assert off.email == "mig003@example.test"
            updated = repo.set_officer_email("OFF-MIG1", "mig003_new@example.test")
            assert updated.email == "mig003_new@example.test"
        finally:
            pool.close()
    finally:
        with psycopg.connect(db_url, autocommit=True) as conn:
            conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema)))
