"""Day 20 offline security, auth, rate-limiting, audit-chain, and temp-storage tests."""

from __future__ import annotations

from dataclasses import replace
import io
import logging
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import jwt
from langgraph.checkpoint.memory import MemorySaver
import pytest
from starlette.requests import Request

from api.audit import canonical_audit_json, sanitize_audit_payload, verify_audit_chain
from api.config import load_settings
from api.deps import ServiceOverrides
from api.errors import API_LOGGER_NAME, JsonLogFormatter
from api.main import create_app
from api.ratelimit import SlidingWindowRateLimiter, extract_client_ip
from api.repository import InMemoryRepository, OfficerRecord, utc_now_iso
from api.security import (
    JWT_AUDIENCE,
    JWT_ISSUER,
    UnauthorizedError,
    create_access_token,
    decode_access_token,
    dummy_password_verify,
    hash_password,
    verify_password,
)
from api.storage import sweep_stale_temp_pdfs, temp_slip_file
from src import extract
from src.llm import FakeLLMClient
from src.policy_docs import parse_rules
from src.policy_store import FakeEmbeddingClient, InMemoryPolicyStore, ingest_policy_to_store
from tests.test_api import (
    TEST_ONLY_JWT_SECRET,
    _clean_extraction_json,
    _make_fake_scorer,
    _make_pdf_bytes,
    _make_test_settings,
    _valid_app_payload,
)


def _setup_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    clock_box: list[float] | None = None,
    mono_box: list[float] | None = None,
    settings_overrides: dict[str, str] | None = None,
    llm_responses: list[str] | None = None,
    fake_scorer: Any = None,
    failing_graph: bool = False,
):
    monkeypatch.setattr(extract, "ALLOWED_SLIP_DIRS", extract.ALLOWED_SLIP_DIRS)
    settings = _make_test_settings(tmp_path, **(settings_overrides or {}))
    repo = InMemoryRepository()
    now = utc_now_iso()
    pw_hash = hash_password("StrongPass#1")
    for oid, uname, role in (
        ("OFF-01", "officer1", "officer"),
        ("OFF-02", "officer2", "officer"),
        ("SEN-01", "senior1", "senior_officer"),
        ("SEN-02", "senior2", "senior_officer"),
        ("ADM-01", "admin1", "admin"),
    ):
        repo.create_officer(
            OfficerRecord(
                id=oid,
                email=f"{uname}@example.test",
                full_name=uname,
                password_hash=pw_hash,
                role=role,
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

    wall_fn = (lambda: clock_box[0]) if clock_box is not None else None
    mono_fn = (lambda: mono_box[0]) if mono_box is not None else None

    app = create_app(
        settings=settings,
        services=ServiceOverrides(
            repository=repo,
            llm_client=FakeLLMClient(responses=llm_responses or [_clean_extraction_json()]),
            embedder=embedder,
            policy_store=store,
            fake_scorer=fake_scorer or _make_fake_scorer(),
            checkpointer=MemorySaver(),
            enable_rag_answer=False,
            use_db_pool=False,
            clock=wall_fn,
            mono_clock=mono_fn,
        ),
    )
    return app, settings, repo


# ---------------------------------------------------------------------------
# (1) scrypt hashing round-trip, dummy verification, password policy
# ---------------------------------------------------------------------------
def test_scrypt_hashing_dummy_and_length_rules() -> None:
    pw = "ValidPass#12"
    h1 = hash_password(pw)
    h2 = hash_password(pw)
    assert h1.startswith("scrypt$16384$8$1$")
    assert h1 != h2  # unique 16-byte random salt
    assert verify_password(pw, h1) is True
    assert verify_password("WrongPass#12", h1) is False
    assert verify_password(pw, "malformed$hash") is False
    assert dummy_password_verify("anything") is False

    for bad_pw in ("Short1!", "TooLongPass#1", "noupper1!", "NoSpecial1", "null\x00pass!A"):
        with pytest.raises(ValueError):
            hash_password(bad_pw)


# ---------------------------------------------------------------------------
# (2) JWT verification, expiry, alg=none, tampered sig, wrong iss/aud, revocation
# ---------------------------------------------------------------------------
def test_jwt_validation_and_revocation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now_box = [1_765_900_000.0]
    token, jti, expires_in, _exp = create_access_token(
        subject="OFF-01",
        role="officer",
        secret=TEST_ONLY_JWT_SECRET,
        ttl_minutes=30,
        clock=lambda: now_box[0],
    )
    assert expires_in == 1800
    claims = decode_access_token(token, secret=TEST_ONLY_JWT_SECRET, clock=lambda: now_box[0])
    assert claims.sub == "OFF-01" and claims.jti == jti

    # Expired beyond 10s leeway
    now_box[0] += 1815.0
    with pytest.raises(UnauthorizedError, match="expired"):
        decode_access_token(token, secret=TEST_ONLY_JWT_SECRET, clock=lambda: now_box[0])

    # Reset clock; test forged signature, alg=none, HS512, wrong iss, wrong aud, missing jti
    now_box[0] = 1_765_900_000.0
    bad_sig = jwt.encode(
        {
            "sub": "OFF-01",
            "role": "officer",
            "jti": "j1",
            "iss": JWT_ISSUER,
            "aud": JWT_AUDIENCE,
            "iat": int(now_box[0]),
            "exp": int(now_box[0]) + 600,
        },
        "wrong-secret-at-least-32-characters-long!",
        algorithm="HS256",
    )
    with pytest.raises(UnauthorizedError):
        decode_access_token(bad_sig, secret=TEST_ONLY_JWT_SECRET, clock=lambda: now_box[0])

    none_alg = jwt.encode(
        {
            "sub": "OFF-01",
            "role": "officer",
            "jti": "j2",
            "iss": JWT_ISSUER,
            "aud": JWT_AUDIENCE,
            "iat": int(now_box[0]),
            "exp": int(now_box[0]) + 600,
        },
        "",
        algorithm="none",
    )
    with pytest.raises(UnauthorizedError):
        decode_access_token(none_alg, secret=TEST_ONLY_JWT_SECRET, clock=lambda: now_box[0])

    hs512_tok = jwt.encode(
        {
            "sub": "OFF-01",
            "role": "officer",
            "jti": "j3",
            "iss": JWT_ISSUER,
            "aud": JWT_AUDIENCE,
            "iat": int(now_box[0]),
            "exp": int(now_box[0]) + 600,
        },
        TEST_ONLY_JWT_SECRET,
        algorithm="HS512",
    )
    with pytest.raises(UnauthorizedError):
        decode_access_token(hs512_tok, secret=TEST_ONLY_JWT_SECRET, clock=lambda: now_box[0])

    for bad_claims in (
        {"iss": "evil-issuer"},
        {"aud": "other-audience"},
        {"jti": None},
    ):
        payload = {
            "sub": "OFF-01",
            "role": "officer",
            "jti": "j4",
            "iss": JWT_ISSUER,
            "aud": JWT_AUDIENCE,
            "iat": int(now_box[0]),
            "exp": int(now_box[0]) + 600,
        }
        payload.update(bad_claims)
        if payload["jti"] is None:
            del payload["jti"]
        bad_tok = jwt.encode(payload, TEST_ONLY_JWT_SECRET, algorithm="HS256")
        with pytest.raises(UnauthorizedError):
            decode_access_token(bad_tok, secret=TEST_ONLY_JWT_SECRET, clock=lambda: now_box[0])

    # Logout revokes jti on subsequent request
    app, _s, _r = _setup_app(tmp_path, monkeypatch, clock_box=now_box)
    with TestClient(app) as client:
        login = client.post(
            "/auth/login",
            json={"email": "officer1@example.test", "password": "StrongPass#1"},
        )
        assert login.status_code == 200
        tok = login.json()["access_token"]
        hdr = {"Authorization": f"Bearer {tok}"}
        assert client.get("/auth/me", headers=hdr).status_code == 200
        assert client.post("/auth/logout", headers=hdr).status_code == 200
        rev_resp = client.get("/auth/me", headers=hdr)
        assert rev_resp.status_code == 401
        assert rev_resp.headers["www-authenticate"] == "Bearer"


# ---------------------------------------------------------------------------
# (3) Login generic errors, 5-failure lockout, Retry-After, expiry with fake clock
# ---------------------------------------------------------------------------
def test_login_lockout_and_reset_with_fake_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now_box = [1_765_900_000.0]
    mono_box = [100.0]
    app, _s, repo = _setup_app(
        tmp_path,
        monkeypatch,
        clock_box=now_box,
        mono_box=mono_box,
        settings_overrides={"RATE_LIMIT_LOGIN_PER_MIN": "50"},
    )
    with TestClient(app) as client:
        # Unknown user returns exact same generic 401 error as wrong password
        r_unk = client.post("/auth/login", json={"email": "no_such_user@example.test", "password": "WrongPass#12"})
        r_bad = client.post("/auth/login", json={"email": "officer1@example.test", "password": "WrongPass#12"})
        assert r_unk.status_code == 401 and r_bad.status_code == 401
        assert r_unk.json()["error"]["message"] == r_bad.json()["error"]["message"]

        # 4 more wrong attempts -> total 5 failures -> account locked
        for _ in range(4):
            r = client.post("/auth/login", json={"email": "officer1@example.test", "password": "WrongPass#12"})
            assert r.status_code == 401

        # Even with the CORRECT password, locked account returns 429 + Retry-After
        r_locked = client.post(
            "/auth/login",
            json={"email": "officer1@example.test", "password": "StrongPass#1"},
        )
        assert r_locked.status_code == 429
        assert r_locked.json()["error"]["code"] == "rate_limited"
        assert int(r_locked.headers["retry-after"]) > 0

        # Advance clock past 15-minute lockout -> valid login succeeds & resets failure count
        now_box[0] += 16 * 60
        r_ok = client.post(
            "/auth/login",
            json={"email": "officer1@example.test", "password": "StrongPass#1"},
        )
        assert r_ok.status_code == 200
        off = repo.get_officer_by_email("officer1@example.test")
        assert off is not None and off.failed_login_count == 0 and off.locked_until is None


# ---------------------------------------------------------------------------
# (4) Authorization (401 vs 403), endpoint auth coverage, policy RBAC role matrix
# ---------------------------------------------------------------------------
def test_authorization_401_403_and_policy_role_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _s, _r = _setup_app(
        tmp_path,
        monkeypatch,
        fake_scorer=_make_fake_scorer(raw_prob=0.35, cal_prob=0.35, zone="high"),
    )
    with TestClient(app) as client:
        # /health and /auth/login are public; all other endpoints require token (401)
        assert client.get("/health").status_code == 200
        for method, path in (
            ("GET", "/auth/me"),
            ("POST", "/auth/logout"),
            ("GET", "/applications"),
            ("POST", "/applications"),
            ("GET", "/applications/APP-1"),
            ("POST", "/applications/APP-1/documents"),
            ("POST", "/applications/APP-1/score"),
            ("GET", "/applications/APP-1/review"),
            ("POST", "/applications/APP-1/decision"),
            ("GET", "/applications/APP-1/audit"),
            ("GET", "/admin/audit/verify"),
        ):
            resp = client.request(method, path)
            assert resp.status_code == 401, f"{method} {path} returned {resp.status_code}"
            assert resp.headers["www-authenticate"] == "Bearer"

        # Log in officer1, officer2, senior1, admin1
        tokens = {}
        for uname in ("officer1", "officer2", "senior1", "admin1"):
            r = client.post("/auth/login", json={"email": f"{uname}@example.test", "password": "StrongPass#1"})
            assert r.status_code == 200
            tokens[uname] = {"Authorization": f"Bearer {r.json()['access_token']}"}

        # Admin blocked from underwriting; officers blocked from /admin/audit/verify
        assert client.post("/applications", json=_valid_app_payload(), headers=tokens["admin1"]).status_code == 403
        assert client.get("/admin/audit/verify", headers=tokens["officer1"]).status_code == 403
        assert client.get("/admin/audit/verify", headers=tokens["senior1"]).status_code == 403
        assert client.get("/admin/audit/verify", headers=tokens["admin1"]).status_code == 200

        # Officer1 creates, uploads, scores high-risk >= 1.5M case -> requires_second_review=True
        aid = client.post(
            "/applications",
            json=_valid_app_payload(requested_loan_amount=2_000_000),
            headers=tokens["officer1"],
        ).json()["application_id"]
        client.post(
            f"/applications/{aid}/documents",
            files={"file": ("slip.pdf", _make_pdf_bytes(), "application/pdf")},
            headers=tokens["officer1"],
        )
        client.post(f"/applications/{aid}/score", headers=tokens["officer1"])

        # Officer1 can submit first decision -> awaiting_second_review
        d1 = client.post(
            f"/applications/{aid}/decision",
            json={"action": "decline", "reason": "High risk."},
            headers=tokens["officer1"],
        )
        assert d1.status_code == 200
        assert d1.json()["status"] == "awaiting_second_review"

        # Officer2 (standard officer) CANNOT finalize second review (403); admin also 403
        assert client.post(
            f"/applications/{aid}/decision",
            json={"action": "decline", "reason": "Concur."},
            headers=tokens["officer2"],
        ).status_code == 403
        assert client.post(
            f"/applications/{aid}/decision",
            json={"action": "decline", "reason": "Concur."},
            headers=tokens["admin1"],
        ).status_code == 403

        # Senior1 CAN finalize second review (200)
        d2 = client.post(
            f"/applications/{aid}/decision",
            json={"action": "decline", "reason": "Senior concur."},
            headers=tokens["senior1"],
        )
        assert d2.status_code == 200
        assert d2.json()["status"] == "decided"

        # Officer1 can read application-scoped audit; admin cannot access /applications/{id}/audit
        aud = client.get(f"/applications/{aid}/audit", headers=tokens["officer1"])
        assert aud.status_code == 200
        assert len(aud.json()["events"]) >= 4
        assert client.get(f"/applications/{aid}/audit", headers=tokens["admin1"]).status_code == 403

    # R-10.1 exception check: DBR > 45% or tenure < 1.0 -> officer cannot approve (403); senior_officer can
    app_exc, _se, _re = _setup_app(
        tmp_path / "exc",
        monkeypatch,
        fake_scorer=_make_fake_scorer(raw_prob=0.05, cal_prob=0.06, zone="low"),
    )
    with TestClient(app_exc) as client_e:
        t_off = {"Authorization": f"Bearer {client_e.post('/auth/login', json={'email': 'officer1@example.test', 'password': 'StrongPass#1'}).json()['access_token']}"}
        t_sen = {"Authorization": f"Bearer {client_e.post('/auth/login', json={'email': 'senior1@example.test', 'password': 'StrongPass#1'}).json()['access_token']}"}
        aid_e = client_e.post(
            "/applications",
            json=_valid_app_payload(employment_years=0.5),
            headers=t_off,
        ).json()["application_id"]
        client_e.post(
            f"/applications/{aid_e}/documents",
            files={"file": ("slip.pdf", _make_pdf_bytes(), "application/pdf")},
            headers=t_off,
        )
        sc_e = client_e.post(f"/applications/{aid_e}/score", headers=t_off).json()
        assert "R-3.1" in sc_e["applicable_rule_ids"]
        assert client_e.post(
            f"/applications/{aid_e}/decision",
            json={"action": "approve", "reason": "Exception override."},
            headers=t_off,
        ).status_code == 403
        assert client_e.post(
            f"/applications/{aid_e}/decision",
            json={"action": "approve", "reason": "Senior R-10.1 tenure exception granted."},
            headers=t_sen,
        ).status_code == 200


# ---------------------------------------------------------------------------
# (5) Rate limiter: windows, isolation, 429 Retry-After, bounded memory, TRUST_PROXY
# ---------------------------------------------------------------------------
def test_rate_limiter_windows_lru_and_proxy_ip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mono_box = [1000.0]
    limiter = SlidingWindowRateLimiter(max_keys=3, clock=lambda: mono_box[0])
    assert limiter.check_and_hit("k1", limit=2, window_seconds=60).allowed is True
    assert limiter.check_and_hit("k1", limit=2, window_seconds=60).allowed is True
    d_block = limiter.check_and_hit("k1", limit=2, window_seconds=60)
    assert d_block.allowed is False and d_block.retry_after_seconds == 60
    assert limiter.check_and_hit("k2", limit=2, window_seconds=60).allowed is True
    # Advance past window -> allowed again
    mono_box[0] += 61.0
    assert limiter.check_and_hit("k1", limit=2, window_seconds=60).allowed is True
    # Bounded LRU eviction (max_keys=3)
    limiter.check_and_hit("k3", limit=5)
    limiter.check_and_hit("k4", limit=5)
    assert limiter.tracked_key_count() == 3

    # TRUST_PROXY false ignores X-Forwarded-For; true uses right-most untrusted hop
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/health",
        "headers": [(b"x-forwarded-for", b"198.51.100.99, 203.0.113.42")],
        "client": ("10.0.0.5", 12345),
    }
    req = Request(scope)
    assert extract_client_ip(req, trust_proxy=False) == "10.0.0.5"
    assert extract_client_ip(req, trust_proxy=True) == "203.0.113.42"

    # API 429 on /auth/login flood
    app, _s, _r = _setup_app(
        tmp_path,
        monkeypatch,
        mono_box=mono_box,
        settings_overrides={"RATE_LIMIT_LOGIN_PER_MIN": "2"},
    )
    with TestClient(app) as client:
        client.post("/auth/login", json={"email": "officer1@example.test", "password": "WrongPass#12"})
        client.post("/auth/login", json={"email": "officer1@example.test", "password": "WrongPass#12"})
        r_429 = client.post("/auth/login", json={"email": "officer1@example.test", "password": "WrongPass#12"})
        assert r_429.status_code == 429
        assert r_429.json()["error"]["code"] == "rate_limited"
        assert int(r_429.headers["retry-after"]) >= 1


# ---------------------------------------------------------------------------
# (6) Audit chain: linear construction, tamper/removal/reorder detection, redaction
# ---------------------------------------------------------------------------
def test_audit_chain_verification_and_redaction() -> None:
    repo = InMemoryRepository()
    e1 = repo.append_audit_event(
        actor="OFF-01", action="a1", entity="app", entity_id="APP-1", request_id="r1", payload={"x": 1}
    )
    e2 = repo.append_audit_event(
        actor="OFF-01", action="a2", entity="app", entity_id="APP-1", request_id="r2", payload={"y": 2}
    )
    e3 = repo.append_audit_event(
        actor="OFF-01", action="a3", entity="app", entity_id="APP-1", request_id="r3", payload={"z": 3}
    )
    entries = [e1, e2, e3]
    ok, broken, _msg = verify_audit_chain(entries)
    assert ok is True and broken is None

    # Modified payload detected at seq=2
    modified = [e1, replace(e2, payload={"y": 999}), e3]
    ok_mod, broken_mod, _ = verify_audit_chain(modified)
    assert ok_mod is False and broken_mod == 2

    # Removed entry detected
    ok_rem, broken_rem, _ = verify_audit_chain([e1, e3])
    assert ok_rem is False and broken_rem == 3

    # Reordered entries detected
    ok_reo, broken_reo, _ = verify_audit_chain([e1, e3, e2])
    assert ok_reo is False and broken_reo == 3

    # Canonical JSON stability
    assert canonical_audit_json({"b": 2, "a": 1}) == '{"a":1,"b":2}'

    # Payload redaction rejects forbidden secret/password/token keys
    for bad_key in ("password", "token", "jwt_secret", "authorization", "raw_slip_text"):
        with pytest.raises(ValueError, match="Forbidden"):
            sanitize_audit_payload({bad_key: "secret"})


# ---------------------------------------------------------------------------
# (7) Log redaction of Authorization headers, passwords, and tokens
# ---------------------------------------------------------------------------
def test_log_redaction_of_auth_headers_passwords_and_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _s, _r = _setup_app(tmp_path, monkeypatch)
    logger = logging.getLogger(API_LOGGER_NAME)
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonLogFormatter())
    logger.addHandler(handler)
    try:
        with TestClient(app) as client:
            secret_pw = "StrongPass#1"
            r_login = client.post(
                "/auth/login",
                json={"email": "officer1@example.test", "password": secret_pw},
            )
            tok = r_login.json()["access_token"]
            client.get("/auth/me", headers={"Authorization": f"Bearer {tok}"})
            client.post("/auth/logout", headers={"Authorization": f"Bearer {tok}"})
        logged = stream.getvalue()
        assert secret_pw not in logged
        assert tok not in logged
        assert "Bearer " not in logged
        assert TEST_ONLY_JWT_SECRET not in logged
    finally:
        logger.removeHandler(handler)


# ---------------------------------------------------------------------------
# (8) DocumentStorage temp file cleanup on success/exception + stale sweep
# ---------------------------------------------------------------------------
def test_temp_slip_file_cleanup_and_stale_sweep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    upload_dir = tmp_path / "uploads"
    pdf_bytes = _make_pdf_bytes()

    with temp_slip_file(pdf_bytes, upload_dir) as p:
        assert p.exists()
        assert p.read_bytes() == pdf_bytes
    assert list(upload_dir.glob("*.pdf")) == []

    with pytest.raises(RuntimeError):
        with temp_slip_file(pdf_bytes, upload_dir) as p2:
            assert p2.exists()
            raise RuntimeError("boom inside graph")
    assert list(upload_dir.glob("*.pdf")) == []

    # Stale sweep removes leftover PDFs at startup
    (upload_dir / "stale1.pdf").write_bytes(pdf_bytes)
    (upload_dir / "stale2.pdf").write_bytes(pdf_bytes)
    removed = sweep_stale_temp_pdfs(upload_dir)
    assert removed == 2
    assert list(upload_dir.glob("*.pdf")) == []

    # Graph failure inside /score still deletes temp file
    app, settings, _r = _setup_app(tmp_path / "app_err", monkeypatch)

    def _boom_graph(*_a, **_kw):
        raise RuntimeError("graph boom")

    with TestClient(app, raise_server_exceptions=False) as client:
        tok = client.post("/auth/login", json={"email": "officer1@example.test", "password": "StrongPass#1"}).json()["access_token"]
        hdr = {"Authorization": f"Bearer {tok}"}
        aid = client.post("/applications", json=_valid_app_payload(), headers=hdr).json()["application_id"]
        client.post(
            f"/applications/{aid}/documents",
            files={"file": ("slip.pdf", pdf_bytes, "application/pdf")},
            headers=hdr,
        )
        monkeypatch.setattr(app.state.services.graph, "invoke", _boom_graph)
        r500 = client.post(f"/applications/{aid}/score", headers=hdr)
        assert r500.status_code == 500
        assert list(settings.upload_dir.glob("*.pdf")) == []


# ---------------------------------------------------------------------------
# (9), (10) Settings validation (short/missing JWT_SECRET) and DOCS_ENABLED=false
# ---------------------------------------------------------------------------
def test_settings_jwt_secret_guard_and_docs_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for bad_secret in ("", "too-short-secret"):
        with pytest.raises(ValueError, match="JWT_SECRET"):
            load_settings(load_env=False, overrides={"JWT_SECRET": bad_secret})

    app, _s, _r = _setup_app(
        tmp_path,
        monkeypatch,
        settings_overrides={"DOCS_ENABLED": "false"},
    )
    with TestClient(app) as client:
        assert client.get("/docs").status_code == 404
        assert client.get("/redoc").status_code == 404
        assert client.get("/openapi.json").status_code == 404
