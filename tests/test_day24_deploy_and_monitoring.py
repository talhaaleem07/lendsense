"""Day 24 offline tests: artifact fetch, gateway key, X-Client-IP, daily cap, latency, PSI drift, and deploy configs."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import json
import logging
import math
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import httpx
from langgraph.checkpoint.memory import MemorySaver
import pytest
import yaml

from api.artifacts_fetch import ArtifactFetchError, ensure_artifacts_from_github_release
from api.config import PROJECT_ROOT, load_settings
from api.deps import ServiceOverrides
from api.errors import API_LOGGER_NAME, JsonLogFormatter, scrub_sensitive_text
from api.main import create_app
from api.monitoring import (
    LatencyRingBuffer,
    classify_psi,
    compute_psi,
)
from api.repository import DriftObservationRecord, InMemoryRepository, OfficerRecord
from api.security import hash_password
from scripts.post_deploy_check import (
    check_cookie_flags,
    check_security_headers,
    format_summary_markdown,
    label_cold_start,
    StepRecord,
)
from src.llm import FakeLLMClient

_TEST_JWT_SECRET = "day24-test-jwt-secret-at-least-32-chars"
_TEST_GW_KEY = "day24-test-gateway-key-at-least-32-chars"


def _make_manifest(tmp_path: Path, payloads: dict[str, bytes]) -> Path:
    key_map = {
        "xgb_final.json": "xgb_final",
        "final_model_meta.json": "final_model_meta",
        "calibrator_isotonic.joblib": "calibrator_isotonic",
        "policy_thresholds.json": "policy_thresholds",
        "categories.json": "categories",
        "drift_reference.json": "drift_reference",
    }
    artifacts: dict[str, Any] = {}
    for fname, raw in payloads.items():
        k = key_map[fname]
        artifacts[k] = {
            "filename": fname,
            "size_bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"manifest_version": 1, "artifacts": artifacts}), encoding="utf-8")
    return manifest


def test_artifacts_fetch_success_redirect_strips_auth_and_idempotent(tmp_path: Path) -> None:
    payloads = {
        "xgb_final.json": b"xgb-bytes",
        "final_model_meta.json": b'{"model_name":"xgb"}',
        "calibrator_isotonic.joblib": b"cal-bytes",
        "policy_thresholds.json": b'{"t_low":0.132,"t_high":0.29}',
        "categories.json": b"{}",
    }
    manifest = _make_manifest(tmp_path, payloads)
    target = tmp_path / "dl"
    secret_tok = "ghp_super_secret_token_value_123456"
    seen_requests: list[tuple[str, str, str | None]] = []

    asset_id_by_name = {name: idx + 100 for idx, name in enumerate(payloads)}
    name_by_asset_id = {v: k for k, v in asset_id_by_name.items()}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append((request.url.host, request.url.path, request.headers.get("authorization")))
        if request.url.host == "api.github.com" and request.url.path.endswith("/releases/tags/v1"):
            return httpx.Response(
                200,
                json={
                    "assets": [
                        {"id": aid, "name": name, "size": len(payloads[name])}
                        for name, aid in asset_id_by_name.items()
                    ]
                },
            )
        if request.url.host == "api.github.com" and "/releases/assets/" in request.url.path:
            aid = int(request.url.path.rsplit("/", 1)[-1])
            fname = name_by_asset_id[aid]
            return httpx.Response(
                302,
                headers={"Location": f"https://objects.githubusercontent.com/dl/{fname}"},
            )
        if request.url.host == "objects.githubusercontent.com":
            assert request.headers.get("authorization") is None, "Authorization leaked to redirect host!"
            fname = request.url.path.rsplit("/", 1)[-1]
            return httpx.Response(200, content=payloads[fname])
        return httpx.Response(404)

    res1 = ensure_artifacts_from_github_release(
        manifest_path=manifest,
        target_dir=target,
        github_repo="owner/lendsense-artifacts",
        release_tag="v1",
        github_token=secret_tok,
        transport=httpx.MockTransport(handler),
        sleep_fn=lambda _s: None,
    )
    assert set(res1.downloaded) == set(payloads.keys())
    assert res1.skipped_valid == ()
    assert any(h == "objects.githubusercontent.com" and auth is None for h, _p, auth in seen_requests)

    # Idempotent second pass: zero network requests
    res2 = ensure_artifacts_from_github_release(
        manifest_path=manifest,
        target_dir=target,
        github_repo="owner/lendsense-artifacts",
        release_tag="v1",
        github_token=secret_tok,
        transport=httpx.MockTransport(lambda _r: pytest.fail("Should not call GitHub when valid")),
        sleep_fn=lambda _s: None,
    )
    assert res2.downloaded == ()
    assert set(res2.skipped_valid) == set(payloads.keys())


def test_artifacts_fetch_rejects_bad_hash_oversize_missing_and_redacts_token(tmp_path: Path) -> None:
    payloads = {
        "xgb_final.json": b"xgb-bytes",
        "final_model_meta.json": b"{}",
        "calibrator_isotonic.joblib": b"cal",
        "policy_thresholds.json": b"{}",
        "categories.json": b"{}",
    }
    manifest = _make_manifest(tmp_path, payloads)
    secret_tok = "github_pat_secret_never_leak_999"

    # 1. Wrong hash deletes file
    def bad_hash_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/releases/tags/v1"):
            return httpx.Response(200, json={"assets": [{"id": 1, "name": "xgb_final.json", "size": len(payloads["xgb_final.json"])}]})
        return httpx.Response(200, content=b"tampered!")

    target1 = tmp_path / "t1"
    with pytest.raises(ArtifactFetchError, match="Size mismatch|SHA-256 mismatch"):
        ensure_artifacts_from_github_release(
            manifest_path=manifest,
            target_dir=target1,
            github_repo="owner/repo",
            release_tag="v1",
            github_token=secret_tok,
            transport=httpx.MockTransport(bad_hash_handler),
            sleep_fn=lambda _s: None,
        )
    assert not (target1 / "xgb_final.json").exists()

    # 2. Size cap exceeded
    with pytest.raises(ArtifactFetchError, match="exceeds limit"):
        ensure_artifacts_from_github_release(
            manifest_path=manifest,
            target_dir=tmp_path / "t2",
            github_repo="owner/repo",
            release_tag="v1",
            github_token=secret_tok,
            max_total_bytes=5,
            transport=httpx.MockTransport(bad_hash_handler),
            sleep_fn=lambda _s: None,
        )

    # 3. 401/404 never exposes token
    with pytest.raises(ArtifactFetchError) as exc_info:
        ensure_artifacts_from_github_release(
            manifest_path=manifest,
            target_dir=tmp_path / "t3",
            github_repo="owner/repo",
            release_tag="v1",
            github_token=secret_tok,
            transport=httpx.MockTransport(lambda _r: httpx.Response(401)),
            sleep_fn=lambda _s: None,
        )
    assert secret_tok not in str(exc_info.value)


def test_degraded_health_when_artifacts_missing_with_allow_degraded(tmp_path: Path) -> None:
    cfg = load_settings(
        load_env=False,
        overrides={
            "JWT_SECRET": _TEST_JWT_SECRET,
            "REPOSITORY_BACKEND": "memory",
            "CHECKPOINT_BACKEND": "memory",
            "MODEL_DIR": str(tmp_path / "missing_artifacts"),
            "ALLOW_DEGRADED": "1",
        },
    )
    app = create_app(
        settings=cfg,
        services=ServiceOverrides(
            repository=InMemoryRepository(),
            llm_client=FakeLLMClient(responses=["{}"]),
            checkpointer=MemorySaver(),
        ),
    )
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "degraded"


def _build_day24_client(
    *,
    require_gateway_key: bool = False,
    api_gateway_key: str = "",
    daily_score_limit: int = 100,
    drift_reference: dict[str, Any] | None = None,
    drift_min_samples: int = 30,
    clock_fn: Any = None,
) -> tuple[TestClient, InMemoryRepository]:
    repo = InMemoryRepository()
    repo.create_officer(
        OfficerRecord(
            id="OFF-01",
            email="officer1@example.test",
            full_name="Officer One",
            password_hash=hash_password("OffPass#123!"),
            role="officer",
            active=True,
            failed_login_count=0,
            locked_until=None,
            created_at="2026-12-20T00:00:00+00:00",
        )
    )
    repo.create_officer(
        OfficerRecord(
            id="ADM-01",
            email="admin1@example.test",
            full_name="Admin One",
            password_hash=hash_password("AdmPass#123!"),
            role="admin",
            active=True,
            failed_login_count=0,
            locked_until=None,
            created_at="2026-12-20T00:00:00+00:00",
        )
    )
    cfg = load_settings(
        load_env=False,
        overrides={
            "JWT_SECRET": _TEST_JWT_SECRET,
            "REPOSITORY_BACKEND": "memory",
            "CHECKPOINT_BACKEND": "memory",
            "MODEL_DIR": str(PROJECT_ROOT / "artifacts"),
            "REQUIRE_GATEWAY_KEY": "true" if require_gateway_key else "false",
            "API_GATEWAY_KEY": api_gateway_key,
            "DAILY_SCORE_LIMIT": str(daily_score_limit),
            "DRIFT_MIN_SAMPLES": str(drift_min_samples),
            "RATE_LIMIT_LOGIN_PER_MIN": "3",
        },
    )
    app = create_app(
        settings=cfg,
        services=ServiceOverrides(
            repository=repo,
            llm_client=FakeLLMClient(responses=["{}"] * 20),
            checkpointer=MemorySaver(),
            enable_rag_answer=False,
            use_db_pool=False,
            clock=clock_fn,
            fake_scorer=lambda _df: {
                "raw_probability": 0.10,
                "calibrated_probability": 0.10,
                "zone": "low",
                "zone_action": "approve",
                "model_version": "fake",
                "calibrator_version": "fake",
                "t_low": 0.132,
                "t_high": 0.29,
            },
        ),
    )
    client = TestClient(app)
    client.__enter__()
    if drift_reference is not None:
        app.state.services.drift_reference = drift_reference
    return client, repo


def test_gateway_key_enforcement_and_client_ip_isolation() -> None:
    with pytest.raises(ValueError, match="API_GATEWAY_KEY"):
        load_settings(
            load_env=False,
            overrides={"JWT_SECRET": _TEST_JWT_SECRET, "REQUIRE_GATEWAY_KEY": "true", "API_GATEWAY_KEY": "short"},
        )

    client, _repo = _build_day24_client(require_gateway_key=True, api_gateway_key=_TEST_GW_KEY)
    try:
        # /health remains accessible without gateway key
        assert client.get("/health").status_code == 200

        # Missing or wrong gateway key -> 403 gateway_required
        r_missing = client.post("/auth/login", json={"email": "officer1@example.test", "password": "wrong"})
        assert r_missing.status_code == 403
        assert r_missing.json()["error"]["code"] == "gateway_required"

        r_bad = client.post(
            "/auth/login",
            headers={"X-Gateway-Key": "wrong-key", "X-Client-IP": "198.51.100.1"},
            json={"email": "officer1@example.test", "password": "wrong"},
        )
        assert r_bad.status_code == 403

        # Visitor A floods 3 bad logins on IP1 -> 4th hits 429; Visitor B on IP2 still gets 401 (independent bucket)
        gw_a = {"X-Gateway-Key": _TEST_GW_KEY, "X-Client-IP": "198.51.100.10"}
        gw_b = {"X-Gateway-Key": _TEST_GW_KEY, "X-Client-IP": "203.0.113.20"}
        for _ in range(3):
            assert client.post("/auth/login", headers=gw_a, json={"email": "ghost@example.test", "password": "bad"}).status_code == 401
        assert client.post("/auth/login", headers=gw_a, json={"email": "ghost@example.test", "password": "bad"}).status_code == 429
        assert client.post("/auth/login", headers=gw_b, json={"email": "ghost2@example.test", "password": "bad"}).status_code == 401
    finally:
        client.__exit__(None, None, None)


def test_daily_cap_cache_exemption_rollover_and_concurrency() -> None:
    now_holder = [datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc).timestamp()]
    client, repo = _build_day24_client(daily_score_limit=1, clock_fn=lambda: now_holder[0])
    try:
        tok = client.post("/auth/login", json={"email": "officer1@example.test", "password": "OffPass#123!"}).json()["access_token"]
        hdr = {"Authorization": f"Bearer {tok}"}

        def _make_ready_app(headers: dict[str, str] | None = None) -> str:
            h = headers or hdr
            r = client.post(
                "/applications",
                headers=h,
                json={
                    "full_name": "Nadia Tahir",
                    "employer_name": "Bluebell Demo",
                    "employment_years": 4.0,
                    "declared_monthly_income": 90000,
                    "requested_loan_amount": 500000,
                    "loan_term_months": 24,
                    "model_inputs": {"ext_source_1": 0.6},
                },
            )
            aid = r.json()["application_id"]
            # Minimal valid 1-page PDF bytes with demo marker via pypdf/reportlab
            from reportlab.pdfgen import canvas as rl_canvas

            buf = io.BytesIO()
            c = rl_canvas.Canvas(buf)
            c.drawString(50, 750, "Employee: Nadia Tahir Employer: Bluebell Demo Net Salary: 90000")
            c.drawString(50, 720, "Month: 2026-12 SYNTHETIC DOCUMENT - DEMO ONLY")
            c.save()
            assert client.post(
                f"/applications/{aid}/documents",
                headers=h,
                files={"file": ("slip.pdf", buf.getvalue(), "application/pdf")},
            ).status_code == 201
            return aid

        app1 = _make_ready_app()
        app2 = _make_ready_app()

        # First score succeeds (uses cap=1)
        assert client.post(f"/applications/{app1}/score", headers=hdr).status_code == 200
        # Cached re-score of app1 still succeeds (X-Cache: hit)
        r_hit = client.post(f"/applications/{app1}/score", headers=hdr)
        assert r_hit.status_code == 200
        assert r_hit.headers.get("x-cache") == "hit"

        # Second distinct app hits daily cap -> 429 daily_quota_reached, status stays document_uploaded
        r_cap = client.post(f"/applications/{app2}/score", headers=hdr)
        assert r_cap.status_code == 429
        assert r_cap.json()["error"]["code"] == "daily_quota_reached"
        assert repo.get_application(app2).status == "document_uploaded"

        # Only 1 daily_cap_hit audit event recorded on second cap hit
        assert client.post(f"/applications/{app2}/score", headers=hdr).status_code == 429
        cap_events = [e for e in repo.list_audit_events() if e.action == "daily_cap_hit"]
        assert len(cap_events) == 1

        # Next UTC day rolls over -> re-login (30 min JWT TTL) and app2 scores cleanly
        now_holder[0] = datetime(2026, 12, 23, 0, 5, tzinfo=timezone.utc).timestamp()
        tok2 = client.post("/auth/login", json={"email": "officer1@example.test", "password": "OffPass#123!"}).json()["access_token"]
        hdr2 = {"Authorization": f"Bearer {tok2}"}
        assert client.post(f"/applications/{app2}/score", headers=hdr2).status_code == 200

        # Concurrent claims against InMemoryRepository
        app3 = _make_ready_app(hdr2)
        app4 = _make_ready_app(hdr2)
        now_day3 = datetime(2026, 12, 24, 1, 0, tzinfo=timezone.utc)

        def _claim(aid: str) -> str:
            try:
                repo.claim_for_scoring(aid, now=now_day3, daily_limit=1)
                return "ok"
            except Exception as exc:
                return type(exc).__name__

        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(pool.map(_claim, [app3, app4]))
        assert sorted(outcomes) == ["DailyQuotaReachedError", "ok"]
    finally:
        client.__exit__(None, None, None)


def test_psi_math_hand_computed_and_drift_metrics_endpoints(caplog: pytest.LogCaptureFixture) -> None:
    # Hand-computed PSI: ref=[0.5, 0.5], cur=[0.8, 0.2] -> (0.3)*ln(1.6) + (-0.3)*ln(0.4)
    expected = (0.8 - 0.5) * math.log(0.8 / 0.5) + (0.2 - 0.5) * math.log(0.2 / 0.5)
    psi_val, _ = compute_psi([0.5, 0.5], [0.8, 0.2])
    assert psi_val == pytest.approx(expected, abs=1e-9)
    assert classify_psi(psi_val) == "alert"

    zero_psi, _ = compute_psi([0.25, 0.75], [0.25, 0.75])
    assert zero_psi == pytest.approx(0.0, abs=1e-12)
    assert classify_psi(zero_psi) == "ok"

    # Zero-count bin handled cleanly via epsilon
    eps_psi, _ = compute_psi([0.5, 0.5], [1.0, 0.0])
    assert math.isfinite(eps_psi) and eps_psi > 0.25

    ring = LatencyRingBuffer(max_entries=100)
    ring.record(route="/health", status=200, latency_ms=1.0, cold_start=True)
    for v in (10.0, 20.0, 30.0, 40.0):
        ring.record(route="/applications", status=200, latency_ms=v, cold_start=False)
    snap = ring.snapshot(uptime_seconds=5.0)
    assert snap["buffer_size"] == 4
    assert snap["routes"][0]["p50_ms"] == pytest.approx(25.0)

    ref = {
        "zone_mix": {"low": 0.5, "medium": 0.3, "high": 0.2},
        "score": {"edges": [0.0, 0.5, 1.0], "proportions": [0.5, 0.5, 0.0]},
        "features": {"EXT_SOURCE_1": {"edges": [0.0, 0.5, 1.0], "proportions": [0.5, 0.5, 0.0]}},
    }
    client, repo = _build_day24_client(drift_reference=ref, drift_min_samples=2)
    try:
        off_tok = client.post("/auth/login", json={"email": "officer1@example.test", "password": "OffPass#123!"}).json()["access_token"]
        adm_tok = client.post("/auth/login", json={"email": "admin1@example.test", "password": "AdmPass#123!"}).json()["access_token"]

        # Officer denied -> 403
        assert client.get("/admin/metrics", headers={"Authorization": f"Bearer {off_tok}"}).status_code == 403
        assert client.get("/admin/drift", headers={"Authorization": f"Bearer {off_tok}"}).status_code == 403

        # Insufficient data -> status insufficient_data
        d_insuff = client.get("/admin/drift", headers={"Authorization": f"Bearer {adm_tok}"})
        assert d_insuff.status_code == 200
        assert d_insuff.json()["status"] == "insufficient_data"

        # Add 2 privacy-safe observations (no names, no document text)
        for i, p in enumerate((0.1, 0.9)):
            repo.save_drift_observation(
                DriftObservationRecord(
                    observation_id=f"DRF-{i}",
                    application_id=f"APP-{i}",
                    score_result_id=f"SCR-{i}",
                    created_at="2026-12-22T00:00:00+00:00",
                    calibrated_probability=p,
                    zone="low" if p < 0.2 else "high",
                    inputs={"EXT_SOURCE_1": None if i == 1 else 0.25},
                )
            )
        d_ok = client.get("/admin/drift", headers={"Authorization": f"Bearer {adm_tok}"})
        assert d_ok.status_code == 200
        assert d_ok.json()["sample_size"] == 2
        assert d_ok.json()["features"][0]["missing_count"] == 1

        # Metrics excludes /health and logs use route_template (no raw IDs)
        with caplog.at_level(logging.INFO, logger=API_LOGGER_NAME):
            client.get("/applications/APP-99999999", headers={"Authorization": f"Bearer {off_tok}"})
        fmt = JsonLogFormatter()
        log_lines = [fmt.format(rec) for rec in caplog.records if rec.name == API_LOGGER_NAME]
        joined = "\n".join(log_lines)
        assert "APP-99999999" not in joined
        assert "/applications/{application_id}" in joined

        m = client.get("/admin/metrics", headers={"Authorization": f"Bearer {adm_tok}"}).json()
        assert all(r["route"] != "/health" for r in m["routes"])
    finally:
        client.__exit__(None, None, None)


def test_secret_scrubbing_and_deploy_configs_and_post_deploy_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_GATEWAY_KEY", "gw-secret-must-never-appear-123456")
    monkeypatch.setenv("ARTIFACTS_GITHUB_TOKEN", "ghp_secret_must_never_appear_123456")
    cleaned = scrub_sensitive_text("err gw-secret-must-never-appear-123456 ghp_secret_must_never_appear_123456")
    assert "gw-secret" not in cleaned
    assert "ghp_secret" not in cleaned

    # Static validation of render.yaml and web/vercel.json
    render_cfg = yaml.safe_load((PROJECT_ROOT / "render.yaml").read_text(encoding="utf-8"))
    svc = render_cfg["services"][0]
    assert svc["runtime"] == "docker"
    assert svc["region"] == "singapore"
    assert svc["plan"] == "free"
    env_map = {e["key"]: e for e in svc["envVars"]}
    for secret_key in ("DATABASE_URL", "GEMINI_API_KEY", "JWT_SECRET", "API_GATEWAY_KEY", "ARTIFACTS_GITHUB_TOKEN"):
        assert env_map[secret_key].get("sync") is False
        assert "value" not in env_map[secret_key]

    vercel_cfg = json.loads((PROJECT_ROOT / "web" / "vercel.json").read_text(encoding="utf-8"))
    assert vercel_cfg["regions"] == ["sin1"]
    assert vercel_cfg["functions"]["src/app/api/**/*.ts"]["maxDuration"] == 60

    # post_deploy_check pure helpers
    assert label_cold_start(11.5) == "cold"
    assert label_cold_start(2.0) == "warm"
    hdrs = httpx.Headers({
        "x-content-type-options": "nosniff",
        "x-frame-options": "DENY",
        "content-security-policy": "default-src 'self'; script-src 'self' 'nonce-abc'",
        "cache-control": "no-store",
    })
    assert check_security_headers(hdrs, require_csp=True, require_no_store=True) == []
    assert check_cookie_flags(["lendsense_session=abc; Path=/; HttpOnly; Secure; SameSite=Strict"]) == []
    md = format_summary_markdown([StepRecord("GET /health", 200, 12.3, "warm")], cold_label="warm")
    assert "| GET /health | 200 | 12.3 | warm |" in md

    # End-to-end post_deploy_check with MockTransport
    from scripts.post_deploy_check import run_post_deploy_check

    flood_calls = 0
    logged_in = False

    def mock_deploy_handler(req: httpx.Request) -> httpx.Response:
        nonlocal flood_calls, logged_in
        url = str(req.url)
        path = req.url.path
        if url.startswith("https://api.example.test"):
            if path == "/health":
                return httpx.Response(200, json={"status": "ok"})
            if path == "/applications":
                return httpx.Response(403, json={"error": {"code": "gateway_required"}})
            if path in ("/docs", "/openapi.json"):
                return httpx.Response(404)
        # Web URL handlers
        if path == "/login":
            return httpx.Response(
                200,
                text="<html></html>",
                headers={
                    "x-content-type-options": "nosniff",
                    "x-frame-options": "DENY",
                    "content-security-policy": "default-src 'self'; script-src 'self' 'nonce-xyz'",
                },
            )
        if path == "/api/auth/login":
            body = json.loads(req.content.decode("utf-8"))
            if body.get("email") == "flood_user@example.test":
                flood_calls += 1
                if flood_calls >= 6:
                    return httpx.Response(429, headers={"Retry-After": "60"})
                return httpx.Response(401, json={"error": {"code": "unauthorized"}})
            logged_in = True
            return httpx.Response(
                200,
                json={"officerId": "OFF-1", "role": "officer"},
                headers={"set-cookie": "lendsense_session=tok; Path=/; HttpOnly; Secure; SameSite=Strict"},
            )
        if path == "/api/auth/me":
            if not logged_in:
                return httpx.Response(401, json={"error": {"code": "unauthorized"}})
            return httpx.Response(
                200,
                json={"officer_id": "OFF-1", "role": "officer"},
                headers={"x-content-type-options": "nosniff", "x-frame-options": "DENY", "cache-control": "no-store"},
            )
        if path == "/api/bff/config":
            return httpx.Response(
                200,
                json={"deployment_mode": "demo", "samples_enabled": True},
            )
        if path == "/api/bff/applications" and req.method == "POST":
            return httpx.Response(201, json={"application_id": "APP-MOCK1"})
        if path == "/api/bff/applications/APP-MOCK1/documents":
            return httpx.Response(201, json={"document_id": "DOC-MOCK1"})
        if path == "/api/bff/applications/APP-MOCK1/score":
            return httpx.Response(202, json={"application_id": "APP-MOCK1", "status": "scoring"})
        if path == "/api/bff/applications/APP-MOCK1":
            return httpx.Response(200, json={"application_id": "APP-MOCK1", "status": "pending_review"})
        if path == "/api/bff/applications/APP-MOCK1/review":
            return httpx.Response(200, json={"application_id": "APP-MOCK1", "recommendation": "approve_eligible", "zone": "low"})
        if path == "/api/bff/applications/APP-MOCK1/audit":
            return httpx.Response(200, json={"application_id": "APP-MOCK1", "events": [{"seq": 1}]})
        if path == "/api/auth/logout":
            logged_in = False
            return httpx.Response(200, json={"logged_out": True})
        return httpx.Response(404)

    records = run_post_deploy_check(
        web_url="https://web.example.test",
        api_url="https://api.example.test",
        email="off1@example.test",
        password="test-password-only",
        flood_email="flood_user@example.test",
        decide=False,
        write_report=False,
        transport=httpx.MockTransport(mock_deploy_handler),
    )
    assert any(r.step == "Login flood check (6 attempts)" and r.status_code == 429 for r in records)
    assert any(r.step == "GET .../review" and r.status_code == 200 for r in records)
    assert any(r.step == "Web GET /api/bff/config" and r.status_code == 200 for r in records)

    # Production mode skips sample application flow while preserving gateway & auth checks
    def mock_prod_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/bff/config":
            return httpx.Response(
                200,
                json={"deployment_mode": "production", "samples_enabled": False},
            )
        return mock_deploy_handler(req)

    prod_records = run_post_deploy_check(
        web_url="https://web.example.test",
        api_url="https://api.example.test",
        email="off1@example.test",
        password="test-password-only",
        flood_email="flood_user@example.test",
        check_mode="production",
        decide=False,
        write_report=False,
        transport=httpx.MockTransport(mock_prod_handler),
    )
    assert any(r.step == "Sample flow" and "skipped in production mode" in r.note for r in prod_records)
    assert any(r.step == "API direct /applications (no gateway key)" and r.status_code == 403 for r in prod_records)
