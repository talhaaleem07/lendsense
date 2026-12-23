"""Live Day 20 end-to-end smoke runner (Postgres repo & checkpointer, JWT, rate limits, durability, tamper audit)."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any
import uuid

from dotenv import load_dotenv
import httpx
import jwt
import psutil
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from api.audit import verify_audit_chain
from api.config import PROJECT_ROOT
from api.db import create_app_pool
from api.manage import create_officer_account
from api.migrations_runner import drop_temp_schema, run_migrations
from api.repository import PostgresRepository
from api.security import JWT_AUDIENCE, JWT_ISSUER
from src.policy_store import load_database_url

DEFAULT_SMOKE_MD_PATH = PROJECT_ROOT / "reports" / "api_smoke_day20.md"
DEMO_APPS_PATH = PROJECT_ROOT / "demo" / "applications.json"
DEMO_SLIPS_DIR = PROJECT_ROOT / "demo" / "slips"


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _load_demo_payload(app_id: str) -> tuple[dict[str, Any], Path]:
    apps = json.loads(DEMO_APPS_PATH.read_text(encoding="utf-8"))
    match = next(a for a in apps if a["application_id"] == app_id)
    app_num = int(app_id.split("-")[1])
    slip_path = DEMO_SLIPS_DIR / f"slip_{app_num:03d}.pdf"
    payload = {
        "full_name": match["full_name"],
        "employer_name": match["employer_name"],
        "designation": match["designation"],
        "employment_years": match["employment_years"],
        "declared_monthly_income": match["declared_monthly_income"],
        "requested_loan_amount": match["requested_loan_amount"],
        "loan_term_months": match["loan_term_months"],
        "model_inputs": dict(match["model_inputs"]),
        "client_reference": f"SMOKE-{app_id}",
    }
    return payload, slip_path


def _make_non_demo_pdf_bytes() -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    c.drawString(72, 760, "Standard Payroll Statement")
    c.drawString(72, 740, "Employee Name: Unauthorized Example")
    c.drawString(72, 720, "Net Salary: PKR 95,000")
    c.showPage()
    c.save()
    return buf.getvalue()


def _record_step(
    transcript: list[dict[str, Any]],
    *,
    flow: str,
    step: str,
    method: str,
    path: str,
    resp: httpx.Response,
    latency_ms: float,
    note: str = "",
) -> None:
    transcript.append(
        {
            "flow": flow,
            "step": step,
            "method": method,
            "path": path,
            "status": resp.status_code,
            "request_id": resp.headers.get("x-request-id", "-"),
            "latency_ms": round(latency_ms, 1),
            "note": note,
        }
    )


def _sample_peak_rss_mb(proc_ps: psutil.Process, current_peak: float) -> float:
    try:
        children = proc_ps.children(recursive=True)
        targets = children if children else [proc_ps]
        rss_mb = sum(p.memory_info().rss for p in targets) / (1024.0 * 1024.0)
        return max(current_peak, rss_mb)
    except psutil.Error:
        return current_peak


def _terminate_process_tree(proc: subprocess.Popen[str], proc_ps: psutil.Process) -> None:
    try:
        procs = proc_ps.children(recursive=True) + [proc_ps]
    except psutil.Error:
        procs = []
    for p in procs:
        try:
            p.terminate()
        except psutil.Error:
            pass
    if procs:
        _gone, alive = psutil.wait_procs(procs, timeout=8.0)
        for p in alive:
            try:
                p.kill()
            except psutil.Error:
                pass
        if alive:
            psutil.wait_procs(alive, timeout=3.0)
    try:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=3)
    except Exception:
        pass


def _spawn_uvicorn(
    *,
    port: int,
    env: dict[str, str],
    log_path: Path,
) -> tuple[subprocess.Popen[str], psutil.Process, Any, float, float, httpx.Response]:
    fh = open(log_path, "w", encoding="utf-8")
    t_spawn = time.perf_counter()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "api.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--workers",
            "1",
            "--log-level",
            "warning",
        ],
        cwd=PROJECT_ROOT,
        env=env,
        stdout=fh,
        stderr=subprocess.STDOUT,
        text=True,
    )
    ps_proc = psutil.Process(proc.pid)
    base_url = f"http://127.0.0.1:{port}"
    deadline = time.perf_counter() + 45.0
    with httpx.Client(base_url=base_url, timeout=30.0) as client:
        while time.perf_counter() < deadline:
            if proc.poll() is not None:
                fh.flush()
                err_txt = log_path.read_text(encoding="utf-8")
                fh.close()
                raise RuntimeError(f"Uvicorn exited early ({proc.returncode}): {err_txt}")
            try:
                r = client.get("/health")
                if r.status_code == 200:
                    startup_s = round(time.perf_counter() - t_spawn, 3)
                    rss_mb = round(_sample_peak_rss_mb(ps_proc, 0.0), 1)
                    return proc, ps_proc, fh, startup_s, rss_mb, r
            except httpx.HTTPError:
                time.sleep(0.25)
    _terminate_process_tree(proc, ps_proc)
    fh.close()
    raise TimeoutError("Timed out waiting for /health readiness.")


def _login(
    client: httpx.Client,
    *,
    email: str,
    password: str,
) -> dict[str, str]:
    r = client.post("/auth/login", json={"email": email, "password": password})
    assert r.status_code == 200, f"Login failed for {email}: {r.status_code} {r.text}"
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def run_live_smoke(report_path: Path = DEFAULT_SMOKE_MD_PATH) -> dict[str, Any]:
    """Run Day 20 live smoke in temporary schema smoke_<uuid> (dropped at end)."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    db_url = load_database_url()
    smoke_schema = f"smoke_{uuid.uuid4().hex[:10]}"
    temp_jwt_secret = secrets.token_urlsafe(36)

    transcript: list[dict[str, Any]] = []
    flow_summaries: dict[str, Any] = {}
    passwords = {
        "officer1": f"{secrets.token_hex(3)}A!9x",
        "officer2": f"{secrets.token_hex(3)}A!9x",
        "senior1": f"{secrets.token_hex(3)}A!9x",
        "senior2": f"{secrets.token_hex(3)}A!9x",
        "admin1": f"{secrets.token_hex(3)}A!9x",
        "lock_user": f"{secrets.token_hex(3)}A!9x",
    }

    print(f"[smoke] Running migrations in temporary schema {smoke_schema}...", flush=True)
    run_migrations(db_url=db_url, schema=smoke_schema, setup_checkpointer=True)

    app_pool = create_app_pool(db_url=db_url, min_size=1, max_size=4)
    app_pool.open(wait=True, timeout=15.0)
    repo = PostgresRepository(pool=app_pool, schema=smoke_schema)

    try:
        # Seed temporary officers via api.manage helper
        create_officer_account(repo, email="officer1@example.test", full_name="Officer One", password=passwords["officer1"], role="officer", officer_id="OFF-SMK1")
        create_officer_account(repo, email="officer2@example.test", full_name="Officer Two", password=passwords["officer2"], role="officer", officer_id="OFF-SMK2")
        create_officer_account(repo, email="senior1@example.test", full_name="Senior One", password=passwords["senior1"], role="senior_officer", officer_id="SEN-SMK1")
        create_officer_account(repo, email="senior2@example.test", full_name="Senior Two", password=passwords["senior2"], role="senior_officer", officer_id="SEN-SMK2")
        create_officer_account(repo, email="admin1@example.test", full_name="Admin One", password=passwords["admin1"], role="admin", officer_id="ADM-SMK1")
        create_officer_account(repo, email="lock_user@example.test", full_name="Lock User", password=passwords["lock_user"], role="officer", officer_id="OFF-LOCK")

        with tempfile.TemporaryDirectory(prefix="lendsense_smoke_d20_", ignore_cleanup_errors=True) as tmpdir:
            tmp_path = Path(tmpdir)
            port1 = _find_free_port()
            env1 = os.environ.copy()
            env1.update(
                {
                    "DEMO_MODE": "true",
                    "ALLOW_DEGRADED": "0",
                    "DB_SCHEMA": smoke_schema,
                    "REPOSITORY_BACKEND": "postgres",
                    "CHECKPOINT_BACKEND": "postgres",
                    "DOCS_ENABLED": "false",
                    "JWT_SECRET": temp_jwt_secret,
                    "JWT_TTL_MINUTES": "30",
                    "TRUST_PROXY": "false",
                    "UPLOAD_DIR": str(tmp_path / "uploads_1"),
                    "AUDIT_DIR": str(tmp_path / "agent_runs_1"),
                    "MAX_CONCURRENT_SCORING": "2",
                    "SCORE_TIMEOUT_SECONDS": "120",
                    "RATE_LIMIT_LOGIN_PER_MIN": "5",
                    "RATE_LIMIT_SCORE_PER_MIN": "6",
                }
            )

            print(f"[smoke] Starting uvicorn instance #1 on 127.0.0.1:{port1}...", flush=True)
            proc1, ps1, fh1, startup1_s, rss1_mb, health_r = _spawn_uvicorn(
                port=port1, env=env1, log_path=tmp_path / "uvicorn1.log"
            )
            peak_rss_mb = rss1_mb
            health_data = health_r.json()
            _record_step(
                transcript,
                flow="System",
                step="health_check_boot1",
                method="GET",
                path="/health",
                resp=health_r,
                latency_ms=0.0,
                note=f"status={health_data['status']}, startup={startup1_s}s, rss={rss1_mb}MB",
            )

            try:
                with httpx.Client(base_url=f"http://127.0.0.1:{port1}", timeout=130.0) as client:
                    # Docs disabled check
                    r_docs = client.get("/docs")
                    _record_step(transcript, flow="Security", step="docs_disabled", method="GET", path="/docs", resp=r_docs, latency_ms=0.0)
                    assert r_docs.status_code == 404

                    # Auth refusal checks: no token, forged secret, alg=none, expired token
                    t0 = time.perf_counter()
                    r_notok = client.get("/applications")
                    _record_step(transcript, flow="AuthFailures", step="no_token", method="GET", path="/applications", resp=r_notok, latency_ms=(time.perf_counter() - t0) * 1000.0)
                    assert r_notok.status_code == 401

                    forged_tok = jwt.encode(
                        {
                            "sub": "OFF-SMK1",
                            "role": "officer",
                            "jti": "forged-1",
                            "iss": JWT_ISSUER,
                            "aud": JWT_AUDIENCE,
                            "iat": int(time.time()),
                            "exp": int(time.time()) + 600,
                        },
                        "wrong-secret-32-chars-minimum-1234",
                        algorithm="HS256",
                    )
                    t0 = time.perf_counter()
                    r_forged = client.get("/auth/me", headers={"Authorization": f"Bearer {forged_tok}"})
                    _record_step(transcript, flow="AuthFailures", step="forged_token", method="GET", path="/auth/me", resp=r_forged, latency_ms=(time.perf_counter() - t0) * 1000.0)
                    assert r_forged.status_code == 401

                    none_tok = jwt.encode(
                        {
                            "sub": "OFF-SMK1",
                            "role": "officer",
                            "jti": "none-1",
                            "iss": JWT_ISSUER,
                            "aud": JWT_AUDIENCE,
                            "iat": int(time.time()),
                            "exp": int(time.time()) + 600,
                        },
                        "",
                        algorithm="none",
                    )
                    t0 = time.perf_counter()
                    r_none = client.get("/auth/me", headers={"Authorization": f"Bearer {none_tok}"})
                    _record_step(transcript, flow="AuthFailures", step="alg_none_token", method="GET", path="/auth/me", resp=r_none, latency_ms=(time.perf_counter() - t0) * 1000.0)
                    assert r_none.status_code == 401

                    expired_tok = jwt.encode(
                        {
                            "sub": "OFF-SMK1",
                            "role": "officer",
                            "jti": "exp-1",
                            "iss": JWT_ISSUER,
                            "aud": JWT_AUDIENCE,
                            "iat": int(time.time()) - 120,
                            "exp": int(time.time()) - 60,
                        },
                        temp_jwt_secret,
                        algorithm="HS256",
                    )
                    t0 = time.perf_counter()
                    r_exp = client.get("/auth/me", headers={"Authorization": f"Bearer {expired_tok}"})
                    _record_step(transcript, flow="AuthFailures", step="expired_token", method="GET", path="/auth/me", resp=r_exp, latency_ms=(time.perf_counter() - t0) * 1000.0)
                    assert r_exp.status_code == 401

                    # Log in officers (5/5 per-IP login budget on boot #1)
                    hdr_off1 = _login(client, email="officer1@example.test", password=passwords["officer1"])
                    hdr_off2 = _login(client, email="officer2@example.test", password=passwords["officer2"])
                    hdr_sen1 = _login(client, email="senior1@example.test", password=passwords["senior1"])
                    hdr_sen2 = _login(client, email="senior2@example.test", password=passwords["senior2"])
                    hdr_adm1 = _login(client, email="admin1@example.test", password=passwords["admin1"])

                    # Role violation checks
                    t0 = time.perf_counter()
                    r_adm_deny = client.post("/applications", json=_load_demo_payload("APP-0036")[0], headers=hdr_adm1)
                    _record_step(transcript, flow="RBAC", step="admin_denied_create_app", method="POST", path="/applications", resp=r_adm_deny, latency_ms=(time.perf_counter() - t0) * 1000.0)
                    assert r_adm_deny.status_code == 403

                    t0 = time.perf_counter()
                    r_off_adm = client.get("/admin/audit/verify", headers=hdr_off1)
                    _record_step(transcript, flow="RBAC", step="officer_denied_admin_audit", method="GET", path="/admin/audit/verify", resp=r_off_adm, latency_ms=(time.perf_counter() - t0) * 1000.0)
                    assert r_off_adm.status_code == 403

                    # ---------------------------------------------------
                    # Flow 1: APP-0036 (clean -> officer1 approves)
                    # ---------------------------------------------------
                    payload_36, slip_36 = _load_demo_payload("APP-0036")
                    t0 = time.perf_counter()
                    r = client.post("/applications", json=payload_36, headers=hdr_off1)
                    _record_step(transcript, flow="APP-0036", step="create", method="POST", path="/applications", resp=r, latency_ms=(time.perf_counter() - t0) * 1000.0)
                    assert r.status_code == 201
                    id_36 = r.json()["application_id"]

                    t0 = time.perf_counter()
                    r = client.post(
                        f"/applications/{id_36}/documents",
                        files={"file": (slip_36.name, slip_36.read_bytes(), "application/pdf")},
                        headers=hdr_off1,
                    )
                    _record_step(transcript, flow="APP-0036", step="upload_slip", method="POST", path=f"/applications/{id_36}/documents", resp=r, latency_ms=(time.perf_counter() - t0) * 1000.0)
                    assert r.status_code == 201

                    t0 = time.perf_counter()
                    r = client.post(f"/applications/{id_36}/score", headers=hdr_off1)
                    lat = (time.perf_counter() - t0) * 1000.0
                    _record_step(
                        transcript,
                        flow="APP-0036",
                        step="score",
                        method="POST",
                        path=f"/applications/{id_36}/score",
                        resp=r,
                        latency_ms=lat,
                        note=(
                            f"rec={r.json().get('recommendation')}, risk={r.json().get('calibrated_risk_display')}"
                            if r.status_code == 200
                            else f"err={r.json().get('error', {}).get('code')}"
                        ),
                    )
                    assert r.status_code == 200, f"APP-0036 /score failed: {r.status_code} {r.text}"
                    score_36 = r.json()
                    peak_rss_mb = _sample_peak_rss_mb(ps1, peak_rss_mb)

                    t0 = time.perf_counter()
                    r = client.get(f"/applications/{id_36}/review", headers=hdr_off1)
                    _record_step(transcript, flow="APP-0036", step="review_packet", method="GET", path=f"/applications/{id_36}/review", resp=r, latency_ms=(time.perf_counter() - t0) * 1000.0)
                    assert r.status_code == 200

                    t0 = time.perf_counter()
                    r_bad = client.post(
                        f"/applications/{id_36}/decision",
                        json={"action": "decline", "reason": ""},
                        headers=hdr_off1,
                    )
                    _record_step(transcript, flow="APP-0036", step="refused_override_no_reason", method="POST", path=f"/applications/{id_36}/decision", resp=r_bad, latency_ms=(time.perf_counter() - t0) * 1000.0)
                    assert r_bad.status_code == 422

                    t0 = time.perf_counter()
                    r_dec = client.post(
                        f"/applications/{id_36}/decision",
                        json={"action": "approve", "reason": "Clean salary slip and low default risk."},
                        headers=hdr_off1,
                    )
                    lat = (time.perf_counter() - t0) * 1000.0
                    _record_step(transcript, flow="APP-0036", step="valid_approve", method="POST", path=f"/applications/{id_36}/decision", resp=r_dec, latency_ms=lat, note=f"audit={r_dec.json().get('audit_id')}" if r_dec.status_code == 200 else r_dec.text[:120])
                    assert r_dec.status_code == 200 and r_dec.json()["status"] == "decided", r_dec.text

                    t0 = time.perf_counter()
                    r_aud36 = client.get(f"/applications/{id_36}/audit", headers=hdr_off1)
                    _record_step(transcript, flow="APP-0036", step="get_app_audit", method="GET", path=f"/applications/{id_36}/audit", resp=r_aud36, latency_ms=(time.perf_counter() - t0) * 1000.0, note=f"events={len(r_aud36.json()['events'])}")
                    assert r_aud36.status_code == 200

                    flow_summaries["APP-0036"] = {
                        "api_id": id_36,
                        "calibrated_risk": score_36["calibrated_risk_display"],
                        "zone": score_36["zone"],
                        "recommendation": score_36["recommendation"],
                        "final_status": r_dec.json()["status"],
                        "audit_id": r_dec.json()["audit_id"],
                    }

                    # ---------------------------------------------------
                    # Flow 2 Part A: APP-0015 up to pending_review, then CRASH/KILL server!
                    # ---------------------------------------------------
                    payload_15, slip_15 = _load_demo_payload("APP-0015")
                    t0 = time.perf_counter()
                    r = client.post("/applications", json=payload_15, headers=hdr_off1)
                    _record_step(transcript, flow="APP-0015", step="create", method="POST", path="/applications", resp=r, latency_ms=(time.perf_counter() - t0) * 1000.0)
                    assert r.status_code == 201
                    id_15 = r.json()["application_id"]

                    t0 = time.perf_counter()
                    r = client.post(
                        f"/applications/{id_15}/documents",
                        files={"file": (slip_15.name, slip_15.read_bytes(), "application/pdf")},
                        headers=hdr_off1,
                    )
                    _record_step(transcript, flow="APP-0015", step="upload_slip", method="POST", path=f"/applications/{id_15}/documents", resp=r, latency_ms=(time.perf_counter() - t0) * 1000.0)
                    assert r.status_code == 201

                    t0 = time.perf_counter()
                    r = client.post(f"/applications/{id_15}/score", headers=hdr_off1)
                    lat = (time.perf_counter() - t0) * 1000.0
                    _record_step(transcript, flow="APP-0015", step="score_before_restart", method="POST", path=f"/applications/{id_15}/score", resp=r, latency_ms=lat, note=f"rec={r.json().get('recommendation')}, 2nd_rev={r.json().get('requires_second_review')}" if r.status_code == 200 else r.text[:120])
                    assert r.status_code == 200, r.text
                    score_15 = r.json()
                    peak_rss_mb = _sample_peak_rss_mb(ps1, peak_rss_mb)
            finally:
                print("[smoke] Killing uvicorn #1 mid-pending-review to test Postgres durability...", flush=True)
                _terminate_process_tree(proc1, ps1)
                fh1.close()

            # -----------------------------------------------------------
            # Restart uvicorn #2 on fresh port & empty local UPLOAD_DIR
            # -----------------------------------------------------------
            port2 = _find_free_port()
            env2 = dict(env1)
            env2["UPLOAD_DIR"] = str(tmp_path / "uploads_2_clean")
            env2["AUDIT_DIR"] = str(tmp_path / "agent_runs_2_clean")
            print(f"[smoke] Starting uvicorn instance #2 on 127.0.0.1:{port2}...", flush=True)
            proc2, ps2, fh2, startup2_s, rss2_mb, health_r2 = _spawn_uvicorn(
                port=port2, env=env2, log_path=tmp_path / "uvicorn2.log"
            )
            peak_rss_mb = max(peak_rss_mb, rss2_mb)
            _record_step(
                transcript,
                flow="Durability",
                step="restart_health_boot2",
                method="GET",
                path="/health",
                resp=health_r2,
                latency_ms=0.0,
                note=f"startup={startup2_s}s, rss={rss2_mb}MB",
            )

            try:
                with httpx.Client(base_url=f"http://127.0.0.1:{port2}", timeout=130.0) as client2:
                    # Previously signed tokens still work across restart (same JWT_SECRET, Postgres revoked_tokens)
                    t0 = time.perf_counter()
                    r_det_after = client2.get(f"/applications/{id_15}", headers=hdr_off1)
                    _record_step(transcript, flow="Durability", step="get_app_after_restart", method="GET", path=f"/applications/{id_15}", resp=r_det_after, latency_ms=(time.perf_counter() - t0) * 1000.0, note=f"status={r_det_after.json()['status']}")
                    assert r_det_after.status_code == 200
                    assert r_det_after.json()["status"] == "pending_review"
                    assert r_det_after.json()["latest_score"]["calibrated_probability"] == score_15["calibrated_probability"]

                    t0 = time.perf_counter()
                    r_rev_after = client2.get(f"/applications/{id_15}/review", headers=hdr_off1)
                    _record_step(transcript, flow="Durability", step="get_review_after_restart", method="GET", path=f"/applications/{id_15}/review", resp=r_rev_after, latency_ms=(time.perf_counter() - t0) * 1000.0, note=f"pending={r_rev_after.json()['pending_stage']}")
                    assert r_rev_after.status_code == 200
                    assert r_rev_after.json()["pending_stage"] == "human_approval"

                    # Refused bad decisions on APP-0015
                    t0 = time.perf_counter()
                    r_b1 = client2.post(
                        f"/applications/{id_15}/decision",
                        json={"action": "decline", "reason": ""},
                        headers=hdr_off1,
                    )
                    _record_step(transcript, flow="APP-0015", step="refused_override_no_reason", method="POST", path=f"/applications/{id_15}/decision", resp=r_b1, latency_ms=(time.perf_counter() - t0) * 1000.0)
                    assert r_b1.status_code == 422

                    t0 = time.perf_counter()
                    r_b2 = client2.post(
                        f"/applications/{id_15}/decision",
                        json={"action": "approve", "reason": "Looks fine."},
                        headers=hdr_sen1,
                    )
                    _record_step(transcript, flow="APP-0015", step="refused_quarantined_approve", method="POST", path=f"/applications/{id_15}/decision", resp=r_b2, latency_ms=(time.perf_counter() - t0) * 1000.0)
                    assert r_b2.status_code == 422

                    # First decision by senior1 -> awaiting_second_review (so we can also prove same-officer refusal!)
                    t0 = time.perf_counter()
                    r_d1 = client2.post(
                        f"/applications/{id_15}/decision",
                        json={"action": "request_documents", "reason": "Quarantined slip (R-4.8); request certified slip."},
                        headers=hdr_sen1,
                    )
                    _record_step(transcript, flow="APP-0015", step="first_decision_senior1", method="POST", path=f"/applications/{id_15}/decision", resp=r_d1, latency_ms=(time.perf_counter() - t0) * 1000.0, note=f"status={r_d1.json()['status']}")
                    assert r_d1.status_code == 200 and r_d1.json()["status"] == "awaiting_second_review"

                    # Wrong role on 2nd review: officer2 -> 403
                    t0 = time.perf_counter()
                    r_wrong_role = client2.post(
                        f"/applications/{id_15}/decision",
                        json={"action": "request_documents", "reason": "Officer2 attempt."},
                        headers=hdr_off2,
                    )
                    _record_step(transcript, flow="APP-0015", step="refused_wrong_role_second_review", method="POST", path=f"/applications/{id_15}/decision", resp=r_wrong_role, latency_ms=(time.perf_counter() - t0) * 1000.0)
                    assert r_wrong_role.status_code == 403

                    # Same authenticated officer twice: senior1 -> 422 decision_refused
                    t0 = time.perf_counter()
                    r_same_off = client2.post(
                        f"/applications/{id_15}/decision",
                        json={"action": "request_documents", "reason": "Same officer attempt."},
                        headers=hdr_sen1,
                    )
                    _record_step(transcript, flow="APP-0015", step="refused_same_officer_twice", method="POST", path=f"/applications/{id_15}/decision", resp=r_same_off, latency_ms=(time.perf_counter() - t0) * 1000.0)
                    assert r_same_off.status_code == 422

                    # Different senior officer (senior2) completes 2nd decision -> documents_requested
                    t0 = time.perf_counter()
                    r_d2 = client2.post(
                        f"/applications/{id_15}/decision",
                        json={"action": "request_documents", "reason": "Senior2 concurs with R-4.8/R-8.3 quarantine."},
                        headers=hdr_sen2,
                    )
                    _record_step(transcript, flow="APP-0015", step="second_decision_senior2", method="POST", path=f"/applications/{id_15}/decision", resp=r_d2, latency_ms=(time.perf_counter() - t0) * 1000.0, note=f"status={r_d2.json()['status']}, audit={r_d2.json()['audit_id']}")
                    assert r_d2.status_code == 200 and r_d2.json()["status"] == "documents_requested"

                    flow_summaries["APP-0015"] = {
                        "api_id": id_15,
                        "calibrated_risk": score_15["calibrated_risk_display"],
                        "zone": score_15["zone"],
                        "recommendation": score_15["recommendation"],
                        "final_status": r_d2.json()["status"],
                        "audit_id": r_d2.json()["audit_id"],
                    }

                    # Non-demo upload check + /score per-officer rate limit check
                    r_tmp = client2.post("/applications", json=payload_36, headers=hdr_off2)
                    id_tmp = r_tmp.json()["application_id"]

                    t0 = time.perf_counter()
                    r_nomark = client2.post(
                        f"/applications/{id_tmp}/documents",
                        files={"file": ("no_marker.pdf", _make_non_demo_pdf_bytes(), "application/pdf")},
                        headers=hdr_off2,
                    )
                    _record_step(transcript, flow="FailureModes", step="missing_demo_marker", method="POST", path=f"/applications/{id_tmp}/documents", resp=r_nomark, latency_ms=(time.perf_counter() - t0) * 1000.0)
                    assert r_nomark.status_code == 422

                    assert client2.post(
                        f"/applications/{id_tmp}/documents",
                        files={"file": (slip_36.name, slip_36.read_bytes(), "application/pdf")},
                        headers=hdr_off2,
                    ).status_code == 201

                    # Trigger /score per-officer limit (6/min -> 7th returns 429)
                    for i in range(6):
                        rs = client2.post(f"/applications/{id_tmp}/score", headers=hdr_off2)
                        assert rs.status_code == 200, f"Score #{i+1} unexpectedly failed: {rs.text}"
                    t0 = time.perf_counter()
                    r_score_429 = client2.post(f"/applications/{id_tmp}/score", headers=hdr_off2)
                    _record_step(transcript, flow="RateLimits", step="score_per_officer_flood_429", method="POST", path=f"/applications/{id_tmp}/score", resp=r_score_429, latency_ms=(time.perf_counter() - t0) * 1000.0, note=f"Retry-After={r_score_429.headers.get('retry-after')}")
                    assert r_score_429.status_code == 429 and int(r_score_429.headers["retry-after"]) >= 1

                    # Revoked token after logout (performed after officer2 completes its work)
                    t0 = time.perf_counter()
                    r_logout = client2.post("/auth/logout", headers=hdr_off2)
                    _record_step(transcript, flow="AuthFailures", step="logout_revoke", method="POST", path="/auth/logout", resp=r_logout, latency_ms=(time.perf_counter() - t0) * 1000.0)
                    assert r_logout.status_code == 200
                    t0 = time.perf_counter()
                    r_revoked = client2.get("/auth/me", headers=hdr_off2)
                    _record_step(transcript, flow="AuthFailures", step="revoked_token_rejected", method="GET", path="/auth/me", resp=r_revoked, latency_ms=(time.perf_counter() - t0) * 1000.0)
                    assert r_revoked.status_code == 401

                    # Trigger 5 failed logins (401 x5 -> sets Postgres locked_until) then 6th triggers IP login flood (429)
                    for idx in range(5):
                        t0 = time.perf_counter()
                        r_wrong = client2.post(
                            "/auth/login",
                            json={"email": "lock_user@example.test", "password": "DefinitelyWrongPassword!"},
                        )
                        if idx == 0:
                            _record_step(transcript, flow="AuthFailures", step="wrong_password", method="POST", path="/auth/login", resp=r_wrong, latency_ms=(time.perf_counter() - t0) * 1000.0)
                        assert r_wrong.status_code == 401
                    t0 = time.perf_counter()
                    r_login_429 = client2.post(
                        "/auth/login",
                        json={"email": "lock_user@example.test", "password": "DefinitelyWrongPassword!"},
                    )
                    _record_step(transcript, flow="RateLimits", step="login_flood_429", method="POST", path="/auth/login", resp=r_login_429, latency_ms=(time.perf_counter() - t0) * 1000.0, note=f"Retry-After={r_login_429.headers.get('retry-after')}")
                    assert r_login_429.status_code == 429 and int(r_login_429.headers["retry-after"]) >= 1
                    locked_rec = repo.get_officer_by_email("lock_user@example.test")
                    assert locked_rec is not None and locked_rec.locked_until is not None

                    # Admin verify-audit (must be valid=True)
                    t0 = time.perf_counter()
                    r_ver1 = client2.get("/admin/audit/verify", headers=hdr_adm1)
                    _record_step(transcript, flow="Audit", step="verify_audit_clean", method="GET", path="/admin/audit/verify", resp=r_ver1, latency_ms=(time.perf_counter() - t0) * 1000.0, note=r_ver1.json()["message"])
                    assert r_ver1.status_code == 200 and r_ver1.json()["valid"] is True

                    # Tamper row seq=2 in temp schema and confirm verify-audit pinpoints seq=2
                    with app_pool.connection() as conn:
                        with conn.transaction():
                            conn.execute(f"ALTER TABLE {smoke_schema}.audit_log DISABLE TRIGGER ALL")
                            conn.execute(
                                f"UPDATE {smoke_schema}.audit_log SET payload = '{{\"tampered\": true}}'::jsonb WHERE seq = 2"
                            )
                            conn.execute(f"ALTER TABLE {smoke_schema}.audit_log ENABLE TRIGGER ALL")

                    t0 = time.perf_counter()
                    r_ver2 = client2.get("/admin/audit/verify", headers=hdr_adm1)
                    _record_step(transcript, flow="Audit", step="verify_audit_tampered", method="GET", path="/admin/audit/verify", resp=r_ver2, latency_ms=(time.perf_counter() - t0) * 1000.0, note=f"valid={r_ver2.json()['valid']}, broken_seq={r_ver2.json()['broken_seq']}")
                    assert r_ver2.status_code == 200
                    assert r_ver2.json()["valid"] is False and r_ver2.json()["broken_seq"] == 2
                    cli_ok, cli_broken, cli_msg = verify_audit_chain(repo.list_audit_events())
                    assert cli_ok is False and cli_broken == 2

                    peak_rss_mb = _sample_peak_rss_mb(ps2, peak_rss_mb)
            finally:
                _terminate_process_tree(proc2, ps2)
                fh2.close()

            # Boot #3 (fresh in-memory IP rate limit window) confirms Postgres account lockout blocks even valid password
            port3 = _find_free_port()
            env3 = dict(env1)
            env3["UPLOAD_DIR"] = str(tmp_path / "uploads_3_clean")
            env3["AUDIT_DIR"] = str(tmp_path / "agent_runs_3_clean")
            print(f"[smoke] Starting uvicorn instance #3 on 127.0.0.1:{port3} to verify DB lockout...", flush=True)
            proc3, ps3, fh3, _startup3_s, rss3_mb, _health_r3 = _spawn_uvicorn(
                port=port3, env=env3, log_path=tmp_path / "uvicorn3.log"
            )
            peak_rss_mb = max(peak_rss_mb, rss3_mb)
            try:
                with httpx.Client(base_url=f"http://127.0.0.1:{port3}", timeout=30.0) as client3:
                    t0 = time.perf_counter()
                    r_locked_valid = client3.post(
                        "/auth/login",
                        json={"email": "lock_user@example.test", "password": passwords["lock_user"]},
                    )
                    _record_step(transcript, flow="AuthFailures", step="db_lockout_blocks_valid_password", method="POST", path="/auth/login", resp=r_locked_valid, latency_ms=(time.perf_counter() - t0) * 1000.0, note=f"Retry-After={r_locked_valid.headers.get('retry-after')}")
                    assert r_locked_valid.status_code == 429 and int(r_locked_valid.headers["retry-after"]) >= 60
                    lock_events = [e for e in repo.list_audit_events() if e.action == "login_blocked_locked"]
                    assert len(lock_events) >= 1
            finally:
                _terminate_process_tree(proc3, ps3)
                fh3.close()
    finally:
        app_pool.close()
        drop_temp_schema(smoke_schema, db_url=db_url)

    peak_rss_mb = round(peak_rss_mb, 1)
    rss_flag = "PASS (< 400 MB target; < 512 MB Render limit)" if peak_rss_mb < 400.0 else (
        "WARN (>= 400 MB target; < 512 MB limit)" if peak_rss_mb < 512.0 else "FAIL (>= 512 MB Render limit)"
    )

    lines = [
        "# LendSense Day 20 Live API Smoke Report",
        "",
        f"- **Temp Schema Used (dropped after run):** `{smoke_schema}` (`REPOSITORY_BACKEND=postgres`, `CHECKPOINT_BACKEND=postgres`, `DOCS_ENABLED=false`)",
        f"- **Startup Time (boot #1 -> `/health` 200):** `{startup1_s} s` (`{rss1_mb} MB` RSS); **Boot #2 (crash-restart):** `{startup2_s} s` (`{rss2_mb} MB` RSS)",
        f"- **Peak API RSS:** **`{peak_rss_mb} MB`** ({rss_flag})",
        f"- **Audit Tamper Detection:** clean chain `{r_ver1.json()['message']}` -> tampered `seq=2` detected (`broken_seq={cli_broken}`, `{cli_msg}`)",
        "",
        "## Demo Flow Outcomes",
        "",
        "| Demo App | API ID | Calibrated Risk (Zone) | Recommendation | Final Status | Audit ID |",
        "|---|---|---|---|---|---|",
    ]
    for demo_id, summary in flow_summaries.items():
        lines.append(
            f"| {demo_id} | `{summary['api_id']}` | {summary['calibrated_risk']} ({summary['zone']}) | "
            f"`{summary['recommendation']}` | `{summary['final_status']}` | `{summary['audit_id']}` |"
        )

    lines.extend(
        [
            "",
            "## HTTP Request Transcript",
            "",
            "| Flow | Step | Method | Path | Status | Request ID | Latency (ms) | Notes |",
            "|---|---|---|---|---:|---|---:|---|",
        ]
    )
    for item in transcript:
        lines.append(
            f"| {item['flow']} | `{item['step']}` | `{item['method']}` | `{item['path']}` | "
            f"`{item['status']}` | `{item['request_id']}` | `{item['latency_ms']}` | {item['note'] or '-'} |"
        )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "startup1_s": startup1_s,
        "startup2_s": startup2_s,
        "peak_rss_mb": peak_rss_mb,
        "rss_flag": rss_flag,
        "flow_summaries": flow_summaries,
        "tamper_broken_seq": cli_broken,
        "report_path": str(report_path),
    }


def main() -> int:
    summary = run_live_smoke()
    print(
        f"Boot1={summary['startup1_s']}s | Boot2={summary['startup2_s']}s | "
        f"Peak RSS={summary['peak_rss_mb']} MB ({summary['rss_flag']}) | "
        f"Tamper broken_seq={summary['tamper_broken_seq']}"
    )
    print(f"Day 20 smoke report written to {summary['report_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
