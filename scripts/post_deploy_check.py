"""Post-deployment end-to-end verification script for LendSense (Day 24).

Reads target URLs and credentials strictly from environment variables (never prints them):
  - WEB_URL (required): Deployed Vercel web URL (e.g. https://lendsense-demo.vercel.app)
  - API_URL (optional): Direct Render API URL (to verify /health and 403 gateway_required)
  - CHECK_EMAIL / CHECK_PASSWORD (required): Valid test officer credentials
  - FLOOD_EMAIL (optional): Throwaway email for 429 flood check
  - CHECK_MODE (optional): "demo" (default) or "production" (skips sample application flow)

Usage:
  python scripts/post_deploy_check.py [--decide] [--write-report]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from http.cookies import SimpleCookie
import json
import os
from pathlib import Path
import time
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_PATH = REPO_ROOT / "web" / "public" / "demo" / "samples.json"
SLIPS_DIR = REPO_ROOT / "web" / "public" / "demo" / "slips"
REPORT_PATH = REPO_ROOT / "reports" / "post_deploy_check.md"


@dataclass(frozen=True)
class StepRecord:
    step: str
    status_code: int
    latency_ms: float
    note: str


def label_cold_start(latency_seconds: float) -> str:
    return "cold" if latency_seconds > 10.0 else "warm"


def check_security_headers(headers: httpx.Headers, *, require_csp: bool = True, require_no_store: bool = False) -> list[str]:
    problems: list[str] = []
    if (headers.get("x-content-type-options") or "").lower() != "nosniff":
        problems.append("missing X-Content-Type-Options: nosniff")
    if (headers.get("x-frame-options") or "").upper() != "DENY":
        problems.append("missing X-Frame-Options: DENY")
    if require_csp:
        csp = headers.get("content-security-policy") or ""
        if "nonce-" not in csp:
            problems.append("missing CSP nonce")
    if require_no_store and "no-store" not in (headers.get("cache-control") or "").lower():
        problems.append("missing Cache-Control: no-store")
    return problems


def check_cookie_flags(set_cookie_headers: list[str], cookie_name: str = "lendsense_session") -> list[str]:
    problems: list[str] = []
    matched = [h for h in set_cookie_headers if f"{cookie_name}=" in h]
    if not matched:
        return [f"cookie {cookie_name} not set"]
    raw = matched[-1]
    cookie = SimpleCookie()
    cookie.load(raw)
    morsel = cookie.get(cookie_name)
    if morsel is None:
        return [f"cookie {cookie_name} failed to parse"]
    if not morsel["httponly"]:
        problems.append("cookie missing HttpOnly")
    if str(morsel["samesite"]).lower() != "strict":
        problems.append(f"cookie SameSite={morsel['samesite']!r} != Strict")
    if not morsel["secure"]:
        problems.append("cookie missing Secure flag")
    return problems


def format_summary_markdown(records: list[StepRecord], *, cold_label: str) -> str:
    lines = [
        "# LendSense Post-Deploy Verification Report",
        "",
        f"- **Initial /health warmth classification:** `{cold_label}`",
        "",
        "| Step | HTTP Status | Latency (ms) | Note |",
        "|---|---:|---:|---|",
    ]
    for r in records:
        lines.append(f"| {r.step} | {r.status_code} | {r.latency_ms:.1f} | {r.note} |")
    lines.append("")
    return "\n".join(lines)


def run_post_deploy_check(
    *,
    web_url: str,
    api_url: str | None,
    email: str,
    password: str,
    flood_email: str = "flood_check_nonexistent@example.test",
    check_mode: str = "demo",
    decide: bool = False,
    write_report: bool = False,
    transport: httpx.BaseTransport | None = None,
) -> list[StepRecord]:
    web_base = web_url.rstrip("/")
    api_base = api_url.rstrip("/") if api_url else None
    csrf = {
        "Origin": web_base,
        "Sec-Fetch-Site": "same-origin",
        "X-Requested-With": "lendsense-web",
    }
    records: list[StepRecord] = []
    cold_label = "unknown"

    client_kwargs: dict[str, Any] = {"timeout": 60.0, "follow_redirects": False}
    if transport is not None:
        client_kwargs["transport"] = transport

    with httpx.Client(**client_kwargs) as client:
        if api_base:
            t0 = time.perf_counter()
            r_health = client.get(f"{api_base}/health")
            lat_s = time.perf_counter() - t0
            cold_label = label_cold_start(lat_s)
            assert r_health.status_code == 200, f"API /health -> {r_health.status_code}"
            hjson = r_health.json()
            records.append(StepRecord("API GET /health", r_health.status_code, lat_s * 1000.0, f"{cold_label}, status={hjson.get('status')}"))

            r_direct = client.get(f"{api_base}/applications")
            assert r_direct.status_code == 403, f"Direct API without gateway key -> {r_direct.status_code}"
            assert r_direct.json().get("error", {}).get("code") == "gateway_required", (
                f"Expected gateway_required code, got {r_direct.text[:200]}"
            )
            records.append(StepRecord("API direct /applications (no gateway key)", r_direct.status_code, 0.0, "gateway_required enforced"))

            for doc_path in ("/docs", "/openapi.json"):
                r_doc = client.get(f"{api_base}{doc_path}")
                assert r_doc.status_code in (403, 404), f"API {doc_path} -> {r_doc.status_code}"
            records.append(StepRecord("API /docs & /openapi.json disabled", 403, 0.0, "not served publicly"))

        t0 = time.perf_counter()
        r_login_page = client.get(f"{web_base}/login")
        hdr_probs = check_security_headers(r_login_page.headers, require_csp=True, require_no_store=False)
        assert not hdr_probs, f"Security header issues on /login: {hdr_probs}"
        records.append(StepRecord("Web GET /login", r_login_page.status_code, (time.perf_counter() - t0) * 1000.0, "CSP nonce + headers OK"))

        t0 = time.perf_counter()
        r_login = client.post(
            f"{web_base}/api/auth/login",
            headers=csrf,
            json={"email": email, "password": password},
        )
        assert r_login.status_code == 200, f"Login failed -> {r_login.status_code}"
        login_json = r_login.json()
        assert "token" not in login_json and "access_token" not in login_json
        if web_base.startswith("https://"):
            cprobs = check_cookie_flags(r_login.headers.get_list("set-cookie"))
            assert not cprobs, f"Cookie flag issues: {cprobs}"
        records.append(StepRecord("Web POST /api/auth/login", r_login.status_code, (time.perf_counter() - t0) * 1000.0, f"role={login_json.get('role')}"))

        t0 = time.perf_counter()
        r_me = client.get(f"{web_base}/api/auth/me")
        assert r_me.status_code == 200
        assert not check_security_headers(r_me.headers, require_csp=False, require_no_store=True)
        records.append(StepRecord("Web GET /api/auth/me", r_me.status_code, (time.perf_counter() - t0) * 1000.0, "no-store OK"))

        t0 = time.perf_counter()
        r_cfg = client.get(f"{web_base}/api/bff/config")
        assert r_cfg.status_code == 200, f"GET /api/bff/config -> {r_cfg.status_code}"
        cfg_json = r_cfg.json()
        assert cfg_json.get("deployment_mode") in ("demo", "production")
        if check_mode == "production":
            assert cfg_json.get("samples_enabled") is False, "production mode must disable samples"
        records.append(
            StepRecord(
                "Web GET /api/bff/config",
                r_cfg.status_code,
                (time.perf_counter() - t0) * 1000.0,
                f"mode={cfg_json.get('deployment_mode')}, samples={cfg_json.get('samples_enabled')}",
            )
        )

        if check_mode == "production":
            records.append(StepRecord("Sample flow", 200, 0.0, "skipped in production mode"))
        else:
            samples = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))
            clean = next(s for s in samples if s["sample_id"] == "APP-0036")
            t0 = time.perf_counter()
            r_create = client.post(f"{web_base}/api/bff/applications", headers=csrf, json=clean["form"])
            assert r_create.status_code == 201, f"Create failed -> {r_create.status_code}"
            app_id = r_create.json()["application_id"]
            records.append(StepRecord("POST /api/bff/applications", r_create.status_code, (time.perf_counter() - t0) * 1000.0, app_id))

            slip_bytes = (SLIPS_DIR / clean["slip_filename"]).read_bytes()
            t0 = time.perf_counter()
            r_up = client.post(
                f"{web_base}/api/bff/applications/{app_id}/documents",
                headers=csrf,
                files={"file": (clean["slip_filename"], slip_bytes, "application/pdf")},
            )
            assert r_up.status_code == 201, f"Upload failed -> {r_up.status_code}"
            records.append(StepRecord("POST .../documents", r_up.status_code, (time.perf_counter() - t0) * 1000.0, "v1 uploaded"))

            t0 = time.perf_counter()
            r_score = client.post(f"{web_base}/api/bff/applications/{app_id}/score?wait=false", headers=csrf)
            assert r_score.status_code in (200, 202), f"Score failed -> {r_score.status_code}"
            records.append(StepRecord("POST .../score?wait=false", r_score.status_code, (time.perf_counter() - t0) * 1000.0, "queued"))

            deadline = time.monotonic() + 180.0
            poll_num = 0
            while time.monotonic() < deadline:
                poll_num += 1
                tp = time.perf_counter()
                r_poll = client.get(f"{web_base}/api/bff/applications/{app_id}")
                poll_ms = (time.perf_counter() - tp) * 1000.0
                if r_poll.status_code == 503:
                    time.sleep(2.0)
                    continue
                assert r_poll.status_code == 200
                st = r_poll.json()["status"]
                records.append(StepRecord(f"Poll #{poll_num}", 200, poll_ms, f"status={st}"))
                if st == "pending_review":
                    break
                time.sleep(2.0)
            else:
                raise TimeoutError("Scoring poll timed out after 180 s")

            t0 = time.perf_counter()
            r_rev = client.get(f"{web_base}/api/bff/applications/{app_id}/review")
            assert r_rev.status_code == 200
            rev_json = r_rev.json()
            records.append(StepRecord("GET .../review", r_rev.status_code, (time.perf_counter() - t0) * 1000.0, f"risk={rev_json.get('calibrated_risk_display')}"))

            if decide:
                t0 = time.perf_counter()
                r_dec = client.post(
                    f"{web_base}/api/bff/applications/{app_id}/decision",
                    headers=csrf,
                    json={"action": "approve", "reason": "Post-deploy smoke check approval."},
                )
                records.append(StepRecord("POST .../decision", r_dec.status_code, (time.perf_counter() - t0) * 1000.0, f"decided={r_dec.status_code == 200}"))

        r_out = client.post(f"{web_base}/api/auth/logout", headers=csrf)
        assert r_out.status_code == 200
        r_after = client.get(f"{web_base}/api/auth/me")
        assert r_after.status_code == 401
        records.append(StepRecord("POST /api/auth/logout + replay", r_after.status_code, 0.0, "cookie invalidated (401)"))

    # Separate clean client for throwaway login-flood 429 check
    with httpx.Client(**client_kwargs) as flood_client:
        flood_status = 0
        for _ in range(6):
            rf = flood_client.post(
                f"{web_base}/api/auth/login",
                headers=csrf,
                json={"email": flood_email, "password": "wrong-password-for-flood-check"},
            )
            flood_status = rf.status_code
            if flood_status == 429:
                break
        records.append(StepRecord("Login flood check (6 attempts)", flood_status, 0.0, "429 rate-limited" if flood_status == 429 else "did not hit 429"))

    summary = format_summary_markdown(records, cold_label=cold_label)
    print(summary)
    if write_report:
        REPORT_PATH.write_text(summary, encoding="utf-8")
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run LendSense post-deploy verification.")
    parser.add_argument("--decide", action="store_true", help="Also submit an approve decision on the clean sample.")
    parser.add_argument("--write-report", action="store_true", help="Write summary table to reports/post_deploy_check.md.")
    args = parser.parse_args(argv)

    web_url = os.getenv("WEB_URL", "").strip()
    api_url = os.getenv("API_URL", "").strip() or None
    email = os.getenv("CHECK_EMAIL", "").strip()
    password = os.getenv("CHECK_PASSWORD", "")
    if not web_url or not email or not password:
        raise SystemExit("WEB_URL, CHECK_EMAIL, and CHECK_PASSWORD environment variables are required.")

    check_mode = (os.getenv("CHECK_MODE", "demo").strip().lower() or "demo")
    if check_mode not in ("demo", "production"):
        raise SystemExit("CHECK_MODE must be 'demo' or 'production'.")

    run_post_deploy_check(
        web_url=web_url,
        api_url=api_url,
        email=email,
        password=password,
        flood_email=os.getenv("FLOOD_EMAIL", "flood_check_nonexistent@example.test"),
        check_mode=check_mode,
        decide=bool(args.decide),
        write_report=bool(args.write_report),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
