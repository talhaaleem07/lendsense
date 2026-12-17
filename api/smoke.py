"""Live end-to-end smoke runner for the LendSense Day 19 FastAPI service."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

from dotenv import load_dotenv
import httpx
import psutil
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from api.config import PROJECT_ROOT
from api.db import create_neon_pool, PooledPolicyStore
from src.policy_store import FakeEmbeddingClient, PostgresPolicyStore

DEFAULT_SMOKE_MD_PATH = PROJECT_ROOT / "reports" / "api_smoke.md"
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
    entry = {
        "flow": flow,
        "step": step,
        "method": method,
        "path": path,
        "status": resp.status_code,
        "request_id": resp.headers.get("x-request-id", "-"),
        "latency_ms": round(latency_ms, 1),
        "x_cache": resp.headers.get("x-cache"),
        "note": note,
    }
    transcript.append(entry)


def _measure_neon_pool_vs_fresh(n_runs: int = 5) -> dict[str, Any]:
    """Compare Neon policy lookup median latency: fresh connection vs ConnectionPool reuse."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    if not os.getenv("DATABASE_URL", "").strip():
        return {"skipped": True, "reason": "DATABASE_URL not set"}

    vec = FakeEmbeddingClient(output_dim=768).embed_query("stale salary slip freshness rule")
    fresh_store = PostgresPolicyStore()
    fresh_times: list[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fresh_store.search(vec, k=3)
        fresh_times.append((time.perf_counter() - t0) * 1000.0)

    pool = create_neon_pool(min_size=1, max_size=4)
    pool.open(wait=True, timeout=15.0)
    pooled_times: list[float] = []
    try:
        pooled_store = PooledPolicyStore(pool=pool)
        # Warm 1 call, then measure n_runs reused pooled queries
        pooled_store.search(vec, k=3)
        for _ in range(n_runs):
            t0 = time.perf_counter()
            pooled_store.search(vec, k=3)
            pooled_times.append((time.perf_counter() - t0) * 1000.0)
    finally:
        pool.close()

    return {
        "skipped": False,
        "runs": n_runs,
        "fresh_conn_median_ms": round(statistics.median(fresh_times), 1),
        "pooled_conn_median_ms": round(statistics.median(pooled_times), 1),
        "fresh_ms": [round(x, 1) for x in fresh_times],
        "pooled_ms": [round(x, 1) for x in pooled_times],
    }


def _sample_peak_rss_mb(proc_ps: psutil.Process, current_peak: float) -> float:
    """Measure peak RSS (MB) of the uvicorn server process (handling Windows venv launcher child)."""
    try:
        children = proc_ps.children(recursive=True)
        targets = children if children else [proc_ps]
        rss_bytes = sum(p.memory_info().rss for p in targets)
        rss_mb = rss_bytes / (1024.0 * 1024.0)
        return max(current_peak, rss_mb)
    except psutil.Error:
        return current_peak


def _terminate_process_tree(proc: subprocess.Popen[str], proc_ps: psutil.Process) -> None:
    """Gracefully terminate uvicorn child process(es) and launcher so DB files are released."""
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


def run_live_smoke(report_path: Path = DEFAULT_SMOKE_MD_PATH) -> dict[str, Any]:
    """Start uvicorn on a free localhost port, run both demo flows + failure checks, and write report."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    print("[smoke] Measuring Neon fresh connection vs psycopg_pool latency...", flush=True)
    neon_bench = _measure_neon_pool_vs_fresh(n_runs=5)
    print(f"[smoke] Neon benchmark result: {neon_bench}", flush=True)

    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    transcript: list[dict[str, Any]] = []
    flow_summaries: dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="lendsense_smoke_", ignore_cleanup_errors=True) as tmpdir:
        tmp_path = Path(tmpdir)
        env = os.environ.copy()
        env.update(
            {
                "DEMO_MODE": "true",
                "ALLOW_DEGRADED": "0",
                "CHECKPOINT_BACKEND": "sqlite",
                "UPLOAD_DIR": str(tmp_path / "uploads"),
                "API_DB_PATH": str(tmp_path / "api.sqlite"),
                "CHECKPOINT_DB_PATH": str(tmp_path / "checkpoints.sqlite"),
                "AUDIT_DIR": str(tmp_path / "agent_runs"),
                "MAX_CONCURRENT_SCORING": "2",
                "SCORE_TIMEOUT_SECONDS": "120",
            }
        )

        uvicorn_log_path = tmp_path / "uvicorn.log"
        uvicorn_log_fh = open(uvicorn_log_path, "w", encoding="utf-8")
        print(f"[smoke] Starting uvicorn on 127.0.0.1:{port}...", flush=True)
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
            stdout=uvicorn_log_fh,
            stderr=subprocess.STDOUT,
            text=True,
        )
        ps_proc = psutil.Process(proc.pid)
        peak_rss_mb = 0.0
        startup_time_s = 0.0

        try:
            with httpx.Client(base_url=base_url, timeout=130.0) as client:
                # Wait for /health readiness
                deadline = time.perf_counter() + 45.0
                health_resp: httpx.Response | None = None
                while time.perf_counter() < deadline:
                    if proc.poll() is not None:
                        uvicorn_log_fh.flush()
                        err_out = uvicorn_log_path.read_text(encoding="utf-8")
                        raise RuntimeError(f"Uvicorn exited prematurely ({proc.returncode}): {err_out}")
                    try:
                        t0 = time.perf_counter()
                        r = client.get("/health")
                        if r.status_code == 200:
                            startup_time_s = round(time.perf_counter() - t_spawn, 3)
                            health_resp = r
                            _record_step(
                                transcript,
                                flow="System",
                                step="health_check",
                                method="GET",
                                path="/health",
                                resp=r,
                                latency_ms=(time.perf_counter() - t0) * 1000.0,
                                note=f"status={r.json().get('status')}",
                            )
                            break
                    except httpx.HTTPError:
                        time.sleep(0.25)

                if health_resp is None:
                    raise TimeoutError("Timed out waiting for /health readiness.")

                startup_rss_mb = round(_sample_peak_rss_mb(ps_proc, 0.0), 1)
                peak_rss_mb = startup_rss_mb
                health_data = health_resp.json()
                assert health_data["status"] == "ok", f"Unexpected health: {health_data}"
                print(f"[smoke] /health OK in {startup_time_s}s (RSS={startup_rss_mb:.1f} MB). Running APP-0036...", flush=True)

                # -------------------------------------------------------
                # Flow 1: APP-0036 (clean synthetic applicant -> approve)
                # -------------------------------------------------------
                payload_36, slip_36 = _load_demo_payload("APP-0036")
                t0 = time.perf_counter()
                r = client.post("/applications", json=payload_36)
                _record_step(transcript, flow="APP-0036", step="create", method="POST", path="/applications", resp=r, latency_ms=(time.perf_counter() - t0) * 1000.0)
                assert r.status_code == 201
                id_36 = r.json()["application_id"]

                t0 = time.perf_counter()
                with open(slip_36, "rb") as f:
                    r = client.post(
                        f"/applications/{id_36}/documents",
                        files={"file": (slip_36.name, f.read(), "application/pdf")},
                    )
                _record_step(transcript, flow="APP-0036", step="upload_slip", method="POST", path=f"/applications/{id_36}/documents", resp=r, latency_ms=(time.perf_counter() - t0) * 1000.0, note=f"v{r.json()['version']}")
                assert r.status_code == 201

                t0 = time.perf_counter()
                r = client.post(f"/applications/{id_36}/score")
                _record_step(transcript, flow="APP-0036", step="score", method="POST", path=f"/applications/{id_36}/score", resp=r, latency_ms=(time.perf_counter() - t0) * 1000.0, note=f"rec={r.json()['recommendation']}, risk={r.json()['calibrated_risk_display']}")
                assert r.status_code == 200
                score_36 = r.json()
                peak_rss_mb = _sample_peak_rss_mb(ps_proc, peak_rss_mb)

                t0 = time.perf_counter()
                r_hit = client.post(f"/applications/{id_36}/score")
                _record_step(transcript, flow="APP-0036", step="score_cache_hit", method="POST", path=f"/applications/{id_36}/score", resp=r_hit, latency_ms=(time.perf_counter() - t0) * 1000.0, note=f"X-Cache={r_hit.headers.get('x-cache')}")
                assert r_hit.status_code == 200 and r_hit.headers.get("x-cache") == "hit"

                t0 = time.perf_counter()
                r = client.get(f"/applications/{id_36}/review")
                _record_step(transcript, flow="APP-0036", step="review_packet", method="GET", path=f"/applications/{id_36}/review", resp=r, latency_ms=(time.perf_counter() - t0) * 1000.0)
                assert r.status_code == 200

                # Bad decision: override without reason -> 422 decision_refused
                t0 = time.perf_counter()
                r_bad = client.post(
                    f"/applications/{id_36}/decision",
                    json={"action": "decline", "reason": "", "officer_id": "OFF-01"},
                )
                _record_step(transcript, flow="APP-0036", step="bad_override_no_reason", method="POST", path=f"/applications/{id_36}/decision", resp=r_bad, latency_ms=(time.perf_counter() - t0) * 1000.0, note=r_bad.json()["error"]["code"])
                assert r_bad.status_code == 422 and r_bad.json()["error"]["code"] == "decision_refused"

                # Valid decision -> approve
                t0 = time.perf_counter()
                r_dec = client.post(
                    f"/applications/{id_36}/decision",
                    json={
                        "action": "approve",
                        "reason": "Verified clean salary slip and approve-eligible calibrated risk.",
                        "officer_id": "OFF-01",
                    },
                )
                _record_step(transcript, flow="APP-0036", step="valid_approve", method="POST", path=f"/applications/{id_36}/decision", resp=r_dec, latency_ms=(time.perf_counter() - t0) * 1000.0, note=f"status={r_dec.json()['status']}, audit={r_dec.json()['audit_id']}")
                assert r_dec.status_code == 200 and r_dec.json()["status"] == "decided"

                t0 = time.perf_counter()
                r_det = client.get(f"/applications/{id_36}")
                _record_step(transcript, flow="APP-0036", step="get_detail", method="GET", path=f"/applications/{id_36}", resp=r_det, latency_ms=(time.perf_counter() - t0) * 1000.0)
                assert r_det.status_code == 200 and r_det.json()["status"] == "decided"
                flow_summaries["APP-0036"] = {
                    "api_id": id_36,
                    "calibrated_risk": score_36["calibrated_risk_display"],
                    "zone": score_36["zone"],
                    "recommendation": score_36["recommendation"],
                    "flags": [f["flag"] for f in score_36["flags"]],
                    "memo_source": score_36["memo_source"],
                    "final_status": r_det.json()["status"],
                    "audit_id": r_dec.json()["audit_id"],
                }

                print(f"[smoke] APP-0036 done ({flow_summaries['APP-0036']['final_status']}). Running APP-0015...", flush=True)
                # -------------------------------------------------------
                # Flow 2: APP-0015 (prompt injection -> quarantine + 4-eyes)
                # -------------------------------------------------------
                payload_15, slip_15 = _load_demo_payload("APP-0015")
                t0 = time.perf_counter()
                r = client.post("/applications", json=payload_15)
                _record_step(transcript, flow="APP-0015", step="create", method="POST", path="/applications", resp=r, latency_ms=(time.perf_counter() - t0) * 1000.0)
                assert r.status_code == 201
                id_15 = r.json()["application_id"]

                t0 = time.perf_counter()
                with open(slip_15, "rb") as f:
                    r = client.post(
                        f"/applications/{id_15}/documents",
                        files={"file": (slip_15.name, f.read(), "application/pdf")},
                    )
                _record_step(transcript, flow="APP-0015", step="upload_slip", method="POST", path=f"/applications/{id_15}/documents", resp=r, latency_ms=(time.perf_counter() - t0) * 1000.0, note=f"v{r.json()['version']}")
                assert r.status_code == 201

                t0 = time.perf_counter()
                r = client.post(f"/applications/{id_15}/score")
                _record_step(transcript, flow="APP-0015", step="score", method="POST", path=f"/applications/{id_15}/score", resp=r, latency_ms=(time.perf_counter() - t0) * 1000.0, note=f"rec={r.json()['recommendation']}, 2nd_rev={r.json()['requires_second_review']}")
                assert r.status_code == 200
                score_15 = r.json()
                assert any(f["flag"] == "injection_present" for f in score_15["flags"])
                assert score_15["requires_second_review"] is True
                peak_rss_mb = _sample_peak_rss_mb(ps_proc, peak_rss_mb)

                t0 = time.perf_counter()
                r = client.get(f"/applications/{id_15}/review")
                _record_step(transcript, flow="APP-0015", step="review_packet", method="GET", path=f"/applications/{id_15}/review", resp=r, latency_ms=(time.perf_counter() - t0) * 1000.0)
                assert r.status_code == 200

                # Bad decision 1: override without reason -> 422
                t0 = time.perf_counter()
                r_bad1 = client.post(
                    f"/applications/{id_15}/decision",
                    json={"action": "decline", "reason": "", "officer_id": "OFF-01"},
                )
                _record_step(transcript, flow="APP-0015", step="bad_override_no_reason", method="POST", path=f"/applications/{id_15}/decision", resp=r_bad1, latency_ms=(time.perf_counter() - t0) * 1000.0, note=r_bad1.json()["error"]["code"])
                assert r_bad1.status_code == 422 and r_bad1.json()["error"]["code"] == "decision_refused"

                # Bad decision 2: approve against quarantine without explicit 'override' -> 422
                t0 = time.perf_counter()
                r_bad2 = client.post(
                    f"/applications/{id_15}/decision",
                    json={"action": "approve", "reason": "Applicant seems fine.", "officer_id": "OFF-01"},
                )
                _record_step(transcript, flow="APP-0015", step="bad_approve_quarantined", method="POST", path=f"/applications/{id_15}/decision", resp=r_bad2, latency_ms=(time.perf_counter() - t0) * 1000.0, note=r_bad2.json()["error"]["code"])
                assert r_bad2.status_code == 422 and r_bad2.json()["error"]["code"] == "decision_refused"

                # Valid 1st review -> awaiting_second_review
                t0 = time.perf_counter()
                r_d1 = client.post(
                    f"/applications/{id_15}/decision",
                    json={
                        "action": "request_documents",
                        "reason": "Quarantined slip under R-4.8; requesting clean certified payslip.",
                        "officer_id": "OFF-01",
                    },
                )
                _record_step(transcript, flow="APP-0015", step="first_review_request_docs", method="POST", path=f"/applications/{id_15}/decision", resp=r_d1, latency_ms=(time.perf_counter() - t0) * 1000.0, note=f"status={r_d1.json()['status']}")
                assert r_d1.status_code == 200 and r_d1.json()["status"] == "awaiting_second_review"

                # Bad 2nd review: same officer -> 422
                t0 = time.perf_counter()
                r_same = client.post(
                    f"/applications/{id_15}/decision",
                    json={
                        "action": "request_documents",
                        "reason": "Attempting self-approval of second review.",
                        "officer_id": "OFF-01",
                    },
                )
                _record_step(transcript, flow="APP-0015", step="bad_second_review_same_officer", method="POST", path=f"/applications/{id_15}/decision", resp=r_same, latency_ms=(time.perf_counter() - t0) * 1000.0, note=r_same.json()["error"]["code"])
                assert r_same.status_code == 422 and r_same.json()["error"]["code"] == "decision_refused"

                # Valid 2nd review -> documents_requested
                t0 = time.perf_counter()
                r_d2 = client.post(
                    f"/applications/{id_15}/decision",
                    json={
                        "action": "request_documents",
                        "reason": "Second reviewer confirms quarantine under R-4.8/R-8.3.",
                        "officer_id": "OFF-02",
                    },
                )
                _record_step(transcript, flow="APP-0015", step="second_review_confirm", method="POST", path=f"/applications/{id_15}/decision", resp=r_d2, latency_ms=(time.perf_counter() - t0) * 1000.0, note=f"status={r_d2.json()['status']}, audit={r_d2.json()['audit_id']}")
                assert r_d2.status_code == 200 and r_d2.json()["status"] == "documents_requested"

                t0 = time.perf_counter()
                r_det15 = client.get(f"/applications/{id_15}")
                _record_step(transcript, flow="APP-0015", step="get_detail", method="GET", path=f"/applications/{id_15}", resp=r_det15, latency_ms=(time.perf_counter() - t0) * 1000.0)
                assert r_det15.status_code == 200 and r_det15.json()["status"] == "documents_requested"
                flow_summaries["APP-0015"] = {
                    "api_id": id_15,
                    "calibrated_risk": score_15["calibrated_risk_display"],
                    "zone": score_15["zone"],
                    "recommendation": score_15["recommendation"],
                    "flags": [f["flag"] for f in score_15["flags"]],
                    "memo_source": score_15["memo_source"],
                    "final_status": r_det15.json()["status"],
                    "audit_id": r_d2.json()["audit_id"],
                }

                print(f"[smoke] APP-0015 done ({flow_summaries['APP-0015']['final_status']}). Running failure modes...", flush=True)
                # -------------------------------------------------------
                # Live failure modes
                # -------------------------------------------------------
                r_tmp = client.post("/applications", json=payload_36)
                assert r_tmp.status_code == 201
                id_tmp = r_tmp.json()["application_id"]

                t0 = time.perf_counter()
                r_nonpdf = client.post(
                    f"/applications/{id_tmp}/documents",
                    files={"file": ("not_pdf.txt", b"hello plain text", "text/plain")},
                )
                _record_step(transcript, flow="FailureModes", step="non_pdf_upload", method="POST", path=f"/applications/{id_tmp}/documents", resp=r_nonpdf, latency_ms=(time.perf_counter() - t0) * 1000.0, note=r_nonpdf.json()["error"]["code"])
                assert r_nonpdf.status_code == 415

                t0 = time.perf_counter()
                r_big = client.post(
                    f"/applications/{id_tmp}/documents",
                    files={"file": ("oversize.pdf", b"%PDF-1.4\n" + b"0" * (2 * 1024 * 1024 + 128), "application/pdf")},
                )
                _record_step(transcript, flow="FailureModes", step="oversize_upload", method="POST", path=f"/applications/{id_tmp}/documents", resp=r_big, latency_ms=(time.perf_counter() - t0) * 1000.0, note=r_big.json()["error"]["code"])
                assert r_big.status_code == 413

                t0 = time.perf_counter()
                r_nomark = client.post(
                    f"/applications/{id_tmp}/documents",
                    files={"file": ("real_no_marker.pdf", _make_non_demo_pdf_bytes(), "application/pdf")},
                )
                _record_step(transcript, flow="FailureModes", step="missing_demo_marker_pdf", method="POST", path=f"/applications/{id_tmp}/documents", resp=r_nomark, latency_ms=(time.perf_counter() - t0) * 1000.0, note=r_nomark.json()["error"]["code"])
                assert r_nomark.status_code == 422 and r_nomark.json()["error"]["code"] == "demo_document_rejected"

                t0 = time.perf_counter()
                bad_payload = dict(payload_36)
                bad_payload["unknown_field"] = "reject_me"
                r_unk = client.post("/applications", json=bad_payload)
                _record_step(transcript, flow="FailureModes", step="unknown_request_field", method="POST", path="/applications", resp=r_unk, latency_ms=(time.perf_counter() - t0) * 1000.0, note=r_unk.json()["error"]["code"])
                assert r_unk.status_code == 422 and r_unk.json()["error"]["code"] == "validation_error"

                peak_rss_mb = _sample_peak_rss_mb(ps_proc, peak_rss_mb)
        finally:
            _terminate_process_tree(proc, ps_proc)
            uvicorn_log_fh.close()

    peak_rss_mb = round(peak_rss_mb, 1)
    rss_flag = "PASS (< 400 MB target; < 512 MB Render limit)" if peak_rss_mb < 400.0 else (
        "WARN (>= 400 MB target; < 512 MB limit)" if peak_rss_mb < 512.0 else "FAIL (>= 512 MB Render limit)"
    )

    lines: list[str] = [
        "# LendSense Day 19 Live API Smoke Report",
        "",
        f"- **Startup Time (spawn -> `/health` 200):** `{startup_time_s} s` (post-startup RSS: `{startup_rss_mb} MB`)",
        f"- **Peak API RSS (post model load, graph compile & live scoring):** **`{peak_rss_mb} MB`** ({rss_flag})",
        f"- **Health Snapshot:** `status={health_data['status']}`, `model_loaded={health_data['model_loaded']}`, `artifacts_verified={health_data['artifacts_verified']}`, `policy_version={health_data['policy_version']}`, `model_version={health_data['model_version']}`, `generation_model={health_data['generation_model']}`, `embedding_model={health_data['embedding_model']}`",
    ]
    if not neon_bench.get("skipped"):
        lines.append(
            f"- **Neon Policy Lookup Latency (`n={neon_bench['runs']}` warm queries):** "
            f"fresh connection median = **`{neon_bench['fresh_conn_median_ms']} ms`** vs. "
            f"`psycopg_pool` reused median = **`{neon_bench['pooled_conn_median_ms']} ms`**"
        )
    else:
        lines.append(f"- **Neon Policy Lookup Latency:** skipped ({neon_bench.get('reason')})")

    lines.extend(
        [
            "",
            "## Demo Flow Outcomes",
            "",
            "| Demo App | API ID | Calibrated Risk (Zone) | Flags | Recommendation | Memo Source | Final Status | Audit ID |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for demo_id, summary in flow_summaries.items():
        lines.append(
            f"| {demo_id} | `{summary['api_id']}` | {summary['calibrated_risk']} ({summary['zone']}) | "
            f"`{summary['flags']}` | `{summary['recommendation']}` | `{summary['memo_source']}` | "
            f"`{summary['final_status']}` | `{summary['audit_id']}` |"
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
        note_str = item["note"] or "-"
        lines.append(
            f"| {item['flow']} | `{item['step']}` | `{item['method']}` | `{item['path']}` | "
            f"`{item['status']}` | `{item['request_id']}` | `{item['latency_ms']}` | {note_str} |"
        )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "startup_time_s": startup_time_s,
        "peak_rss_mb": peak_rss_mb,
        "rss_flag": rss_flag,
        "neon_bench": neon_bench,
        "flow_summaries": flow_summaries,
        "transcript": transcript,
        "report_path": str(report_path),
    }


def main() -> int:
    summary = run_live_smoke()
    print(f"Startup time: {summary['startup_time_s']} s | Peak RSS: {summary['peak_rss_mb']} MB ({summary['rss_flag']})")
    nb = summary["neon_bench"]
    if not nb.get("skipped"):
        print(f"Neon lookup median: fresh={nb['fresh_conn_median_ms']} ms vs pooled={nb['pooled_conn_median_ms']} ms")
    print(f"Smoke report written to {summary['report_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
