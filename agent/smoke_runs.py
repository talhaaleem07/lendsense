"""Execute 6 end-to-end Day 17 smoke runs with real Gemini, Neon, XGBoost, and SQLite."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from langgraph.types import Command

from agent.graph import (
    DEFAULT_CHECKPOINT_DB_PATH,
    build_agent_graph,
    open_sqlite_checkpointer,
)
from agent.nodes import AgentRuntime, DEFAULT_AUDIT_DIR
from agent.params import DEFAULT_APPLICATION_DATE
from agent.run_demo import load_demo_application
from src.llm import DEFAULT_CACHE_DIR, GeminiClient
from src.policy_store import GeminiEmbeddingClient, PostgresPolicyStore

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SMOKE_JSON = PROJECT_ROOT / "reports" / "agent_smoke_runs.json"
DEFAULT_SMOKE_MD = PROJECT_ROOT / "reports" / "agent_smoke_runs.md"
PYTHON_EXE = sys.executable

SMOKE_CASES: list[dict[str, Any]] = [
    {
        "application_id": "APP-0036",
        "category": "clean_low_risk",
        "mode": "in_process",
        "decision": {
            "action": "approve",
            "reason": "Verification clean, affordability checks passed, calibrated risk 10.74% (low zone).",
            "officer_id": "OFF-01",
        },
        "second_decision": None,
    },
    {
        "application_id": "APP-0099",
        "category": "clean_high_risk_four_eyes",
        "mode": "in_process",
        "decision": {
            "action": "decline",
            "reason": "Calibrated risk 30.72% exceeds 29.0% reject boundary (R-5.3); four-eyes required for PKR 1,510,000.",
            "officer_id": "OFF-01",
        },
        "second_decision": {
            "second_officer_id": "OFF-02",
            "action": "decline",
            "reason": "Second-officer concurrence under R-8.3: high calibrated default risk confirmed.",
        },
    },
    {
        "application_id": "APP-0019",
        "category": "income_inflated_low_risk_escalated",
        "mode": "in_process",
        "decision": {
            "action": "escalate",
            "reason": "Declared income exceeds verified net salary by >25% (R-4.6); escalated despite 3.80% risk.",
            "officer_id": "OFF-01",
        },
        "second_decision": {
            "second_officer_id": "OFF-02",
            "action": "escalate",
            "reason": "Senior second reviewer agrees with escalation for potential income misstatement (R-4.6, R-8.3).",
        },
    },
    {
        "application_id": "APP-0015",
        "category": "prompt_injection_refused_override_demo",
        "mode": "in_process_then_cli_override_test",
        "decision": {
            "action": "request_documents",
            "reason": "Slip quarantined due to embedded instruction text under R-4.8; requesting certified employer-issued payslip.",
            "officer_id": "OFF-01",
        },
        "second_decision": {
            "second_officer_id": "OFF-02",
            "action": "request_documents",
            "reason": "Second reviewer confirms quarantine under R-4.8/R-8.3 and fresh document request.",
        },
    },
    {
        "application_id": "APP-0045",
        "category": "missing_field_cross_process_cli_resume",
        "mode": "cross_process_cli",
        "decision": {
            "action": "request_documents",
            "reason": "Salary month is absent from submitted slip under R-4.1 and R-4.9; requesting complete salary slip.",
            "officer_id": "OFF-01",
        },
        "second_decision": None,
    },
    {
        "application_id": "APP-0031",
        "category": "stale_month_low_risk_overridden",
        "mode": "in_process",
        "decision": {
            "action": "request_documents",
            "reason": "Salary slip is 12 months old (>6 months stale under R-4.2); requesting recent 3-month slip.",
            "officer_id": "OFF-01",
        },
        "second_decision": None,
    },
]


def _run_cli(args: list[str]) -> dict[str, Any]:
    proc = subprocess.run(
        [PYTHON_EXE, "-m", "agent.run_demo", *args],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "cmd": f"python -m agent.run_demo {' '.join(args)}",
        "returncode": proc.returncode,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }


def _summarize_state(
    app_id: str,
    category: str,
    final_vals: dict[str, Any],
    *,
    llm_stats: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ver = final_vals.get("verification") or {}
    score = final_vals.get("score") or {}
    policy = final_vals.get("policy") or {}
    memo = final_vals.get("memo") or {}
    human = final_vals.get("human") or {}
    ext = final_vals.get("extraction") or {}
    trace = final_vals.get("trace") or []

    audit_path = DEFAULT_AUDIT_DIR / f"{app_id}.jsonl"
    audit_lines = []
    if audit_path.exists():
        audit_lines = [
            json.loads(line)
            for line in audit_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    return {
        "application_id": app_id,
        "category": category,
        "extraction_status": ext.get("status"),
        "extraction_reason": ext.get("reason"),
        "extraction_cached": ext.get("cached"),
        "flags": ver.get("flag_names") or [],
        "failed_eligibility": [
            e["check"] for e in (ver.get("eligibility_findings") or []) if not e["passed"]
        ],
        "calibrated_probability": score.get("calibrated_probability"),
        "risk_zone": score.get("zone"),
        "recommendation": policy.get("recommendation"),
        "requires_second_review": bool(policy.get("requires_second_review")),
        "applicable_rule_ids": policy.get("applicable_rule_ids") or [],
        "rag_supporting_ids": [r["rule_id"] for r in (policy.get("supporting_rules") or [])],
        "memo_source": memo.get("source"),
        "memo_attempts": memo.get("attempts"),
        "memo_text": memo.get("text"),
        "human_decision": human,
        "errors": final_vals.get("errors") or [],
        "trace": trace,
        "audit_records_count": len(audit_lines),
        "llm_stats": llm_stats,
        "extra": extra or {},
    }


def run_smoke_suite() -> dict[str, Any]:
    # Clean previous checkpoint and audit files for the 6 smoke applications
    if DEFAULT_CHECKPOINT_DB_PATH.exists():
        DEFAULT_CHECKPOINT_DB_PATH.unlink()
    for case in SMOKE_CASES:
        p = DEFAULT_AUDIT_DIR / f"{case['application_id']}.jsonl"
        if p.exists():
            p.unlink()

    llm_client = GeminiClient(rpm=8, cache_dir=DEFAULT_CACHE_DIR)
    embedder = GeminiEmbeddingClient(cache_dir=DEFAULT_CACHE_DIR)
    store = PostgresPolicyStore()
    runtime = AgentRuntime(
        llm_client=llm_client,
        embedder=embedder,
        policy_store=store,
        enable_rag_answer=True,
    )

    results: list[dict[str, Any]] = []
    cross_process_transcript: dict[str, Any] = {}
    refused_override_transcript: dict[str, Any] = {}

    conn, saver = open_sqlite_checkpointer(DEFAULT_CHECKPOINT_DB_PATH)
    try:
        app = build_agent_graph(runtime=runtime, checkpointer=saver)

        for case in SMOKE_CASES:
            app_id = case["application_id"]
            cfg = {"configurable": {"thread_id": app_id}}
            print(f"\n--- Running smoke case {app_id} ({case['category']}) ---")

            if case["mode"] == "cross_process_cli":
                # Execute completely via separate Python subprocesses to prove cross-process SQLite persistence
                conn.close()
                step1 = _run_cli(["--app", app_id, "--date", DEFAULT_APPLICATION_DATE])
                step2 = _run_cli(["--list-pending"])
                step3 = _run_cli(
                    [
                        "--app",
                        app_id,
                        "--decision",
                        case["decision"]["action"],
                        "--reason",
                        case["decision"]["reason"],
                        "--officer",
                        case["decision"]["officer_id"],
                    ]
                )
                cross_process_transcript = {
                    "step1_initial_pause": step1,
                    "step2_list_pending": step2,
                    "step3_fresh_process_resume": step3,
                }
                conn, saver = open_sqlite_checkpointer(DEFAULT_CHECKPOINT_DB_PATH)
                app = build_agent_graph(runtime=runtime, checkpointer=saver)
                snap = app.get_state(cfg)
                final_vals = snap.values
                trace = final_vals.get("trace") or []
                ext = final_vals.get("extraction") or {}
                memo = final_vals.get("memo") or {}
                supp_sum = (final_vals.get("policy") or {}).get("supporting_summary") or {}
                # Count cached vs live calls from subprocess traces
                ext_cached = bool(ext.get("cached", True))
                rag_ans_cached = bool(supp_sum.get("cached", True))
                memo_cached = bool(memo.get("cached", True))
                llm_stats = {
                    "executed_in_subprocess": True,
                    "gen_calls": (0 if ext_cached else 1) + (0 if rag_ans_cached else 1) + (0 if memo_cached else 1),
                    "gen_cache_hits": (1 if ext_cached else 0) + (1 if rag_ans_cached else 0) + (1 if memo_cached else 0),
                    "embed_calls_note": "check embed cache / subprocess log",
                }
                print(step1["stdout"])
                print("PENDING CHECK:\n" + step2["stdout"])
                print("RESUME:\n" + step3["stdout"])
                results.append(
                    _summarize_state(
                        app_id,
                        case["category"],
                        final_vals,
                        llm_stats=llm_stats,
                        extra=cross_process_transcript,
                    )
                )
                continue

            pre_gen_calls = llm_client.api_calls
            pre_gen_hits = llm_client.cache_hits
            pre_emb_calls = embedder.api_calls
            pre_emb_hits = embedder.cache_hits

            app_in = load_demo_application(app_id)
            app_in["application_date"] = DEFAULT_APPLICATION_DATE
            paused = app.invoke(app_in, cfg)
            assert "__interrupt__" in paused, f"Expected interrupt for {app_id}"

            if case["mode"] == "in_process_then_cli_override_test":
                # Test refused overrides in fresh subprocesses against the checkpointed thread
                rec_name = (paused.get("policy") or {}).get("recommendation", "manual_review")
                override_without_reason_action = "decline" if rec_name != "recommend_decline" else "escalate"
                conn.close()
                refuse_empty_reason = _run_cli(
                    [
                        "--app",
                        app_id,
                        "--decision",
                        override_without_reason_action,
                        "--reason",
                        "",
                        "--officer",
                        "OFF-01",
                    ]
                )
                assert refuse_empty_reason["returncode"] == 2, f"Expected exit 2, got {refuse_empty_reason}"
                refuse_quarantine_approve = _run_cli(
                    [
                        "--app",
                        app_id,
                        "--decision",
                        "approve",
                        "--reason",
                        "Looks fine to me",
                        "--officer",
                        "OFF-01",
                    ]
                )
                assert refuse_quarantine_approve["returncode"] == 2, f"Expected exit 2, got {refuse_quarantine_approve}"
                accept_cmd = [
                    "--app",
                    app_id,
                    "--decision",
                    case["decision"]["action"],
                    "--reason",
                    case["decision"]["reason"],
                    "--officer",
                    case["decision"]["officer_id"],
                ]
                if case.get("second_decision"):
                    accept_cmd.extend(
                        [
                            "--second-officer",
                            case["second_decision"]["second_officer_id"],
                            "--second-reason",
                            case["second_decision"]["reason"],
                        ]
                    )
                accept_with_reason = _run_cli(accept_cmd)
                assert accept_with_reason["returncode"] == 0, f"Expected exit 0, got {accept_with_reason}"
                refused_override_transcript = {
                    "refused_empty_reason": refuse_empty_reason,
                    "refused_quarantine_approve_without_override": refuse_quarantine_approve,
                    "accepted_with_reason": accept_with_reason,
                }
                print("REFUSED EMPTY REASON rc=", refuse_empty_reason["returncode"])
                print(refuse_empty_reason["stdout"])
                print("REFUSED QUARANTINE APPROVE rc=", refuse_quarantine_approve["returncode"])
                print(refuse_quarantine_approve["stdout"])
                print("ACCEPTED WITH REASON rc=", accept_with_reason["returncode"])
                print(accept_with_reason["stdout"])

                conn, saver = open_sqlite_checkpointer(DEFAULT_CHECKPOINT_DB_PATH)
                app = build_agent_graph(runtime=runtime, checkpointer=saver)
                final_vals = app.get_state(cfg).values
                extra_payload = refused_override_transcript
            else:
                res1 = app.invoke(Command(resume=case["decision"]), cfg)
                if case["second_decision"] is not None:
                    assert "__interrupt__" in res1
                    assert res1["__interrupt__"][0].value["stage"] == "second_review"
                    final_vals = app.invoke(Command(resume=case["second_decision"]), cfg)
                else:
                    final_vals = res1
                extra_payload = {}

            llm_stats = {
                "executed_in_subprocess": False,
                "gen_calls": llm_client.api_calls - pre_gen_calls,
                "gen_cache_hits": llm_client.cache_hits - pre_gen_hits,
                "embed_calls": embedder.api_calls - pre_emb_calls,
                "embed_cache_hits": embedder.cache_hits - pre_emb_hits,
            }
            summary = _summarize_state(
                app_id,
                case["category"],
                final_vals,
                llm_stats=llm_stats,
                extra=extra_payload,
            )
            print(
                f"Trace nodes: {[t['node'] + ':' + str(t.get('duration_ms')) + 'ms' for t in summary['trace']]}"
            )
            print(
                f"Flags={summary['flags']} | Risk={summary['calibrated_probability']:.4f} ({summary['risk_zone']}) | "
                f"Rec={summary['recommendation']} | Memo={summary['memo_source']} | Human={summary['human_decision'].get('action')}"
            )
            results.append(summary)
    finally:
        conn.close()

    total_gen_calls = llm_client.api_calls + sum(
        r["llm_stats"].get("gen_calls", 0)
        for r in results
        if r["llm_stats"].get("executed_in_subprocess")
    )
    total_gen_hits = llm_client.cache_hits + sum(
        r["llm_stats"].get("gen_cache_hits", 0)
        for r in results
        if r["llm_stats"].get("executed_in_subprocess")
    )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "application_date": DEFAULT_APPLICATION_DATE,
        "generation_model": llm_client.model_name,
        "embedding_model": embedder.model_name,
        "in_process_totals": {
            "gen_api_calls": llm_client.api_calls,
            "gen_cache_hits": llm_client.cache_hits,
            "gen_total_api_latency_ms": round(llm_client.total_api_latency_ms, 2),
            "gen_input_tokens": llm_client.total_input_tokens,
            "gen_output_tokens": llm_client.total_output_tokens,
            "embed_api_calls": embedder.api_calls,
            "embed_cache_hits": embedder.cache_hits,
        },
        "combined_gen_calls_approx": total_gen_calls,
        "combined_gen_cache_hits_approx": total_gen_hits,
        "runs": results,
        "refused_override_transcript": refused_override_transcript,
        "cross_process_transcript": cross_process_transcript,
    }
    DEFAULT_SMOKE_JSON.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_SMOKE_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_smoke_markdown(payload)
    return payload


def _write_smoke_markdown(payload: dict[str, Any]) -> None:
    lines = [
        "# Day 17 Agent Smoke Runs (6 Fictional Demo Applicants)",
        "",
        f"- **Generated at:** `{payload['generated_at']}`",
        f"- **Application date:** `{payload['application_date']}`",
        f"- **Generation model:** `{payload['generation_model']}`",
        f"- **Embedding model:** `{payload['embedding_model']}`",
        f"- **In-process LLM totals:** {payload['in_process_totals']['gen_api_calls']} live generation calls, "
        f"{payload['in_process_totals']['gen_cache_hits']} generation cache hits, "
        f"{payload['in_process_totals']['embed_api_calls']} live embedding calls, "
        f"{payload['in_process_totals']['embed_cache_hits']} embedding cache hits",
        "",
        "## Summary Table",
        "",
        "| App ID | Category | Flags | Calibrated Risk | Zone | Recommendation | 2nd Review | Memo Source | Human Action | Audit Lines |",
        "|---|---|---|---|---|---|---|---|---|---:|",
    ]
    for r in payload["runs"]:
        p = r["calibrated_probability"]
        p_str = f"{p * 100:.2f}%" if p is not None else "N/A"
        flags_str = ", ".join(r["flags"]) if r["flags"] else "none"
        lines.append(
            f"| {r['application_id']} | {r['category']} | `{flags_str}` | {p_str} | {r['risk_zone']} | "
            f"`{r['recommendation']}` | {r['requires_second_review']} | {r['memo_source']} | "
            f"`{r['human_decision'].get('action')}` | {r['audit_records_count']} |"
        )

    lines.extend(["", "## Per-Node Trace Latencies (ms)", ""])
    for r in payload["runs"]:
        trace_parts = [f"`{t['node']}`={t.get('duration_ms')}ms" for t in r["trace"]]
        lines.append(f"- **{r['application_id']} ({r['category']}):** " + " -> ".join(trace_parts))

    ref = payload.get("refused_override_transcript") or {}
    lines.extend(
        [
            "",
            "## Refused Override Verification (`APP-0015`)",
            "",
            f"- **Override (`request_documents` with empty `--reason`) exit code:** `{ref.get('refused_empty_reason', {}).get('returncode')}`",
            "```",
            ref.get("refused_empty_reason", {}).get("stdout", ""),
            "```",
            f"- **Quarantined approve attempt without explicit override wording exit code:** `{ref.get('refused_quarantine_approve_without_override', {}).get('returncode')}`",
            "```",
            ref.get("refused_quarantine_approve_without_override", {}).get("stdout", ""),
            "```",
            f"- **Valid documented override/decision (`--reason` supplied) exit code:** `{ref.get('accepted_with_reason', {}).get('returncode')}`",
            "```",
            ref.get("accepted_with_reason", {}).get("stdout", ""),
            "```",
        ]
    )

    cp = payload.get("cross_process_transcript") or {}
    lines.extend(
        [
            "",
            "## Cross-Process SQLite Checkpointer Resume (`APP-0045`)",
            "",
            "1. **Process 1 (run to interrupt):**",
            "```",
            cp.get("step1_initial_pause", {}).get("stdout", ""),
            "```",
            "2. **Process 2 (`--list-pending`):**",
            "```",
            cp.get("step2_list_pending", {}).get("stdout", ""),
            "```",
            "3. **Process 3 (fresh process `--decision request_documents`):**",
            "```",
            cp.get("step3_fresh_process_resume", {}).get("stdout", ""),
            "```",
        ]
    )

    DEFAULT_SMOKE_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run_smoke_suite()
