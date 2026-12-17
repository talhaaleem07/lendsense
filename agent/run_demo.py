"""CLI runner for LendSense Day 17 LangGraph underwriting assistant."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any

from langgraph.types import Command

from agent.graph import (
    DEFAULT_CHECKPOINT_DB_PATH,
    build_agent_graph,
    open_sqlite_checkpointer,
)
from agent.nodes import AgentRuntime
from agent.params import DEFAULT_APPLICATION_DATE
from src.llm import GeminiAuthError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_APPLICATIONS_PATH = PROJECT_ROOT / "demo" / "applications.json"
DEFAULT_SLIPS_DIR = PROJECT_ROOT / "demo" / "slips"


def load_demo_application(
    app_id: str,
    *,
    applications_path: Path = DEFAULT_APPLICATIONS_PATH,
    slips_dir: Path = DEFAULT_SLIPS_DIR,
) -> dict[str, Any]:
    """Load fictional applicant form, model_inputs, and slip path for app_id."""
    apps = json.loads(applications_path.read_text(encoding="utf-8"))
    match = next((a for a in apps if a["application_id"] == app_id), None)
    if match is None:
        raise KeyError(f"Application ID {app_id!r} not found in {applications_path}")

    app_num = int(app_id.split("-")[1])
    slip_path = slips_dir / f"slip_{app_num:03d}.pdf"
    form = {
        "full_name": match["full_name"],
        "employer_name": match["employer_name"],
        "designation": match["designation"],
        "employment_years": match["employment_years"],
        "declared_monthly_income": match["declared_monthly_income"],
        "requested_loan_amount": match["requested_loan_amount"],
        "loan_term_months": match["loan_term_months"],
    }
    return {
        "application_id": app_id,
        "form": form,
        "model_inputs": dict(match["model_inputs"]),
        "slip_path": str(slip_path),
    }


def list_pending_threads(
    checkpoint_db: Path = DEFAULT_CHECKPOINT_DB_PATH,
    *,
    runtime: AgentRuntime | None = None,
) -> list[dict[str, Any]]:
    """List threads paused at human_approval or second_review in SQLite checkpoints."""
    if not checkpoint_db.exists():
        return []
    conn, saver = open_sqlite_checkpointer(checkpoint_db)
    try:
        app = build_agent_graph(runtime=runtime, checkpointer=saver)
        with sqlite3.connect(str(checkpoint_db)) as raw_conn:
            rows = raw_conn.execute(
                "SELECT DISTINCT thread_id FROM checkpoints ORDER BY thread_id"
            ).fetchall()

        pending: list[dict[str, Any]] = []
        for (thread_id,) in rows:
            snap = app.get_state({"configurable": {"thread_id": thread_id}})
            if snap.next:
                vals = snap.values or {}
                policy = vals.get("policy") or {}
                score = vals.get("score") or {}
                ver = vals.get("verification") or {}
                pending.append(
                    {
                        "thread_id": thread_id,
                        "next": list(snap.next),
                        "recommendation": policy.get("recommendation"),
                        "requires_second_review": bool(policy.get("requires_second_review")),
                        "calibrated_probability": score.get("calibrated_probability"),
                        "zone": score.get("zone"),
                        "flags": ver.get("flag_names") or [],
                    }
                )
        return pending
    finally:
        conn.close()


def _print_compact_summary(state_vals: dict[str, Any], interrupts: list[Any] | None = None) -> None:
    app_id = state_vals.get("application_id", "UNKNOWN")
    ver = state_vals.get("verification") or {}
    score = state_vals.get("score") or {}
    policy = state_vals.get("policy") or {}
    memo = state_vals.get("memo") or {}
    human = state_vals.get("human") or {}

    cal_p = score.get("calibrated_probability")
    risk_str = f"{cal_p * 100:.2f}%" if cal_p is not None else "N/A"
    print(f"\n=== LendSense Agent Summary ({app_id}) ===")
    print(f"Flags:          {ver.get('flag_names') or []}")
    print(f"Calibrated Risk:{risk_str} (zone: {score.get('zone', 'unavailable')})")
    print(
        f"Recommendation: {policy.get('recommendation')} "
        f"(second_review={policy.get('requires_second_review')})"
    )
    print(f"Rule IDs:       {policy.get('applicable_rule_ids') or []}")
    print(f"Memo ({memo.get('source', 'n/a')}): {memo.get('text', '')}")
    if human:
        print(f"Human Decision: {human}")
    if interrupts:
        iv = interrupts[0].value
        print(f"\nPaused at stage: {iv.get('stage')} (attempt {iv.get('attempt')})")
        if iv.get("validation_error"):
            print(f"Validation error: {iv['validation_error']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run or resume LendSense LangGraph underwriting demo.")
    parser.add_argument("--app", type=str, default=None, help="Application ID (e.g. APP-0001).")
    parser.add_argument("--date", type=str, default=DEFAULT_APPLICATION_DATE, help="Application date YYYY-MM-DD.")
    parser.add_argument("--decision", choices=("approve", "decline", "request_documents", "escalate"), default=None)
    parser.add_argument("--reason", type=str, default="", help="Written officer reason.")
    parser.add_argument("--officer", type=str, default="", help="First loan officer ID.")
    parser.add_argument("--second-officer", type=str, default="", help="Second officer ID for four-eyes review.")
    parser.add_argument("--second-reason", type=str, default="", help="Second reviewer rationale.")
    parser.add_argument("--list-pending", action="store_true", help="List threads awaiting human review.")
    parser.add_argument("--no-rag-answer", action="store_true", help="Skip optional LLM RAG summary call.")
    parser.add_argument("--checkpoint-db", type=Path, default=DEFAULT_CHECKPOINT_DB_PATH)
    args = parser.parse_args(argv)

    if args.list_pending:
        pending = list_pending_threads(args.checkpoint_db)
        if not pending:
            print("No pending threads.")
            return 0
        print(f"Pending threads ({len(pending)}):")
        for item in pending:
            p = item["calibrated_probability"]
            p_str = f"{p * 100:.2f}%" if p is not None else "N/A"
            print(
                f"  - {item['thread_id']} | next={item['next']} | rec={item['recommendation']} "
                f"| risk={p_str} ({item['zone']}) | flags={item['flags']}"
            )
        return 0

    if not args.app:
        parser.error("Provide --app APP-XXXX or --list-pending.")

    runtime = AgentRuntime(enable_rag_answer=not args.no_rag_answer)
    conn, saver = open_sqlite_checkpointer(args.checkpoint_db)
    try:
        app = build_agent_graph(runtime=runtime, checkpointer=saver)
        config = {"configurable": {"thread_id": args.app}}

        if args.decision is not None:
            snap = app.get_state(config)
            if not snap.next:
                print(f"Thread {args.app} is not paused at an interrupt.", file=sys.stderr)
                return 1
            stage = snap.next[0]
            if stage == "human_approval":
                res = app.invoke(
                    Command(
                        resume={
                            "action": args.decision,
                            "reason": args.reason,
                            "officer_id": args.officer,
                        }
                    ),
                    config,
                )
            elif stage == "second_review":
                res = app.invoke(
                    Command(
                        resume={
                            "second_officer_id": args.second_officer or args.officer,
                            "action": args.decision,
                            "reason": args.second_reason or args.reason,
                        }
                    ),
                    config,
                )
            else:
                print(f"Unexpected pending stage: {stage}", file=sys.stderr)
                return 1

            # If human_approval completed and moved directly to second_review, resume second_review
            # if --second-officer was provided in the same CLI invocation.
            if "__interrupt__" in res and res["__interrupt__"][0].value.get("stage") == "second_review":
                if args.second_officer:
                    res = app.invoke(
                        Command(
                            resume={
                                "second_officer_id": args.second_officer,
                                "action": args.decision,
                                "reason": args.second_reason or args.reason,
                            }
                        ),
                        config,
                    )

            _print_compact_summary(res, res.get("__interrupt__"))
            if "__interrupt__" in res and res["__interrupt__"][0].value.get("validation_error"):
                return 2
            return 0

        # Initial run to interrupt
        app_input = load_demo_application(args.app)
        app_input["application_date"] = args.date
        res = app.invoke(app_input, config)
        _print_compact_summary(res, res.get("__interrupt__"))
        return 0
    except GeminiAuthError as exc:
        print(f"AUTHENTICATION ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
