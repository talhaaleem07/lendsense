"""LangGraph StateGraph wiring, SQLite checkpointer, and Mermaid diagram export."""

from __future__ import annotations

from functools import partial
from pathlib import Path
import sqlite3
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from agent.nodes import (
    AgentRuntime,
    cannot_process_node,
    explain_node,
    extract_node,
    finalize_node,
    human_approval_node,
    memo_node,
    policy_node,
    score_node,
    second_review_node,
    verify_node,
)
from agent.state import AgentState

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINT_DB_PATH = PROJECT_ROOT / "models" / "agent_checkpoints.sqlite"
DEFAULT_GRAPH_MD_PATH = PROJECT_ROOT / "reports" / "agent_graph.md"


def route_after_verify(state: AgentState) -> str:
    """Route invalid application forms to cannot_process; valid forms to score."""
    return "score" if state.get("form_valid") else "cannot_process"


def route_after_human_approval(state: AgentState) -> str:
    """Route cases requiring four-eyes review through second_review before finalize."""
    policy = state.get("policy") or {}
    return "second_review" if policy.get("requires_second_review") else "finalize"


def build_agent_graph(
    runtime: AgentRuntime | None = None,
    *,
    checkpointer: Any = None,
):
    """Build and compile the LendSense underwriting StateGraph."""
    rt = runtime or AgentRuntime()
    builder = StateGraph(AgentState)

    builder.add_node("extract", partial(extract_node, deps=rt))
    builder.add_node("verify", partial(verify_node, deps=rt))
    builder.add_node("cannot_process", partial(cannot_process_node, deps=rt))
    builder.add_node("score", partial(score_node, deps=rt))
    builder.add_node("explain", partial(explain_node, deps=rt))
    builder.add_node("policy", partial(policy_node, deps=rt))
    builder.add_node("memo", partial(memo_node, deps=rt))
    builder.add_node("human_approval", partial(human_approval_node, deps=rt))
    builder.add_node("second_review", partial(second_review_node, deps=rt))
    builder.add_node("finalize", partial(finalize_node, deps=rt))

    builder.add_edge(START, "extract")
    builder.add_edge("extract", "verify")
    builder.add_conditional_edges(
        "verify",
        route_after_verify,
        {"score": "score", "cannot_process": "cannot_process"},
    )
    builder.add_edge("cannot_process", "memo")
    builder.add_edge("score", "explain")
    builder.add_edge("explain", "policy")
    builder.add_edge("policy", "memo")
    builder.add_edge("memo", "human_approval")
    builder.add_conditional_edges(
        "human_approval",
        route_after_human_approval,
        {"second_review": "second_review", "finalize": "finalize"},
    )
    builder.add_edge("second_review", "finalize")
    builder.add_edge("finalize", END)

    return builder.compile(checkpointer=checkpointer)


def open_sqlite_checkpointer(
    db_path: Path = DEFAULT_CHECKPOINT_DB_PATH,
) -> tuple[sqlite3.Connection, SqliteSaver]:
    """Open a persistent SQLite connection and return (conn, SqliteSaver)."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return conn, saver


def export_graph_diagram(
    app: Any,
    md_path: Path = DEFAULT_GRAPH_MD_PATH,
) -> str:
    """Export the compiled graph Mermaid diagram to reports/agent_graph.md."""
    mermaid_src = app.get_graph().draw_mermaid()
    md_path.parent.mkdir(parents=True, exist_ok=True)
    content = (
        "# LendSense Day 17 LangGraph Underwriting Workflow\n\n"
        "```mermaid\n"
        f"{mermaid_src.strip()}\n"
        "```\n"
    )
    md_path.write_text(content, encoding="utf-8")
    return mermaid_src
