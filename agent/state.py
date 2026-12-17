"""Typed state schema and trace helpers for the LendSense LangGraph workflow."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class AgentState(TypedDict, total=False):
    """Shared graph state with append-only errors and trace logs."""

    application_id: str
    application_date: str
    form: dict[str, Any]
    slip_path: str
    model_inputs: dict[str, Any]

    form_valid: bool
    form_errors: list[str]

    extraction: dict[str, Any]
    verification: dict[str, Any]
    score: dict[str, Any]
    explanation: dict[str, Any]
    policy: dict[str, Any]
    memo: dict[str, Any]
    human: dict[str, Any]
    audit_record: dict[str, Any]

    errors: Annotated[list[str], operator.add]
    trace: Annotated[list[dict[str, Any]], operator.add]
