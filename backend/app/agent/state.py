from __future__ import annotations

from typing import Any, TypedDict


class TravelAgentState(TypedDict, total=False):
    """Persisted state dictionary passed across the 5-node LangGraph StateGraph."""

    thread_id: str
    raw_query: str
    auto_approve: bool

    # Node 1: clarify
    user_constraints: dict[str, Any]
    clarification_questions: list[dict[str, Any]]
    clarification_round: int
    is_clarified: bool

    # Node 2: plan
    outline: dict[str, Any]
    outline_approved: bool
    skip_plan_interrupt: bool

    # Node 3: parallel_retrieve
    evidences: dict[str, dict[str, Any]]
    rag_diagnostics: dict[str, Any]
    draft_itinerary: dict[str, Any]

    # Node 4: cross_validate
    validation_report: dict[str, Any]
    validation_history: list[dict[str, Any]]
    retry_count: int

    # Node 5: generate_report
    final_report_markdown: str

    # Multi-turn conversation history persisted in Checkpointer
    chat_messages: list[dict[str, Any]]

    # Telemetry
    current_node: str
    node_traces: list[dict[str, Any]]
