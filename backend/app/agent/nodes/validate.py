from __future__ import annotations

import time
from typing import Any, Literal

from app.agent.nodes.clarify import safe_emit
from app.agent.state import TravelAgentState
from app.core.config import settings
from app.observability.langfuse_tracer import tracer
from app.schemas.domain import EvidenceItem, StructuredItinerary
from app.validators.engine import validator_engine


async def cross_validate_node(state: TravelAgentState) -> dict[str, Any]:
    """Node 4 (交叉校验): Run deterministic code validators over budget, schedule, closures, and provenance."""
    t0 = time.perf_counter()
    thread_id = state.get("thread_id", "default")
    retry_count = int(state.get("retry_count", 0))

    safe_emit({"event": "node.start", "node": "cross_validate", "label": "代码级多维约束与溯源交叉校验"})

    itinerary = StructuredItinerary.model_validate(state["draft_itinerary"])
    evidences = {
        k: EvidenceItem.model_validate(v)
        for k, v in (state.get("evidences") or {}).items()
    }

    report = validator_engine.validate(itinerary, evidences)
    will_retry = (not report.passed) and (retry_count < settings.max_validation_retries)
    next_retry_count = retry_count + 1 if will_retry else retry_count

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    status_tag = "ok" if report.passed else ("retry" if will_retry else "degraded")
    span = tracer.record_node_span(
        thread_id=thread_id,
        node="cross_validate",
        latency_ms=latency_ms,
        status=status_tag,
        detail=(
            f"校验{'通过' if report.passed else '未通过'} | "
            f"约束满足率 {report.constraint_satisfaction_rate*100:.1f}% | "
            f"引用准确率 {report.citation_accuracy_rate*100:.1f}% | "
            f"预估总花费 {report.total_estimated_cost_cny}/{report.budget_limit_cny} 元"
        ),
    )

    history = list(state.get("validation_history", [])) + [report.model_dump()]
    traces = list(state.get("node_traces", [])) + [span.model_dump()]

    safe_emit(
        {
            "event": "validation.report",
            "report": report.model_dump(),
            "will_retry": will_retry,
            "retry_count": next_retry_count,
        }
    )
    safe_emit({"event": "node.complete", "node": "cross_validate", "span": span.model_dump()})

    updates: dict[str, Any] = {
        "current_node": "cross_validate",
        "validation_report": report.model_dump(),
        "validation_history": history,
        "retry_count": next_retry_count,
        "node_traces": traces,
    }
    if will_retry and report.repair_action == "re_plan":
        updates["skip_plan_interrupt"] = True
    return updates


def route_after_validation(
    state: TravelAgentState,
) -> Literal["generate_report", "parallel_retrieve", "plan"]:
    rep = state.get("validation_report") or {}
    if rep.get("passed", False):
        return "generate_report"

    prev_history = state.get("validation_history") or []
    if len(prev_history) > settings.max_validation_retries:
        return "generate_report"

    action = rep.get("repair_action", "pass")
    if action == "re_plan":
        return "plan"
    if action == "re_retrieve":
        return "parallel_retrieve"
    return "generate_report"
