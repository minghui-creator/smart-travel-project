from __future__ import annotations

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.agent.graph import build_travel_agent_graph
from app.core.cache import cache_manager
from app.rag.store import vector_store


@pytest.mark.asyncio
async def test_five_node_graph_two_hitl_interrupts_outline_edit_and_replay() -> None:
    saver = MemorySaver()
    graph = build_travel_agent_graph(checkpointer=saver)
    thread_id = "test_hitl_thread_001"
    cfg = {"configurable": {"thread_id": thread_id}}

    # Step 1: Fuzzy prompt pauses at HITL Interrupt #1 inside `clarify`
    await graph.ainvoke(
        {
            "thread_id": thread_id,
            "raw_query": "周末杭州两天、别太赶、预算 1000",
            "auto_approve": False,
        },
        config=cfg,
    )
    snap1 = await graph.aget_state(cfg)
    assert snap1.next == ("clarify",)
    intr1 = snap1.tasks[0].interrupts[0].value
    assert intr1["interrupt_type"] == "clarification"

    # Step 2: Resume Clarification -> advances to `plan` and pauses at HITL Interrupt #2
    await graph.ainvoke(
        Command(
            resume={
                "answers": {
                    "origin": "上海",
                    "preferences": ["自然山水与慢步", "寺庙禅意与茶园"],
                }
            }
        ),
        config=cfg,
    )
    snap2 = await graph.aget_state(cfg)
    assert snap2.next == ("plan",)
    intr2 = snap2.tasks[0].interrupts[0].value
    assert intr2["interrupt_type"] == "outline_review"

    # Confirm "别太赶" locked pace to "relaxed" (390 min = 6.5h ceiling)
    assert intr2["outline"]["pace"] == "relaxed"

    # User modifies outline budget & Day 1 theme before approving
    edited_outline = dict(intr2["outline"])
    edited_outline["budget_target_cny"] = 950.0
    edited_outline["daily_outlines"][0]["theme"] = "Day 1：自定义西湖南线慢步"

    # Step 3: Resume Outline Approval -> runs `parallel_retrieve` -> `cross_validate` -> `generate_report`
    final_state = await graph.ainvoke(
        Command(resume={"action": "approve", "outline": edited_outline}),
        config=cfg,
    )

    assert final_state["current_node"] == "generate_report"
    val_rep = final_state["validation_report"]
    assert val_rep["pace_limit_minutes"] == 390
    assert val_rep["total_estimated_cost_cny"] <= 950.0
    assert "[1]" in final_state["final_report_markdown"]

    history = [s async for s in graph.aget_state_history(cfg)]
    assert len(history) >= 4

    await vector_store.close()
    await cache_manager.close()
