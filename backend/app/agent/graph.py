from __future__ import annotations

from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.agent.checkpointer import checkpointer_manager
from app.agent.nodes.clarify import clarify_node
from app.agent.nodes.plan import plan_node
from app.agent.nodes.report import generate_report_node
from app.agent.nodes.retrieve import parallel_retrieve_node
from app.agent.nodes.validate import cross_validate_node, route_after_validation
from app.agent.state import TravelAgentState


def build_travel_agent_graph(checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph:
    """Compile the 5-node LangGraph StateGraph with conditional validation self-repair edges."""
    builder = StateGraph(TravelAgentState)

    builder.add_node("clarify", clarify_node)
    builder.add_node("plan", plan_node)
    builder.add_node("parallel_retrieve", parallel_retrieve_node)
    builder.add_node("cross_validate", cross_validate_node)
    builder.add_node("generate_report", generate_report_node)

    builder.add_edge(START, "clarify")
    builder.add_edge("clarify", "plan")
    builder.add_edge("plan", "parallel_retrieve")
    builder.add_edge("parallel_retrieve", "cross_validate")
    builder.add_conditional_edges(
        "cross_validate",
        route_after_validation,
        {
            "generate_report": "generate_report",
            "parallel_retrieve": "parallel_retrieve",
            "plan": "plan",
        },
    )
    builder.add_edge("generate_report", END)

    return builder.compile(checkpointer=checkpointer)


class TravelAgentRuntime:
    def __init__(self) -> None:
        self._graph: CompiledStateGraph | None = None

    async def get_graph(self) -> CompiledStateGraph:
        if self._graph is None:
            saver = await checkpointer_manager.initialize()
            self._graph = build_travel_agent_graph(checkpointer=saver)
        return self._graph

    async def get_checkpoint_history(self, thread_id: str) -> list[dict[str, Any]]:
        graph = await self.get_graph()
        config = {"configurable": {"thread_id": thread_id}}
        snapshots: list[dict[str, Any]] = []
        async for snap in graph.aget_state_history(config):
            vals = snap.values or {}
            ckpt_id = snap.config.get("configurable", {}).get("checkpoint_id", "")
            pending_interrupts = []
            for task in getattr(snap, "tasks", []) or []:
                for intr in getattr(task, "interrupts", []) or []:
                    pending_interrupts.append(getattr(intr, "value", intr))

            snapshots.append(
                {
                    "checkpoint_id": ckpt_id,
                    "step": snap.metadata.get("step", 0) if snap.metadata else 0,
                    "source": snap.metadata.get("source", "") if snap.metadata else "",
                    "current_node": vals.get("current_node", "start"),
                    "next_nodes": list(snap.next or []),
                    "created_at": getattr(snap, "created_at", ""),
                    "has_interrupt": len(pending_interrupts) > 0,
                    "interrupts": pending_interrupts,
                    "outline_title": (vals.get("outline") or {}).get("title", ""),
                    "validation_passed": (vals.get("validation_report") or {}).get("passed"),
                    "total_cost_cny": (vals.get("validation_report") or {}).get("total_estimated_cost_cny"),
                }
            )
        return snapshots


agent_runtime = TravelAgentRuntime()
