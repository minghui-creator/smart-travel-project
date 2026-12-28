from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any, AsyncIterator

from langgraph.types import Command

from app.agent.checkpointer import checkpointer_manager
from app.agent.graph import agent_runtime
from app.core.cache import cache_manager

logger = logging.getLogger(__name__)


def _sse_pack(event_name: str, data: dict[str, Any]) -> dict[str, str]:
    return {
        "event": event_name,
        "data": json.dumps(data, ensure_ascii=False, default=str),
    }


class TripPlanningService:
    """Bridges FastAPI SSE endpoints with the 5-node LangGraph StateGraph runtime."""

    async def stream_new_trip(
        self,
        raw_query: str,
        thread_id: str | None = None,
        auto_approve: bool = False,
        idempotency_key: str = "",
    ) -> AsyncIterator[dict[str, str]]:
        if idempotency_key:
            existing = await cache_manager.check_idempotency(idempotency_key)
            if existing and existing.get("thread_id"):
                tid = existing["thread_id"]
                detail = await self.get_trip_state(tid)
                yield _sse_pack(
                    "session.idempotent_hit",
                    {"thread_id": tid, "cached": True, "state": detail},
                )
                yield _sse_pack("done", {"thread_id": tid, "status": detail.get("status", "completed")})
                return

        tid = thread_id or f"trip_{uuid.uuid4().hex[:12]}"
        initial_state = {
            "thread_id": tid,
            "raw_query": raw_query.strip(),
            "auto_approve": auto_approve,
            "clarification_round": 0,
            "is_clarified": False,
            "outline_approved": False,
            "skip_plan_interrupt": False,
            "retry_count": 0,
            "node_traces": [],
            "validation_history": [],
        }

        if idempotency_key:
            await cache_manager.save_idempotency(idempotency_key, {"thread_id": tid, "query": raw_query})

        yield _sse_pack("session.created", {"thread_id": tid, "raw_query": raw_query})
        async for ev in self._execute_graph_stream(tid, initial_state, raw_query=raw_query):
            yield ev

    async def stream_resume_trip(
        self,
        thread_id: str,
        resume_payload: dict[str, Any] | str,
    ) -> AsyncIterator[dict[str, str]]:
        yield _sse_pack("session.resumed", {"thread_id": thread_id})
        cmd = Command(resume=resume_payload)
        async for ev in self._execute_graph_stream(thread_id, cmd):
            yield ev

    async def stream_replay_checkpoint(
        self,
        thread_id: str,
        checkpoint_id: str,
        outline_override: dict[str, Any] | None = None,
    ) -> AsyncIterator[dict[str, str]]:
        graph = await agent_runtime.get_graph()
        base_cfg = {"configurable": {"thread_id": thread_id, "checkpoint_id": checkpoint_id}}
        snap = await graph.aget_state(base_cfg)
        if not snap or not snap.values:
            yield _sse_pack("error", {"message": f"未找到断点 {checkpoint_id}"})
            return

        if outline_override:
            new_cfg = await graph.aupdate_state(
                base_cfg,
                {
                    "outline": outline_override,
                    "outline_approved": True,
                    "skip_plan_interrupt": True,
                    "retry_count": 0,
                },
                as_node="plan",
            )
            target_ckpt = new_cfg.get("configurable", {}).get("checkpoint_id", checkpoint_id)
            run_cfg = {"configurable": {"thread_id": thread_id, "checkpoint_id": target_ckpt}}
        else:
            run_cfg = base_cfg

        yield _sse_pack(
            "session.replay_started",
            {"thread_id": thread_id, "from_checkpoint_id": checkpoint_id},
        )
        async for ev in self._execute_graph_stream(thread_id, None, config_override=run_cfg):
            yield ev

    async def _execute_graph_stream(
        self,
        thread_id: str,
        graph_input: Any,
        raw_query: str = "",
        config_override: dict[str, Any] | None = None,
    ) -> AsyncIterator[dict[str, str]]:
        t0 = time.perf_counter()
        first_token_ms: float | None = None
        graph = await agent_runtime.get_graph()
        config = config_override or {"configurable": {"thread_id": thread_id}}

        try:
            async for mode, chunk in graph.astream(
                graph_input,
                config=config,
                stream_mode=["custom", "updates"],
            ):
                if mode == "custom" and isinstance(chunk, dict):
                    ev_type = str(chunk.get("event", "custom"))
                    if first_token_ms is None and ev_type in ("node.complete", "report.delta"):
                        first_token_ms = round((time.perf_counter() - t0) * 1000, 2)
                    yield _sse_pack(ev_type, chunk)
                elif mode == "updates" and isinstance(chunk, dict):
                    for node_name in chunk.keys():
                        if node_name != "__interrupt__":
                            yield _sse_pack("state.updated", {"node": node_name})

            latest_cfg = {"configurable": {"thread_id": thread_id}}
            snap = await graph.aget_state(latest_cfg)
            vals = snap.values or {}
            ckpt_id = snap.config.get("configurable", {}).get("checkpoint_id", "")

            pending_interrupts: list[Any] = []
            for task in getattr(snap, "tasks", []) or []:
                for intr in getattr(task, "interrupts", []) or []:
                    pending_interrupts.append(getattr(intr, "value", intr))

            status = "completed"
            active_intr: dict[str, Any] | None = None
            if pending_interrupts:
                intr_obj = pending_interrupts[0]
                if isinstance(intr_obj, dict):
                    active_intr = intr_obj
                intr_type = active_intr.get("interrupt_type", "") if active_intr else ""
                status = (
                    "awaiting_clarification"
                    if intr_type == "clarification"
                    else "awaiting_outline_approval"
                )
                yield _sse_pack(
                    "hitl.interrupt",
                    {
                        "thread_id": thread_id,
                        "checkpoint_id": ckpt_id,
                        "status": status,
                        "interrupt": intr_obj,
                    },
                )

            total_ms = round((time.perf_counter() - t0) * 1000, 2)
            await self._persist_summary(
                thread_id=thread_id,
                vals=vals,
                raw_query_fallback=raw_query,
                status=status,
                checkpoint_id=ckpt_id,
                first_token_ms=first_token_ms,
                total_latency_ms=total_ms,
                pending_interrupt=active_intr,
            )

            yield _sse_pack(
                "done",
                {
                    "thread_id": thread_id,
                    "checkpoint_id": ckpt_id,
                    "status": status,
                    "total_latency_ms": total_ms,
                    "first_token_ms": first_token_ms,
                },
            )
        except Exception as exc:
            logger.exception("Error during LangGraph execution for %s", thread_id)
            yield _sse_pack("error", {"thread_id": thread_id, "message": str(exc)})

    async def _persist_summary(
        self,
        thread_id: str,
        vals: dict[str, Any],
        raw_query_fallback: str,
        status: str,
        checkpoint_id: str,
        first_token_ms: float | None,
        total_latency_ms: float,
        pending_interrupt: dict[str, Any] | None = None,
    ) -> None:
        c = vals.get("user_constraints") or {}
        outline = vals.get("outline") or {}
        # When paused at clarify interrupt(), node return dict hasn't committed yet;
        # read extracted_so_far from interrupt payload so sidebar shows actual city instead of "待定".
        intr_extracted = (pending_interrupt or {}).get("extracted_so_far") or {}
        intr_outline = (pending_interrupt or {}).get("outline") or {}

        val_rep = vals.get("validation_report") or {}
        traces = vals.get("node_traces") or []

        raw_q = vals.get("raw_query") or raw_query_fallback or "智能行程规划"
        dest = (
            c.get("destination")
            or outline.get("destination")
            or intr_outline.get("destination")
            or intr_extracted.get("destination")
            or "待定"
        )
        days = int(
            c.get("days")
            or outline.get("days")
            or intr_outline.get("days")
            or intr_extracted.get("days")
            or 2
        )
        budget = (
            c.get("budget_cny")
            or outline.get("budget_target_cny")
            or intr_outline.get("budget_target_cny")
            or intr_extracted.get("budget_cny")
        )
        title = outline.get("title") or intr_outline.get("title") or f"{dest} {days}日出行规划"

        total_tokens = sum(int(t.get("prompt_tokens", 0)) + int(t.get("completion_tokens", 0)) for t in traces)
        total_cost = round(sum(float(t.get("cost_usd", 0.0)) for t in traces), 6)
        passed = val_rep.get("passed") if val_rep else None

        await checkpointer_manager.save_session_summary(
            thread_id=thread_id,
            title=title,
            raw_query=raw_q,
            destination=dest,
            days=days,
            budget_cny=float(budget) if budget is not None else None,
            status=status,
            latest_checkpoint_id=checkpoint_id,
            constraint_passed=passed,
            total_tokens=total_tokens,
            total_cost_usd=total_cost,
            first_token_ms=first_token_ms,
            total_latency_ms=total_latency_ms,
            state_snapshot=vals,
        )

    async def get_trip_state(self, thread_id: str, checkpoint_id: str | None = None) -> dict[str, Any]:
        graph = await agent_runtime.get_graph()
        cfg: dict[str, Any] = {"configurable": {"thread_id": thread_id}}
        if checkpoint_id:
            cfg["configurable"]["checkpoint_id"] = checkpoint_id

        snap = await graph.aget_state(cfg)
        if not snap or not snap.values:
            return {}

        vals = snap.values
        pending_interrupts: list[Any] = []
        for task in getattr(snap, "tasks", []) or []:
            for intr in getattr(task, "interrupts", []) or []:
                pending_interrupts.append(getattr(intr, "value", intr))

        status = "completed"
        if pending_interrupts:
            intr_type = pending_interrupts[0].get("interrupt_type", "") if isinstance(pending_interrupts[0], dict) else ""
            status = "awaiting_clarification" if intr_type == "clarification" else "awaiting_outline_approval"
        elif snap.next:
            status = "running"

        return {
            "thread_id": thread_id,
            "checkpoint_id": snap.config.get("configurable", {}).get("checkpoint_id", ""),
            "status": status,
            "next_nodes": list(snap.next or []),
            "pending_interrupt": pending_interrupts[0] if pending_interrupts else None,
            "state": vals,
        }


trip_service = TripPlanningService()
