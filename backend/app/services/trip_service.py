from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Literal

from langgraph.types import Command
from pydantic import BaseModel, Field

from app.agent.checkpointer import checkpointer_manager
from app.agent.graph import agent_runtime
from app.core.cache import cache_manager
from app.core.llm import llm_gateway
from app.mcp_server.client import mcp_client
from app.rag.pipeline import rag_pipeline
from app.schemas.domain import UserConstraints, parse_natural_date_and_days

logger = logging.getLogger(__name__)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class FollowUpIntentDecision(BaseModel):
    action: Literal["qa", "modify_itinerary"] = Field(
        description="若用户只是提问咨询（如'还有其他景点吗''当地吃什么不踩雷''穿什么衣服'）选 qa；若用户要求修改/替换行程中的景点、天数、预算、出发地或日期，选 modify_itinerary"
    )
    poi_search_keywords: str = Field(
        default="",
        description="若需向高德补充检索当地景点或特色区域，给出简短关键词（如'栈桥 八大关'或'海鲜市场 美食街'）",
    )
    modification_summary: str = Field(
        default="",
        description="当 action=='modify_itinerary' 时，用一句话概括用户的修改指令",
    )
    updated_destination: str = ""
    updated_origin: str = ""
    updated_days: int = 0
    updated_budget_cny: float = 0.0
    must_visit_add: list[str] = Field(default_factory=list)
    avoid_add: list[str] = Field(default_factory=list)


def _sse_pack(event_name: str, data: dict[str, Any]) -> dict[str, str]:
    return {
        "event": event_name,
        "data": json.dumps(data, ensure_ascii=False, default=str),
    }


class _ActiveRunBuffer:
    """Replayable async pub/sub event buffer decoupling LangGraph execution from HTTP SSE disconnects."""

    def __init__(self, thread_id: str) -> None:
        self.thread_id = thread_id
        self.events: list[dict[str, str]] = []
        self.condition = asyncio.Condition()
        self.finished: bool = False
        self.task: asyncio.Task[None] | None = None

    async def publish(self, ev: dict[str, str]) -> None:
        async with self.condition:
            self.events.append(ev)
            self.condition.notify_all()

    async def mark_done(self) -> None:
        async with self.condition:
            self.finished = True
            self.condition.notify_all()

    async def subscribe(self, start_index: int = 0) -> AsyncIterator[dict[str, str]]:
        idx = start_index
        while True:
            async with self.condition:
                while idx >= len(self.events) and not self.finished:
                    await self.condition.wait()
                batch = self.events[idx:]
                idx = len(self.events)
                is_done = self.finished
            for item in batch:
                yield item
            if is_done and idx >= len(self.events):
                break


class TripPlanningService:
    """Bridges FastAPI SSE endpoints with background-resilient 5-node LangGraph StateGraph runs."""

    def __init__(self) -> None:
        self._active_runs: dict[str, _ActiveRunBuffer] = {}

    def is_thread_running(self, thread_id: str) -> bool:
        buf = self._active_runs.get(thread_id)
        return bool(buf and not buf.finished and buf.task and not buf.task.done())

    async def cancel_and_delete_trip(self, thread_id: str) -> bool:
        buf = self._active_runs.pop(thread_id, None)
        if buf and buf.task and not buf.task.done():
            buf.task.cancel()
            await buf.mark_done()
        return await checkpointer_manager.delete_session(thread_id)

    async def cancel_and_clear_all(self) -> int:
        for tid in list(self._active_runs.keys()):
            buf = self._active_runs.pop(tid, None)
            if buf and buf.task and not buf.task.done():
                buf.task.cancel()
                await buf.mark_done()
        return await checkpointer_manager.clear_all_sessions()

    def _start_background_graph_run(
        self,
        thread_id: str,
        initial_events: list[dict[str, str]],
        graph_input: Any,
        raw_query: str = "",
        config_override: dict[str, Any] | None = None,
    ) -> _ActiveRunBuffer:
        prev = self._active_runs.get(thread_id)
        if prev and prev.task and not prev.task.done():
            return prev

        buf = _ActiveRunBuffer(thread_id)
        buf.events.extend(initial_events)
        self._active_runs[thread_id] = buf
        buf.task = asyncio.create_task(
            self._run_graph_worker(
                buf=buf,
                thread_id=thread_id,
                graph_input=graph_input,
                raw_query=raw_query,
                config_override=config_override,
            )
        )
        return buf

    async def stream_attach_active_run(self, thread_id: str) -> AsyncIterator[dict[str, str]]:
        buf = self._active_runs.get(thread_id)
        if buf is None:
            detail = await self.get_trip_state(thread_id)
            yield _sse_pack("done", {"thread_id": thread_id, "status": detail.get("status", "completed")})
            return
        async for ev in buf.subscribe(start_index=0):
            yield ev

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
        first_user_msg = {
            "id": f"msg_{uuid.uuid4().hex[:8]}",
            "role": "user",
            "kind": "initial_query",
            "content": raw_query.strip(),
            "timestamp": _now_iso(),
        }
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
            "chat_messages": [first_user_msg],
        }

        if idempotency_key:
            await cache_manager.save_idempotency(idempotency_key, {"thread_id": tid, "query": raw_query})

        await checkpointer_manager.save_session_summary(
            thread_id=tid,
            title="正在解析出行需求...",
            raw_query=raw_query.strip(),
            destination="解析中",
            days=2,
            budget_cny=None,
            status="running",
            state_snapshot=initial_state,
        )

        buf = self._start_background_graph_run(
            thread_id=tid,
            initial_events=[_sse_pack("session.created", {"thread_id": tid, "raw_query": raw_query})],
            graph_input=initial_state,
            raw_query=raw_query,
        )
        async for ev in buf.subscribe():
            yield ev

    async def stream_resume_trip(
        self,
        thread_id: str,
        resume_payload: dict[str, Any] | str,
    ) -> AsyncIterator[dict[str, str]]:
        cmd = Command(resume=resume_payload)
        buf = self._start_background_graph_run(
            thread_id=thread_id,
            initial_events=[_sse_pack("session.resumed", {"thread_id": thread_id})],
            graph_input=cmd,
        )
        async for ev in buf.subscribe():
            yield ev

    async def stream_continue_stranded_trip(self, thread_id: str) -> AsyncIterator[dict[str, str]]:
        """Continue a mid-pipeline trip whose next_nodes remain unfinished (e.g. after server restart)."""
        if self.is_thread_running(thread_id):
            async for ev in self.stream_attach_active_run(thread_id):
                yield ev
            return

        buf = self._start_background_graph_run(
            thread_id=thread_id,
            initial_events=[_sse_pack("session.resumed", {"thread_id": thread_id, "continued": True})],
            graph_input=None,
        )
        async for ev in buf.subscribe():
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

        buf = self._start_background_graph_run(
            thread_id=thread_id,
            initial_events=[
                _sse_pack(
                    "session.replay_started",
                    {"thread_id": thread_id, "from_checkpoint_id": checkpoint_id},
                )
            ],
            graph_input=None,
            config_override=run_cfg,
        )
        async for ev in buf.subscribe():
            yield ev

    async def stream_chat_followup(
        self,
        thread_id: str,
        user_message: str,
    ) -> AsyncIterator[dict[str, str]]:
        """Handle continuous multi-turn Q&A or conversational itinerary modification in the same session."""
        msg_clean = user_message.strip()
        user_msg_obj = {
            "id": f"msg_{uuid.uuid4().hex[:8]}",
            "role": "user",
            "kind": "followup",
            "content": msg_clean,
            "timestamp": _now_iso(),
        }
        buf = _ActiveRunBuffer(thread_id)
        buf.events.append(_sse_pack("chat.user_message", {"thread_id": thread_id, "message": user_msg_obj}))
        self._active_runs[thread_id] = buf
        buf.task = asyncio.create_task(
            self._run_chat_followup_worker(buf=buf, thread_id=thread_id, user_msg_obj=user_msg_obj)
        )
        async for ev in buf.subscribe():
            yield ev

    async def _run_chat_followup_worker(
        self,
        buf: _ActiveRunBuffer,
        thread_id: str,
        user_msg_obj: dict[str, Any],
    ) -> None:
        t0 = time.perf_counter()
        graph = await agent_runtime.get_graph()
        cfg = {"configurable": {"thread_id": thread_id}}
        try:
            snap = await graph.aget_state(cfg)
            vals = dict(snap.values or {})
            history_msgs = list(vals.get("chat_messages") or [])
            if not history_msgs and vals.get("raw_query"):
                history_msgs.append(
                    {
                        "id": "msg_init",
                        "role": "user",
                        "kind": "initial_query",
                        "content": str(vals.get("raw_query")),
                        "timestamp": _now_iso(),
                    }
                )
                if vals.get("final_report_markdown"):
                    history_msgs.append(
                        {
                            "id": "msg_report_init",
                            "role": "assistant",
                            "kind": "itinerary_report",
                            "content": str(vals.get("final_report_markdown")),
                            "timestamp": _now_iso(),
                        }
                    )

            history_msgs.append(user_msg_obj)
            await graph.aupdate_state(cfg, {"chat_messages": history_msgs})

            user_text = str(user_msg_obj["content"])
            constraints = UserConstraints.model_validate(vals.get("user_constraints") or {})
            current_outline = vals.get("outline") or {}
            current_report = str(vals.get("final_report_markdown") or "")

            # Decide whether user is asking a consultation question (qa) or requesting an itinerary change
            mod_keywords = ("换成", "改成", "改为", "加一天", "多玩", "少玩", "删掉", "去掉", "不想去", "重新规划", "调整行程", "修改", "重排", "预算改")
            decision = FollowUpIntentDecision(
                action="modify_itinerary" if any(k in user_text for k in mod_keywords) else "qa",
                poi_search_keywords=user_text[:20],
                modification_summary=user_text,
            )
            if llm_gateway.is_configured:
                try:
                    recent_dialogue = "\n".join(
                        f"{m['role']}: {str(m.get('content', ''))[:300]}" for m in history_msgs[-5:]
                    )
                    dec_sys = (
                        "你是旅行规划会话路由器。判断用户最新一句话是：\n"
                        "- `qa`：追问咨询（例如询问还有没有其他景点推荐、美食防坑、穿衣天气、交通细节对比，不需要推翻重排整份行程表）；\n"
                        "- `modify_itinerary`：明确要求修改/替换行程中的景点、增减天数、改预算、改出发地或重新排期。"
                    )
                    dec_user = (
                        f"当前行程约束：{constraints.model_dump_json()}\n"
                        f"当前大纲摘要：{json.dumps(current_outline, ensure_ascii=False)[:800]}\n"
                        f"最近对话：\n{recent_dialogue}\n"
                        f"用户最新消息：{user_text}"
                    )
                    decision, _ = await llm_gateway.generate_structured(
                        FollowUpIntentDecision,
                        dec_sys,
                        dec_user,
                        fast=True,
                    )
                except Exception:
                    pass

            asst_msg_id = f"msg_{uuid.uuid4().hex[:8]}"

            if decision.action == "qa":
                await buf.publish(
                    _sse_pack("chat.start", {"msg_id": asst_msg_id, "kind": "qa"})
                )
                dest = constraints.destination or "杭州"
                kw = decision.poi_search_keywords.strip() or "特色景点 口碑美食"
                poi_env, rag_resp = await asyncio.gather(
                    mcp_client.search_pois(city=dest, keywords=kw, limit=8),
                    rag_pipeline.search(query=f"{dest} {user_text}", city=dest, top_n_rerank=3),
                )
                live_poi_text = "\n".join(
                    f"- {p.name}（{p.category}，地址：{p.address}，门票：{p.ticket_cost_cny}元，开放：{p.opening_hours}，{p.highlights}）"
                    for p in poi_env.data.items[:8]
                )
                rag_text = "\n".join(
                    f"- 【{r.chunk.section}】{r.chunk.content[:260]}" for r in rag_resp.results
                )

                if llm_gateway.is_configured:
                    reasoning_triggers = ("为什么", "对比", "比较", "哪个更", "怎么选", "纠结", "取舍", "分析", "优缺点")
                    needs_deep_thinking = any(k in user_text for k in reasoning_triggers)
                    qa_sys = (
                        f"你是贴心、懂当地门道的旅行规划顾问。当前正在为用户解答关于【{dest}】行程的追问。\n"
                        "请直接、自然、有条理地回答用户问题（推荐具体地点、顺路片区、特色美食或避坑贴士），"
                        "结合高德实况检索结果与当前已规划行程给出实用建议，语气像真人朋友聊天，不要堆砌空洞套话。"
                    )
                    qa_user = (
                        f"当前已规划行程概要：\n{current_report[:1600]}\n\n"
                        f"高德实况补充检索（{dest}）：\n{live_poi_text or '暂无额外条目'}\n\n"
                        f"本地攻略参考：\n{rag_text or '暂无本地攻略条目'}\n\n"
                        f"用户追问：{user_text}"
                    )
                    stream_iter, _ = await llm_gateway.stream_markdown(
                        qa_sys,
                        qa_user,
                        fast=False,
                        max_tokens=2400 if needs_deep_thinking else 1200,
                        enable_thinking=needs_deep_thinking,
                    )
                    chunks: list[str] = []
                    async for delta in stream_iter:
                        chunks.append(delta)
                        await buf.publish(
                            _sse_pack("chat.delta", {"msg_id": asst_msg_id, "kind": "qa", "delta": delta})
                        )
                    answer_md = "".join(chunks).strip()
                else:
                    answer_md = f"为你补充检索到【{dest}】其他热门去处：\n{live_poi_text}"
                    await buf.publish(
                        _sse_pack("chat.delta", {"msg_id": asst_msg_id, "kind": "qa", "delta": answer_md})
                    )

                asst_obj = {
                    "id": asst_msg_id,
                    "role": "assistant",
                    "kind": "qa",
                    "content": answer_md,
                    "timestamp": _now_iso(),
                }
                history_msgs.append(asst_obj)
                await graph.aupdate_state(cfg, {"chat_messages": history_msgs})
                latest_snap = await graph.aget_state(cfg)
                await self._persist_summary(
                    thread_id=thread_id,
                    vals=latest_snap.values or {},
                    raw_query_fallback=str(vals.get("raw_query") or ""),
                    status="completed",
                    checkpoint_id=latest_snap.config.get("configurable", {}).get("checkpoint_id", ""),
                    first_token_ms=None,
                    total_latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                )
                await buf.publish(
                    _sse_pack("done", {"thread_id": thread_id, "status": "completed", "chat_kind": "qa"})
                )
                return

            # Otherwise: `modify_itinerary` — update constraints & re-run plan -> retrieve -> validate -> report!
            new_c = constraints.model_copy(deep=True)
            if decision.updated_destination.strip():
                new_c.destination = decision.updated_destination.strip()
            if decision.updated_origin.strip():
                new_c.origin = decision.updated_origin.strip()
            det_d, det_days, locked = parse_natural_date_and_days(user_text)
            if locked and det_d:
                new_c.start_date = det_d
            if decision.updated_days > 0:
                new_c.days = decision.updated_days
            elif det_days > 0:
                new_c.days = det_days
            if decision.updated_budget_cny > 0:
                new_c.budget_cny = decision.updated_budget_cny
            for mv in decision.must_visit_add:
                if mv and mv not in new_c.must_visit:
                    new_c.must_visit.append(mv)
            for av in decision.avoid_add:
                if av and av not in new_c.avoid:
                    new_c.avoid.append(av)

            combined_query = f"{vals.get('raw_query', '')}（补充修改要求：{user_text}）"
            await graph.aupdate_state(
                cfg,
                {
                    "raw_query": combined_query,
                    "user_constraints": new_c.model_dump(),
                    "auto_approve": True,
                    "skip_plan_interrupt": True,
                    "outline_approved": False,
                    "retry_count": 0,
                    "node_traces": [],
                    "validation_report": {
                        "repair_instructions": decision.modification_summary or user_text,
                        "violations": [],
                    },
                    "chat_messages": history_msgs,
                },
                as_node="clarify",
            )
            await self._run_graph_worker(
                buf=buf,
                thread_id=thread_id,
                graph_input=None,
                raw_query=combined_query,
                is_followup_modification=True,
            )
        except Exception as exc:
            logger.exception("Chat follow-up failed for %s", thread_id)
            await buf.publish(_sse_pack("error", {"thread_id": thread_id, "message": str(exc)}))
        finally:
            if not buf.finished:
                await buf.mark_done()
                async def _cleanup_chat_buf() -> None:
                    await asyncio.sleep(5.0)
                    if self._active_runs.get(thread_id) is buf:
                        self._active_runs.pop(thread_id, None)
                asyncio.create_task(_cleanup_chat_buf())

    async def _run_graph_worker(
        self,
        buf: _ActiveRunBuffer,
        thread_id: str,
        graph_input: Any,
        raw_query: str = "",
        config_override: dict[str, Any] | None = None,
        is_followup_modification: bool = False,
    ) -> None:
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
                    await buf.publish(_sse_pack(ev_type, chunk))
                elif mode == "updates" and isinstance(chunk, dict):
                    for node_name in chunk.keys():
                        if node_name != "__interrupt__":
                            await buf.publish(_sse_pack("state.updated", {"node": node_name}))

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
                await buf.publish(
                    _sse_pack(
                        "hitl.interrupt",
                        {
                            "thread_id": thread_id,
                            "checkpoint_id": ckpt_id,
                            "status": status,
                            "interrupt": intr_obj,
                        },
                    )
                )

            if status == "completed" and vals.get("final_report_markdown"):
                report_text = str(vals["final_report_markdown"])
                existing_msgs = list(vals.get("chat_messages") or [])
                if not existing_msgs and (vals.get("raw_query") or raw_query):
                    existing_msgs.append(
                        {
                            "id": f"msg_{uuid.uuid4().hex[:8]}",
                            "role": "user",
                            "kind": "initial_query",
                            "content": str(vals.get("raw_query") or raw_query),
                            "timestamp": _now_iso(),
                        }
                    )
                msg_kind = "itinerary_update" if is_followup_modification else "itinerary_report"
                # Avoid duplicate consecutive report entry on idempotent reload
                if not existing_msgs or existing_msgs[-1].get("content") != report_text:
                    existing_msgs.append(
                        {
                            "id": f"msg_{uuid.uuid4().hex[:8]}",
                            "role": "assistant",
                            "kind": msg_kind,
                            "content": report_text,
                            "timestamp": _now_iso(),
                        }
                    )
                    await graph.aupdate_state(latest_cfg, {"chat_messages": existing_msgs})
                    vals = dict(vals)
                    vals["chat_messages"] = existing_msgs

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

            await buf.publish(
                _sse_pack(
                    "done",
                    {
                        "thread_id": thread_id,
                        "checkpoint_id": ckpt_id,
                        "status": status,
                        "total_latency_ms": total_ms,
                        "first_token_ms": first_token_ms,
                    },
                )
            )
        except asyncio.CancelledError:
            logger.info("Cancelled active LangGraph run for %s", thread_id)
        except Exception as exc:
            logger.exception("Error during LangGraph execution for %s", thread_id)
            await buf.publish(_sse_pack("error", {"thread_id": thread_id, "message": str(exc)}))
        finally:
            await buf.mark_done()
            # Keep finished buffer briefly (5s) for immediate reconnects, then clean up
            async def _delayed_cleanup() -> None:
                await asyncio.sleep(5.0)
                if self._active_runs.get(thread_id) is buf:
                    self._active_runs.pop(thread_id, None)

            asyncio.create_task(_delayed_cleanup())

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

        live_running = self.is_thread_running(thread_id) and not checkpoint_id
        status = "completed"
        if live_running:
            status = "running"
        elif pending_interrupts:
            intr_type = pending_interrupts[0].get("interrupt_type", "") if isinstance(pending_interrupts[0], dict) else ""
            status = "awaiting_clarification" if intr_type == "clarification" else "awaiting_outline_approval"
        elif snap.next:
            status = "interrupted_mid_run"

        return {
            "thread_id": thread_id,
            "checkpoint_id": snap.config.get("configurable", {}).get("checkpoint_id", ""),
            "status": status,
            "active_stream": live_running,
            "next_nodes": list(snap.next or []),
            "pending_interrupt": pending_interrupts[0] if pending_interrupts else None,
            "state": vals,
        }


trip_service = TripPlanningService()
