from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from app.agent.checkpointer import checkpointer_manager
from app.agent.graph import agent_runtime
from app.core.cache import cache_manager
from app.core.config import PROJECT_ROOT, settings
from app.mcp_server.client import mcp_client
from app.observability.langfuse_tracer import tracer
from app.rag.embeddings import embedding_service
from app.rag.pipeline import rag_pipeline
from app.rag.reranker import reranker_service
from app.rag.store import vector_store
from app.services.trip_service import trip_service

router = APIRouter(prefix="/api/v1")


class CreateTripRequest(BaseModel):
    query: str = Field(min_length=2, max_length=1000, description="模糊出行需求")
    thread_id: str | None = None
    auto_approve: bool = Field(default=False, description="是否跳过人工确认点")


class ResumeTripRequest(BaseModel):
    payload: dict[str, Any] | str


class ReplayCheckpointRequest(BaseModel):
    checkpoint_id: str
    outline_override: dict[str, Any] | None = None


class ChatFollowUpRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000, description="同会话追问或行程修改指令")


class KBSearchRequest(BaseModel):
    query: str
    city: str = ""
    top_n: int = Field(default=5, ge=1, le=15)


class KBIngestRequest(BaseModel):
    city: str
    title: str
    content: str
    tags: list[str] = Field(default_factory=list)


class MCPInvokeRequest(BaseModel):
    tool_name: Literal["amap_poi_search", "amap_route_plan", "weather_forecast", "intercity_ticket_query"]
    arguments: dict[str, Any] = Field(default_factory=dict)


class RuntimeConfigUpdate(BaseModel):
    llm_api_key: str | None = None
    llm_base_url: str | None = None
    llm_model: str | None = None
    llm_fast_model: str | None = None
    amap_api_key: str | None = None
    persist_to_env: bool = True


def _mask_secret(val: str) -> str:
    if not val:
        return ""
    if len(val) <= 8:
        return "****"
    return f"{val[:4]}...{val[-4:]}"


@router.get("/health")
async def get_system_health() -> dict[str, Any]:
    kb_count = await rag_pipeline.ensure_seeded()
    return {
        "status": "ok",
        "app_name": settings.app_name,
        "app_env": settings.app_env,
        "components": {
            "llm": {
                "configured": settings.has_llm_key,
                "base_url": settings.llm_base_url,
                "model": settings.llm_model,
                "fast_model": settings.llm_fast_model,
                "masked_key": _mask_secret(settings.llm_api_key),
            },
            "amap_mcp": {
                "configured": settings.has_amap_key,
                "provider": "amap_web_api" if settings.has_amap_key else "curated_city_catalog_fallback",
                "masked_key": _mask_secret(settings.amap_api_key),
            },
            "agentic_rag": {
                "kb_chunks": kb_count,
                "vector_store": vector_store.backend_name,
                "embedding": embedding_service.backend_name,
                "reranker": reranker_service.backend_name,
            },
            "checkpointer": {
                "backend": checkpointer_manager.backend_name,
            },
            "cache": cache_manager.stats,
            "langfuse": {
                "active": tracer.langfuse_active,
                "host": settings.langfuse_host,
            },
        },
    }


@router.post("/config/runtime")
async def update_runtime_config(req: RuntimeConfigUpdate) -> dict[str, Any]:
    """Local development helper to update API keys; disabled outside development mode."""
    if settings.app_env != "development":
        raise HTTPException(status_code=403, detail="Runtime key updates are disabled outside development environment")

    updates: dict[str, str] = {}
    if req.llm_api_key is not None and req.llm_api_key.strip():
        settings.llm_api_key = req.llm_api_key.strip()
        updates["LLM_API_KEY"] = settings.llm_api_key
    if req.llm_base_url is not None and req.llm_base_url.strip():
        settings.llm_base_url = req.llm_base_url.strip()
        updates["LLM_BASE_URL"] = settings.llm_base_url
    if req.llm_model is not None and req.llm_model.strip():
        settings.llm_model = req.llm_model.strip()
        updates["LLM_MODEL"] = settings.llm_model
    if req.llm_fast_model is not None and req.llm_fast_model.strip():
        settings.llm_fast_model = req.llm_fast_model.strip()
        updates["LLM_FAST_MODEL"] = settings.llm_fast_model
    if req.amap_api_key is not None and req.amap_api_key.strip():
        settings.amap_api_key = req.amap_api_key.strip()
        updates["AMAP_API_KEY"] = settings.amap_api_key

    if req.persist_to_env and updates:
        env_path = PROJECT_ROOT / ".env"
        example_path = PROJECT_ROOT / ".env.example"
        if env_path.exists():
            lines = env_path.read_text(encoding="utf-8").splitlines()
        elif example_path.exists():
            lines = example_path.read_text(encoding="utf-8").splitlines()
        else:
            lines = []

        remaining = dict(updates)
        new_lines: list[str] = []
        for line in lines:
            replaced = False
            for k, v in list(remaining.items()):
                if line.strip().startswith(f"{k}="):
                    new_lines.append(f'{k}="{v}"')
                    remaining.pop(k)
                    replaced = True
                    break
            if not replaced:
                new_lines.append(line)
        for k, v in remaining.items():
            new_lines.append(f'{k}="{v}"')
        env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

    return await get_system_health()


@router.post("/trips/stream")
async def stream_create_trip(
    req: CreateTripRequest,
    idempotency_key: str = Header(default="", alias="Idempotency-Key"),
) -> EventSourceResponse:
    generator = trip_service.stream_new_trip(
        raw_query=req.query,
        thread_id=req.thread_id,
        auto_approve=req.auto_approve,
        idempotency_key=idempotency_key,
    )
    return EventSourceResponse(generator)


@router.post("/trips/{thread_id}/resume")
async def stream_resume_trip(thread_id: str, req: ResumeTripRequest) -> EventSourceResponse:
    generator = trip_service.stream_resume_trip(thread_id=thread_id, resume_payload=req.payload)
    return EventSourceResponse(generator)


@router.post("/trips/{thread_id}/replay")
async def stream_replay_trip(thread_id: str, req: ReplayCheckpointRequest) -> EventSourceResponse:
    generator = trip_service.stream_replay_checkpoint(
        thread_id=thread_id,
        checkpoint_id=req.checkpoint_id,
        outline_override=req.outline_override,
    )
    return EventSourceResponse(generator)


@router.get("/trips/{thread_id}/events")
async def stream_attach_trip_events(thread_id: str) -> EventSourceResponse:
    """Re-attach to an in-flight background LangGraph run after browser refresh."""
    return EventSourceResponse(trip_service.stream_attach_active_run(thread_id))


@router.post("/trips/{thread_id}/continue")
async def stream_continue_trip(thread_id: str) -> EventSourceResponse:
    """Continue a stranded mid-pipeline checkpoint without losing completed steps."""
    return EventSourceResponse(trip_service.stream_continue_stranded_trip(thread_id))


@router.post("/trips/{thread_id}/chat")
async def stream_chat_trip_followup(thread_id: str, req: ChatFollowUpRequest) -> EventSourceResponse:
    """Multi-turn conversational Q&A and incremental itinerary modification in the active session."""
    return EventSourceResponse(trip_service.stream_chat_followup(thread_id=thread_id, user_message=req.message))


@router.get("/trips")
async def list_trip_sessions(limit: int = 30) -> dict[str, Any]:
    sessions = await checkpointer_manager.list_sessions(limit=limit)
    for item in sessions:
        tid = str(item.get("thread_id", ""))
        if trip_service.is_thread_running(tid):
            item["status"] = "running"
        elif item.get("status") == "running":
            item["status"] = "interrupted_mid_run"
    return {"items": sessions}


@router.delete("/trips/{thread_id}")
async def delete_trip_session(thread_id: str) -> dict[str, Any]:
    deleted = await trip_service.cancel_and_delete_trip(thread_id)
    return {"deleted": deleted, "thread_id": thread_id}


@router.delete("/trips")
async def clear_all_trip_sessions() -> dict[str, Any]:
    cleared = await trip_service.cancel_and_clear_all()
    return {"cleared": cleared}


@router.get("/trips/{thread_id}")
async def get_trip_detail(thread_id: str) -> dict[str, Any]:
    detail = await trip_service.get_trip_state(thread_id)
    if not detail:
        raise HTTPException(status_code=404, detail=f"Session {thread_id} not found")
    return detail


@router.get("/trips/{thread_id}/checkpoints")
async def list_trip_checkpoints(thread_id: str) -> dict[str, Any]:
    history = await agent_runtime.get_checkpoint_history(thread_id)
    return {"thread_id": thread_id, "checkpoints": history}


@router.get("/trips/{thread_id}/checkpoints/{checkpoint_id}")
async def inspect_checkpoint_snapshot(thread_id: str, checkpoint_id: str) -> dict[str, Any]:
    detail = await trip_service.get_trip_state(thread_id, checkpoint_id=checkpoint_id)
    if not detail:
        raise HTTPException(status_code=404, detail="Checkpoint not found")
    return detail


@router.post("/kb/search")
async def debug_kb_search(req: KBSearchRequest) -> dict[str, Any]:
    res = await rag_pipeline.search(
        query=req.query,
        city=req.city,
        top_n_rerank=req.top_n,
    )
    return res.model_dump()


@router.post("/kb/ingest")
async def ingest_custom_guide(req: KBIngestRequest) -> dict[str, Any]:
    added = await rag_pipeline.ingest_markdown_document(
        city=req.city,
        title=req.title,
        markdown_content=req.content,
        tags=req.tags,
    )
    return {"ingested_chunks": added, "total_chunks": await vector_store.count()}


@router.get("/mcp/tools")
async def list_mcp_tools() -> dict[str, Any]:
    return {"server": "SmartTravelMCP", "tools": mcp_client.list_tool_specs()}


@router.post("/mcp/invoke")
async def invoke_mcp_tool_debug(req: MCPInvokeRequest) -> dict[str, Any]:
    args = req.arguments
    if req.tool_name == "amap_poi_search":
        res = await mcp_client.search_pois(
            city=str(args.get("city", "杭州")),
            keywords=str(args.get("keywords", "景点")),
            exclude_monday_closed=bool(args.get("exclude_monday_closed", False)),
            limit=int(args.get("limit", 6)),
        )
        return res.model_dump()
    if req.tool_name == "amap_route_plan":
        res = await mcp_client.plan_route(
            city=str(args.get("city", "杭州")),
            origin_name=str(args.get("origin_name", "断桥残雪")),
            destination_name=str(args.get("destination_name", "雷峰塔")),
            mode=args.get("mode", "transit"),
        )
        return res.model_dump()
    if req.tool_name == "weather_forecast":
        res = await mcp_client.get_weather(
            city=str(args.get("city", "杭州")),
            start_date=str(args.get("start_date", "")),
            days=int(args.get("days", 2)),
        )
        return res.model_dump()
    res = await mcp_client.query_tickets(
        origin=str(args.get("origin", "上海")),
        destination=str(args.get("destination", "杭州")),
        travel_date=str(args.get("travel_date", "")),
    )
    return res.model_dump()
