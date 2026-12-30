from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field

from app.agent.nodes.clarify import _finalize_defaults, _rule_extract_constraints
from app.core.llm import llm_gateway
from app.mcp_server.client import mcp_client
from app.rag.embeddings import embedding_service
from app.rag.store import vector_store
from app.schemas.domain import EvidenceItem, StructuredItinerary, resolve_upcoming_saturday


class SinglePassLLMPlanOutput(BaseModel):
    itinerary: StructuredItinerary
    report_markdown: str = Field(
        description="简明 Markdown 行程报告（250~400字，列出每日核心景点、时间、门票及费用汇总；若有参考资料请在对应句子标注 [1][2] 引用角标）"
    )


@dataclass
class BaselineRunResult:
    mode: str
    itinerary: StructuredItinerary
    report_markdown: str
    evidences: dict[str, EvidenceItem]
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float


async def run_direct_llm_baseline(query: str) -> BaselineRunResult:
    """Baseline 1 (`direct_llm`): Single-prompt generation using the same configured LLM
    without external tools, RAG context, or validator loop.
    """
    if not llm_gateway.is_configured:
        raise RuntimeError("LLM baseline requires LLM_API_KEY in .env")

    t0 = time.perf_counter()
    upcoming_sat = resolve_upcoming_saturday().isoformat()
    sys_prompt = (
        "你是一位中国城市旅游规划师。请根据用户的出行需求制定详细旅行方案，"
        "输出结构化行程数据 `itinerary`（包含每日日期、星期、景点、起止时间、游玩时长、门票价格、开放时间、市内交通耗时与费用、餐饮住宿预算、跨城交通）"
        "以及简明的 Markdown 行程报告 `report_markdown`（控制在 300~400 字以内，不要重复罗列）。\n"
        f"日期约定：若用户仅提到'周末'，默认从最近周六（{upcoming_sat}）起算；若提到'周日周一'，从对应周日起算。"
    )
    parsed, metrics = await llm_gateway.generate_structured(
        SinglePassLLMPlanOutput,
        sys_prompt,
        f"用户出行需求：{query}",
        fast=False,
        max_tokens=8192,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    return BaselineRunResult(
        mode="direct_llm",
        itinerary=parsed.itinerary,
        report_markdown=parsed.report_markdown,
        evidences={},
        latency_ms=elapsed_ms,
        prompt_tokens=metrics.prompt_tokens,
        completion_tokens=metrics.completion_tokens,
        cost_usd=metrics.cost_usd,
    )


async def run_rag_no_validator_baseline(query: str) -> BaselineRunResult:
    """Baseline 2 (`rag_no_validator`): Single-pass LLM provided with basic POI lookup and
    top-3 vector chunks, without hybrid BM25+reranker or deterministic validator self-repair.
    """
    if not llm_gateway.is_configured:
        raise RuntimeError("Ablation baseline requires LLM_API_KEY in .env")

    t0 = time.perf_counter()
    rough_c = _finalize_defaults(_rule_extract_constraints(query))

    q_emb = await embedding_service.embed_query(query)
    vec_hits, poi_env, ticket_env = await asyncio.gather(
        vector_store.vector_search(q_emb, top_k=3, city=rough_c.destination),
        mcp_client.search_pois(city=rough_c.destination, keywords="景点", limit=6),
        mcp_client.query_tickets(origin=rough_c.origin, destination=rough_c.destination),
    )

    evidences: dict[str, EvidenceItem] = {}
    idx_counter = 1
    for p in poi_env.data.items:
        eid = f"POI-{idx_counter:02d}"
        evidences[eid] = EvidenceItem(
            evidence_id=eid,
            citation_index=idx_counter,
            source_type="amap_poi",
            source_name=f"POI({poi_env.provider})",
            title=p.name,
            snippet=f"门票:{p.ticket_cost_cny}元 | 开放:{p.opening_hours} | 建议时长:{p.suggested_visit_minutes}分钟 | {p.highlights}",
            structured_data=p.model_dump(),
        )
        idx_counter += 1

    if not ticket_env.data.same_city and ticket_env.data.recommended:
        tk = ticket_env.data.recommended
        eid = "TICKET-01"
        evidences[eid] = EvidenceItem(
            evidence_id=eid,
            citation_index=idx_counter,
            source_type="ticket",
            source_name="intercity_ticket",
            title=f"{rough_c.origin}-{rough_c.destination}高铁",
            snippet=f"{tk.train_no}/{tk.return_train_no} 单程{tk.one_way_price_cny}元 往返{tk.round_trip_price_cny}元 历时{tk.duration_minutes}分钟",
            structured_data=tk.model_dump(),
        )
        idx_counter += 1

    for d_i, (chunk, score) in enumerate(vec_hits, start=1):
        eid = f"DOC-{d_i:02d}"
        evidences[eid] = EvidenceItem(
            evidence_id=eid,
            citation_index=idx_counter,
            source_type="rag_kb",
            source_name=chunk.title,
            title=f"{chunk.city} · {chunk.section}",
            snippet=chunk.content[:360],
            score=round(score, 4),
        )
        idx_counter += 1

    ref_context: list[dict[str, Any]] = [
        {
            "citation": f"[{ev.citation_index}]",
            "evidence_id": ev.evidence_id,
            "title": ev.title,
            "content": ev.snippet,
        }
        for ev in evidences.values()
    ]

    sys_prompt = (
        "你是一位城市旅游规划助手。请参考下方检索资料，一次性生成结构化行程 `itinerary` 与带 `[1][2]` 引用角标的 `report_markdown`。\n"
        f"默认周六基准日期：{resolve_upcoming_saturday().isoformat()}。请在 stop.evidence_ids 中填入所用资料的 evidence_id。"
    )
    user_prompt = (
        f"用户出行需求：{query}\n\n"
        f"参考检索资料：\n{json.dumps(ref_context, ensure_ascii=False, indent=2)}"
    )
    parsed, metrics = await llm_gateway.generate_structured(
        SinglePassLLMPlanOutput,
        sys_prompt,
        user_prompt,
        fast=False,
        max_tokens=8192,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    return BaselineRunResult(
        mode="rag_no_validator",
        itinerary=parsed.itinerary,
        report_markdown=parsed.report_markdown,
        evidences=evidences,
        latency_ms=elapsed_ms,
        prompt_tokens=metrics.prompt_tokens,
        completion_tokens=metrics.completion_tokens,
        cost_usd=metrics.cost_usd,
    )
