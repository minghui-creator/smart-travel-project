from __future__ import annotations

import logging

from app.core.cache import cache_manager
from app.core.llm import llm_gateway
from app.rag.schemas import QueryRewriteOutput
from app.schemas.domain import TripOutline, UserConstraints

logger = logging.getLogger(__name__)


class AgenticQueryRewriter:
    """Decompose ambiguous travel prompt into orthogonal sub-queries for dual-path retrieval."""

    async def rewrite(
        self,
        raw_query: str,
        constraints: UserConstraints | None = None,
        outline: TripOutline | None = None,
    ) -> list[str]:
        city = (constraints.destination if constraints else "") or (outline.destination if outline else "")
        must_pois = list(constraints.must_visit) if constraints else []
        if outline:
            for d in outline.daily_outlines:
                for p in d.candidate_pois:
                    if p not in must_pois:
                        must_pois.append(p)

        cache_key = cache_manager.build_key(
            "rag_rewrite",
            {"q": raw_query, "city": city, "pois": must_pois[:6]},
        )
        cached = await cache_manager.get_json(cache_key)
        if cached and isinstance(cached, list):
            return cached

        queries = await self._compute_rewrites(raw_query, city, must_pois, constraints)
        await cache_manager.set_json(cache_key, queries, ttl_seconds=3600)
        return queries

    async def _compute_rewrites(
        self,
        raw_query: str,
        city: str,
        pois: list[str],
        constraints: UserConstraints | None,
    ) -> list[str]:
        if llm_gateway.is_configured:
            try:
                sys_prompt = (
                    "你是旅游攻略检索 Query 改写模块。请将用户的模糊出行需求和候选景点，"
                    "拆解改写为 3 条互补的中文检索查询：\n"
                    "1. 核心景点开放时间、门票价格、周一闭馆及预约要求；\n"
                    "2. 符合节奏偏好的片区顺路串联与游玩时长参考；\n"
                    "3. 住宿片区均价、特色餐饮人均预算与常见避坑提示。"
                )
                user_ctx = (
                    f"原始请求：{raw_query}\n"
                    f"目的地：{city or '未定'}\n"
                    f"候选景点：{', '.join(pois[:6]) or '待推荐'}\n"
                    f"预算：{constraints.budget_cny if constraints else '不限'} 元 | "
                    f"节奏：{constraints.pace if constraints else 'relaxed'}"
                )
                out, _ = await llm_gateway.generate_structured(
                    QueryRewriteOutput,
                    sys_prompt,
                    user_ctx,
                    fast=True,
                )
                if out.rewritten_queries:
                    return out.rewritten_queries[:4]
            except Exception as exc:
                logger.warning("LLM query rewrite failed (%s); using template expansion.", exc)

        poi_str = " ".join(pois[:4]) if pois else ""
        prefix = city or raw_query[:12]
        pace_kw = "慢游 不赶路 片区串联" if (not constraints or constraints.pace == "relaxed") else "经典路线 时长"
        budget_kw = (
            f"住宿 餐饮 {int(constraints.budget_cny)}元 预算拆解"
            if (constraints and constraints.budget_cny)
            else "住宿片区 美食人均 避坑"
        )

        rewritten = [
            f"{prefix} {poi_str} 开放时间 门票 周一闭馆 预约".strip(),
            f"{prefix} {poi_str} {pace_kw} 游玩时长 交通".strip(),
            f"{prefix} {budget_kw}".strip(),
        ]
        if raw_query.strip() not in rewritten:
            rewritten.insert(0, raw_query.strip())
        return rewritten[:4]


query_rewriter = AgenticQueryRewriter()
