from __future__ import annotations

import time
from datetime import date, timedelta
from typing import Any

from langgraph.types import interrupt

from app.agent.nodes.clarify import safe_emit
from app.agent.state import TravelAgentState
from app.core.cache import cache_manager
from app.core.llm import llm_gateway
from app.mcp_server.catalog import get_city_catalog, load_fallback_catalog
from app.observability.langfuse_tracer import tracer
from app.schemas.domain import BudgetAllocation, DayOutline, TripOutline, UserConstraints
from app.validators.schedule_validator import PACE_LIMIT_MINUTES, WEEKDAY_NAMES_CN


def _estimate_intercity_roundtrip(origin: str, destination: str) -> float:
    if not origin or origin == destination:
        return 0.0
    routes = load_fallback_catalog().get("intercity_routes", {})
    key = f"{origin}-{destination}"
    rev = f"{destination}-{origin}"
    if key in routes:
        return round(float(routes[key]["price_cny"]) * 2, 1)
    if rev in routes:
        return round(float(routes[rev]["price_cny"]) * 2, 1)
    return 220.0


def _build_deterministic_outline(
    c: UserConstraints,
    repair_hint: str = "",
) -> TripOutline:
    city_cat = get_city_catalog(c.destination) or {}
    raw_pois = list(city_cat.get("pois", []))
    base_date = date.fromisoformat(c.start_date)
    max_hours = round(PACE_LIMIT_MINUTES.get(c.pace, 390) / 60.0, 1)

    intercity_cost = _estimate_intercity_roundtrip(c.origin, c.destination)
    budget = c.budget_cny or 1000.0
    remaining = max(100.0, budget - intercity_cost)
    nights = max(0, c.days - 1)

    default_hotel = float(city_cat.get("hotel_avg_cny", 240.0)) * nights
    hotel_budget = min(default_hotel, round(remaining * 0.42, 0)) if nights > 0 else 0.0
    dining_budget = min(float(city_cat.get("daily_meal_cny", 105.0)) * c.days, round(remaining * 0.30, 0))
    transit_budget = round(20.0 * c.days, 0)
    ticket_budget = max(0.0, round(remaining - hotel_budget - dining_budget - transit_budget, 0))

    stops_per_day = 2 if c.pace == "relaxed" else (3 if c.pace == "moderate" else 4)
    used_ids: set[str] = set()
    daily_outlines: list[DayOutline] = []

    for d_idx in range(1, c.days + 1):
        cur_date = base_date + timedelta(days=d_idx - 1)
        wd = cur_date.weekday()
        wd_cn = WEEKDAY_NAMES_CN[wd]

        day_candidates: list[str] = []
        areas: list[str] = []

        for mv in c.must_visit:
            matched = next(
                (p for p in raw_pois if (mv in p["name"] or p["name"] in mv) and p["id"] not in used_ids),
                None,
            )
            if matched and wd not in matched.get("closed_weekdays", []):
                day_candidates.append(matched["name"])
                used_ids.add(matched["id"])
                if matched.get("area") and matched["area"] not in areas:
                    areas.append(matched["area"])
                if len(day_candidates) >= stops_per_day:
                    break

        for p in raw_pois:
            if len(day_candidates) >= stops_per_day:
                break
            if p["id"] in used_ids or wd in p.get("closed_weekdays", []):
                continue
            if ticket_budget < 60 and float(p.get("ticket_cost_cny", 0)) > 50:
                continue
            day_candidates.append(p["name"])
            used_ids.add(p["id"])
            if p.get("area") and p["area"] not in areas:
                areas.append(p["area"])

        if not day_candidates:
            day_candidates = [f"{c.destination}历史文化街区", f"{c.destination}城市滨水公园"]
            areas = [f"{c.destination}核心城区"]

        theme_area = " · ".join(areas[:2]) if areas else f"{c.destination}核心片区"
        note = "周一自动规避闭馆场馆" if wd == 0 else "同片区就近串联，预留弹性休息时间"
        daily_outlines.append(
            DayOutline(
                day_index=d_idx,
                date_str=cur_date.isoformat(),
                weekday_cn=wd_cn,
                theme=f"Day {d_idx}：{theme_area}漫游",
                focus_areas=areas or [c.destination],
                candidate_pois=day_candidates,
                max_active_hours=max_hours,
                notes=note,
            )
        )

    rationale = (
        f"按「{c.pace}」节奏将每日游玩+市内交通上限设为 {max_hours} 小时；"
        f"总预算 {budget} 元预分配为：城际交通 {intercity_cost} 元、住宿 {hotel_budget} 元、"
        f"餐饮 {dining_budget} 元、门票上限 {ticket_budget} 元、市内交通 {transit_budget} 元。"
    )
    if repair_hint:
        rationale += f"（已结合校验反馈调整：{repair_hint[:80]}）"

    return TripOutline(
        title=f"{c.destination} {c.days}日{'慢享' if c.pace == 'relaxed' else '精选'}行程大纲",
        destination=c.destination,
        origin=c.origin,
        days=c.days,
        start_date=c.start_date,
        pace=c.pace,
        budget_target_cny=budget,
        budget_allocation=BudgetAllocation(
            intercity_transport_cny=intercity_cost,
            accommodation_cny=hotel_budget,
            tickets_cny=ticket_budget,
            intra_city_transit_cny=transit_budget,
            dining_cny=dining_budget,
        ),
        daily_outlines=daily_outlines,
        planning_rationale=rationale,
    )


async def plan_node(state: TravelAgentState) -> dict[str, Any]:
    """Node 2 (规划): Build daily outline & budget split, pausing at HITL interrupt #2 for user review/editing."""
    t0 = time.perf_counter()
    thread_id = state.get("thread_id", "default")
    auto_approve = bool(state.get("auto_approve", False))
    skip_interrupt = bool(state.get("skip_plan_interrupt", False))
    retry_count = int(state.get("retry_count", 0))
    constraints = UserConstraints.model_validate(state["user_constraints"])

    val_rep = state.get("validation_report") or {}
    repair_hint = str(val_rep.get("repair_instructions", "")) if retry_count > 0 else ""

    safe_emit({"event": "node.start", "node": "plan", "label": "行程拆解与大纲规划"})

    cache_key = cache_manager.build_key(
        "trip_outline",
        {"c": constraints.model_dump(), "retry": retry_count, "repair": repair_hint},
    )
    cached_outline = await cache_manager.get_json(cache_key)
    p_tokens, c_tokens, cost_usd = 0, 0, 0.0

    if cached_outline:
        outline = TripOutline.model_validate(cached_outline)
    else:
        base_outline = _build_deterministic_outline(constraints, repair_hint=repair_hint)
        if llm_gateway.is_configured:
            try:
                sys_prompt = (
                    "你是出行规划大纲节点。请基于用户约束与片区参考信息，输出结构化行程大纲 TripOutline。\n"
                    "约束要求：\n"
                    "1. 周一（weekday_cn=='周一'）避免安排周一闭馆的博物馆或陵寝（如故宫、南博、中山陵、总统府、苏博、浙博、陕历博、湘博、豫园）；\n"
                    "2. budget_allocation 各项之和不超过 budget_target_cny；\n"
                    "3. relaxed 节奏每天候选核心景点控制在 2-3 个，同片区顺路串联。"
                )
                user_prompt = (
                    f"用户约束：{constraints.model_dump_json(indent=2)}\n"
                    f"参考基准大纲：{base_outline.model_dump_json(indent=2)}\n"
                    f"重规划修正要求：{repair_hint or '无'}"
                )
                callbacks = tracer.get_langchain_callbacks(thread_id, "plan")
                llm_outline, metrics = await llm_gateway.generate_structured(
                    TripOutline,
                    sys_prompt,
                    user_prompt,
                    fast=True,
                    callbacks=callbacks,
                )
                p_tokens, c_tokens, cost_usd = metrics.prompt_tokens, metrics.completion_tokens, metrics.cost_usd
                b_date = date.fromisoformat(constraints.start_date)
                for idx, d_out in enumerate(llm_outline.daily_outlines):
                    cur_d = b_date + timedelta(days=idx)
                    d_out.day_index = idx + 1
                    d_out.date_str = cur_d.isoformat()
                    d_out.weekday_cn = WEEKDAY_NAMES_CN[cur_d.weekday()]
                llm_outline.pace = constraints.pace
                outline = llm_outline
            except Exception:
                outline = base_outline
        else:
            outline = base_outline

        await cache_manager.set_json(cache_key, outline.model_dump(), ttl_seconds=1800)

    if not auto_approve and not skip_interrupt and not state.get("outline_approved"):
        decision = interrupt(
            {
                "interrupt_type": "outline_review",
                "node": "plan",
                "message": "行程大纲与预算分配已生成，可直接确认，或调整每日候选景点与预算上限后继续：",
                "outline": outline.model_dump(),
            }
        )
        if isinstance(decision, dict):
            if "outline" in decision and isinstance(decision["outline"], dict):
                outline = TripOutline.model_validate(decision["outline"])
                if outline.budget_target_cny != constraints.budget_cny:
                    constraints.budget_cny = outline.budget_target_cny
            elif decision.get("feedback"):
                outline.planning_rationale += f" | 用户修订备注：{decision['feedback']}"

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    span = tracer.record_node_span(
        thread_id=thread_id,
        node="plan",
        latency_ms=latency_ms,
        prompt_tokens=p_tokens,
        completion_tokens=c_tokens,
        cost_usd=cost_usd,
        cache_hits=1 if cached_outline else 0,
        detail=f"生成 {len(outline.daily_outlines)} 天大纲，目标预算 {outline.budget_target_cny} 元",
    )
    traces = list(state.get("node_traces", [])) + [span.model_dump()]
    safe_emit({"event": "node.complete", "node": "plan", "span": span.model_dump(), "outline": outline.model_dump()})

    return {
        "current_node": "plan",
        "user_constraints": constraints.model_dump(),
        "outline": outline.model_dump(),
        "outline_approved": True,
        "skip_plan_interrupt": False,
        "node_traces": traces,
    }
