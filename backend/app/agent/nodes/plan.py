from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import date, timedelta
from typing import Any

from langgraph.types import interrupt

from app.agent.nodes.clarify import safe_emit
from app.agent.state import TravelAgentState
from app.core.cache import cache_manager
from app.core.llm import llm_gateway
from app.mcp_server.catalog import get_city_catalog, load_fallback_catalog
from app.mcp_server.client import mcp_client
from app.mcp_server.schemas import POIResultItem, TicketOption
from app.observability.langfuse_tracer import tracer
from app.rag.pipeline import rag_pipeline
from app.schemas.domain import BudgetAllocation, DayOutline, TripOutline, UserConstraints
from app.validators.schedule_validator import PACE_LIMIT_MINUTES, WEEKDAY_NAMES_CN

logger = logging.getLogger(__name__)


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


def _build_outline_from_live_or_catalog(
    c: UserConstraints,
    live_pois: list[POIResultItem] | None = None,
    live_ticket: TicketOption | None = None,
    repair_hint: str = "",
) -> TripOutline:
    city_cat = get_city_catalog(c.destination) or {}
    if live_pois:
        raw_pois = [
            {
                "id": p.poi_id,
                "name": p.name,
                "area": p.area,
                "ticket_cost_cny": p.ticket_cost_cny,
                "closed_weekdays": p.closed_weekdays,
            }
            for p in live_pois
        ]
    else:
        raw_pois = list(city_cat.get("pois", []))

    base_date = date.fromisoformat(c.start_date)
    max_hours = round(PACE_LIMIT_MINUTES.get(c.pace, 390) / 60.0, 1)

    intercity_cost = (
        round(float(live_ticket.round_trip_price_cny), 1)
        if live_ticket is not None
        else _estimate_intercity_roundtrip(c.origin, c.destination)
    )
    budget = c.budget_cny or 1000.0
    if budget < intercity_cost + 300.0 and c.budget_cny in (None, 1000.0, 1500.0):
        # Auto-adjust default unprompted budget ceiling when cross-province rail fare is high
        budget = round(intercity_cost + 350.0 * max(1, c.days), 0)

    remaining = max(120.0, budget - intercity_cost)
    nights = max(0, c.days - 1)

    default_hotel = float(city_cat.get("hotel_avg_cny", 220.0)) * nights
    hotel_budget = min(default_hotel, round(remaining * 0.45, 0)) if nights > 0 else 0.0
    dining_budget = min(float(city_cat.get("daily_meal_cny", 100.0)) * c.days, round(remaining * 0.35, 0))
    transit_budget = round(20.0 * c.days, 0)
    ticket_budget = max(0.0, round(remaining - hotel_budget - dining_budget - transit_budget, 0))

    base_stops_per_day = 3 if c.pace in ("relaxed", "moderate") else 4
    used_ids: set[str] = set()
    daily_outlines: list[DayOutline] = []

    for d_idx in range(1, c.days + 1):
        cur_date = base_date + timedelta(days=d_idx - 1)
        wd = cur_date.weekday()
        wd_cn = WEEKDAY_NAMES_CN[wd]

        # Reduce Day 1 stops if intercity train arrives around/after noon, or final day if return train is early
        stops_cap = base_stops_per_day
        arrival_note = ""
        if d_idx == 1 and live_ticket and live_ticket.duration_minutes >= 210:
            stops_cap = max(1, base_stops_per_day - 1)
            arrival_note = f"去程 {live_ticket.train_no} 约 {live_ticket.arrive_time} 抵达，下午轻松游览"
        elif d_idx == c.days and live_ticket and live_ticket.return_depart_time < "14:00":
            stops_cap = 1
            arrival_note = f"返程 {live_ticket.return_train_no} {live_ticket.return_depart_time} 发车，仅排上午行程"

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
                if len(day_candidates) >= stops_cap:
                    break

        for p in raw_pois:
            if len(day_candidates) >= stops_cap:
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
            day_candidates = [f"{c.destination}核心景区"]
            areas = [c.destination]

        theme_area = " · ".join(areas[:2]) if areas else f"{c.destination}核心片区"
        note = arrival_note or ("周一自动规避闭馆场馆" if wd == 0 else "同片区就近串联，预留弹性休息时间")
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

    transport_desc = (
        f"城际交通 {intercity_cost} 元（{live_ticket.mode} {live_ticket.train_no}）"
        if live_ticket
        else f"城际交通 {intercity_cost} 元"
    )
    rationale = (
        f"按「{c.pace}」节奏将每日游玩+市内交通上限设为 {max_hours} 小时；"
        f"总预算 {budget} 元预分配为：{transport_desc}、住宿 {hotel_budget} 元、"
        f"餐饮 {dining_budget} 元、门票上限 {ticket_budget} 元、市内交通 {transit_budget} 元。"
    )
    if live_ticket and live_ticket.transfer_note:
        rationale += f" {live_ticket.transfer_note[:120]}"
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


def _build_deterministic_outline(
    c: UserConstraints,
    repair_hint: str = "",
) -> TripOutline:
    return _build_outline_from_live_or_catalog(c, live_pois=None, live_ticket=None, repair_hint=repair_hint)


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
        "trip_outline_v6",
        {"c": constraints.model_dump(), "retry": retry_count, "repair": repair_hint},
    )
    cached_outline = await cache_manager.get_json(cache_key)
    p_tokens, c_tokens, cost_usd = 0, 0, 0.0

    if cached_outline:
        outline = TripOutline.model_validate(cached_outline)
    else:
        # Online-first pre-fetch: query live Amap attractions, 12306/Amap transport, AND local RAG guide knowledge
        ret_date = (
            date.fromisoformat(constraints.start_date) + timedelta(days=max(0, constraints.days - 1))
        ).isoformat()
        poi_tasks = [mcp_client.search_pois(city=constraints.destination, keywords="旅游景点", limit=10)]
        for mv in constraints.must_visit[:5]:
            if mv.strip():
                poi_tasks.append(mcp_client.search_pois(city=constraints.destination, keywords=mv.strip(), limit=4))

        gathered = await asyncio.gather(
            *poi_tasks,
            mcp_client.query_tickets(
                origin=constraints.origin,
                destination=constraints.destination,
                travel_date=constraints.start_date,
                return_date=ret_date,
            ),
            rag_pipeline.search(
                query=f"{constraints.destination} 经典顺路片区串联 必去景点 {' '.join(constraints.preferences)}",
                city=constraints.destination,
                constraints=constraints,
                top_n_rerank=3,
            ),
        )
        poi_envs = gathered[: len(poi_tasks)]
        ticket_env = gathered[len(poi_tasks)]
        rag_resp = gathered[len(poi_tasks) + 1]

        seen_p: set[str] = set()
        live_pois: list[POIResultItem] = []
        for p_env in poi_envs:
            for item in p_env.data.items:
                if item.name not in seen_p:
                    seen_p.add(item.name)
                    live_pois.append(item)

        live_tk = ticket_env.data.recommended if not ticket_env.data.same_city else None

        base_outline = _build_outline_from_live_or_catalog(
            constraints,
            live_pois=live_pois,
            live_ticket=live_tk,
            repair_hint=repair_hint,
        )
        if base_outline.budget_target_cny != constraints.budget_cny:
            constraints.budget_cny = base_outline.budget_target_cny

        if llm_gateway.is_configured:
            try:
                month_num = date.fromisoformat(constraints.start_date).month
                season_hint = (
                    "当前为冬季（11-2月），海滨城市仅适宜海岸漫步观鸥看日落、不可下海游泳，注意防风保暖；"
                    if month_num in (11, 12, 1, 2)
                    else ""
                )
                rag_tips = [f"【{r.chunk.section}】{r.chunk.content[:260]}" for r in rag_resp.results]
                live_poi_brief = [
                    {
                        "name": p.name,
                        "category": p.category,
                        "area": p.area,
                        "ticket_cny": p.ticket_cost_cny,
                        "opening_hours": p.opening_hours,
                        "closed_weekdays": p.closed_weekdays,
                    }
                    for p in live_pois[:14]
                ]
                tk_brief = live_tk.model_dump() if live_tk else {"same_city": True}
                sys_prompt = (
                    "你是资深当地旅行规划师。请结合用户的真实出行季节、偏好、当地口碑攻略以及高德实况景点与12306交通信息，输出地道合理、顺路不折返的行程大纲 TripOutline。\n"
                    "核心规划准则：\n"
                    "1. **优先选择城市公认王牌地标，严禁同质化重复**：例如去青岛应优先串联市南老城核心线（栈桥、信号山/大学路、八大关、第二/第三海水浴场、五四广场、小麦岛）与崂山核心景区（太清/仰口），绝不连续多天安排同一个度假区或偏远重名点；\n"
                    "2. **严格按地理片区聚类分天**：同一天的 candidate_pois 必须位于同一或相邻城区（单程公交 ≤ 50 分钟），像崂山等远郊大景区单独安排一天，绝不把东郊崂山和西海岸黄岛塞在同一天跨海折返；\n"
                    "3. **尊重跨城上下车时刻与闭馆红线**：用户 must_visit 点名的全部景点必须优先排入行程！若某个必去场馆（如博物馆/美术馆/故宫/豫园）周一闭馆，必须将其优先排在非周一的那一天（如周日 Day 1），周一 Day 2 排全天开放的公园/街区/古镇；去程中午前后才抵达时 Day 1 仅排下午 1~2 个市区顺路点；"
                    f"{season_hint}\n"
                    "4. candidate_pois 填写真实具体的主景区标准名（不要带'-某块石头/某大门'这类细碎后缀），系统下一步会逐个调高德精确核验；budget_allocation 城际交通与实查往返一致且总和 ≤ budget_target_cny。"
                )
                user_prompt = (
                    f"用户约束：{constraints.model_dump_json()}\n"
                    f"12306/高德跨城交通实查：{json.dumps(tk_brief, ensure_ascii=False)}\n"
                    f"当地攻略片区参考：{json.dumps(rag_tips, ensure_ascii=False)}\n"
                    f"高德初步实况景点池：{json.dumps(live_poi_brief, ensure_ascii=False)}\n"
                    f"预算与日期基准：{base_outline.model_dump_json()}\n"
                    f"重规划修正要求：{repair_hint or '无'}"
                )
                callbacks = tracer.get_langchain_callbacks(thread_id, "plan")
                llm_outline, metrics = await llm_gateway.generate_structured(
                    TripOutline,
                    sys_prompt,
                    user_prompt,
                    fast=False,
                    callbacks=callbacks,
                )
                p_tokens, c_tokens, cost_usd = metrics.prompt_tokens, metrics.completion_tokens, metrics.cost_usd
                b_date = date.fromisoformat(constraints.start_date)
                for idx, d_out in enumerate(llm_outline.daily_outlines):
                    cur_d = b_date + timedelta(days=idx)
                    d_out.day_index = idx + 1
                    d_out.date_str = cur_d.isoformat()
                    d_out.weekday_cn = WEEKDAY_NAMES_CN[cur_d.weekday()]
                llm_outline.start_date = constraints.start_date
                llm_outline.pace = constraints.pace

                def _is_mon_closed_name(nm: str) -> bool:
                    return (
                        any(k in nm for k in ("博物", "美术馆", "纪念馆", "故宫", "中山陵", "总统府", "豫园"))
                        and "啤酒" not in nm
                        and "东馆" not in nm
                        and "老街" not in nm
                    )

                # 1. If LLM placed a Monday-closed museum/palace on Monday, swap it to a non-Monday day (e.g. Sunday!)
                non_mon_days = [d for d in llm_outline.daily_outlines if d.weekday_cn != "周一"]
                for d_out in llm_outline.daily_outlines:
                    if d_out.weekday_cn == "周一" and non_mon_days:
                        stay_mon: list[str] = []
                        for p_name in d_out.candidate_pois:
                            if _is_mon_closed_name(p_name):
                                swap_day = non_mon_days[0]
                                open_idx = next(
                                    (i for i, sp in enumerate(swap_day.candidate_pois) if not _is_mon_closed_name(sp)),
                                    None,
                                )
                                if open_idx is not None and len(swap_day.candidate_pois) >= 3:
                                    moved_open = swap_day.candidate_pois.pop(open_idx)
                                    stay_mon.append(moved_open)
                                if p_name not in swap_day.candidate_pois:
                                    swap_day.candidate_pois.insert(0, p_name)
                            else:
                                stay_mon.append(p_name)
                        d_out.candidate_pois = stay_mon

                # 2. Ensure every user must_visit landmark is present in daily_outlines on an open weekday
                all_cands_flat = " ".join(p for d in llm_outline.daily_outlines for p in d.candidate_pois)
                for mv in constraints.must_visit:
                    mv_clean = mv.strip()
                    if not mv_clean or mv_clean in all_cands_flat:
                        continue
                    is_mon_closed_mv = _is_mon_closed_name(mv_clean)
                    target_day = next(
                        (
                            d
                            for d in llm_outline.daily_outlines
                            if not (is_mon_closed_mv and d.weekday_cn == "周一")
                        ),
                        llm_outline.daily_outlines[0] if llm_outline.daily_outlines else None,
                    )
                    if target_day is not None:
                        target_day.candidate_pois.insert(0, mv_clean)
                outline = llm_outline
            except Exception as exc:
                logger.warning("plan_node LLM outline failed (%s); falling back to base_outline.", exc)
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
