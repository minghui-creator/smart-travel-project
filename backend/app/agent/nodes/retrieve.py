from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import date, timedelta
from typing import Any

from app.agent.nodes.clarify import safe_emit
from app.agent.state import TravelAgentState
from app.core.llm import LLMUsageMetrics, llm_gateway
from app.mcp_server.catalog import haversine_km
from app.mcp_server.client import mcp_client
from app.mcp_server.schemas import POIResultItem, RoutePlanOutput
from app.mcp_server.tools.amap_poi import poi_dedup_stem
from app.observability.langfuse_tracer import tracer
from app.rag.pipeline import rag_pipeline
from app.schemas.domain import (
    DailyItinerary,
    EvidenceItem,
    IntercityLeg,
    ItineraryStop,
    StructuredItinerary,
    TripOutline,
    UserConstraints,
)
from app.validators.schedule_validator import PACE_LIMIT_MINUTES, parse_opening_window

logger = logging.getLogger(__name__)


def _fmt_hhmm(minutes: int) -> str:
    m = max(0, min(23 * 60 + 55, minutes))
    return f"{m // 60:02d}:{m % 60:02d}"


async def _synthesize_itinerary_with_llm(
    thread_id: str,
    raw_query: str,
    constraints: UserConstraints,
    outline: TripOutline,
    evidences: dict[str, EvidenceItem],
    priority_poi_eids: set[str],
    reference_draft: StructuredItinerary,
    intercity_legs: list[IntercityLeg],
    hotel_benchmark: float,
    meal_benchmark: float,
    pace_cap_minutes: int,
    retry_count: int,
    repair_instructions: str,
) -> tuple[StructuredItinerary, LLMUsageMetrics]:
    """Synthesize StructuredItinerary via LLM grounded on pruned EvidenceRegistry."""
    evidence_digest = []
    backup_poi_included = 0
    for ev in evidences.values():
        if ev.source_type == "amap_poi" and ev.evidence_id not in priority_poi_eids:
            if backup_poi_included >= 2:
                continue
            backup_poi_included += 1
        evidence_digest.append(
            {
                "evidence_id": ev.evidence_id,
                "type": ev.source_type,
                "title": ev.title,
                "snippet": ev.snippet[:120],
                "data": {
                    k: ev.structured_data[k]
                    for k in (
                        "ticket_cost_cny",
                        "suggested_visit_minutes",
                        "opening_hours",
                        "closed_weekdays",
                        "duration_minutes",
                        "cost_cny",
                        "mode",
                    )
                    if k in ev.structured_data
                },
            }
        )

    schedule_anchor = [
        {
            "day_index": d.day_index,
            "date_str": d.date_str,
            "weekday_cn": d.weekday_cn,
            "hotel_cost_cny": d.hotel_cost_cny,
            "dining_cost_cny": d.dining_cost_cny,
            "weather_summary": d.weather_summary,
            "weather_evidence_id": d.weather_evidence_id,
            "stops": [
                {
                    "poi_name": s.poi_name,
                    "start_time": s.start_time,
                    "end_time": s.end_time,
                    "visit_minutes": s.visit_minutes,
                    "ticket_cost_cny": s.ticket_cost_cny,
                    "opening_hours": s.opening_hours,
                    "closed_weekdays": s.closed_weekdays,
                    "transit_from_prev_mode": s.transit_from_prev_mode,
                    "transit_from_prev_minutes": s.transit_from_prev_minutes,
                    "transit_cost_cny": s.transit_cost_cny,
                    "highlights": s.highlights,
                    "reservation_tip": s.reservation_tip,
                    "evidence_ids": s.evidence_ids,
                }
                for s in d.stops
            ],
        }
        for d in reference_draft.daily_plans
    ]

    budget_limit = constraints.budget_cny or outline.budget_target_cny
    intercity_cost = round(sum(l.price_cny for l in intercity_legs), 2)

    sys_prompt = (
        "你是行程合成节点。请仅基于下方检索核实的证据库 EvidenceRegistry 组装结构化行程 StructuredItinerary：\n"
        "1. 每个景点 stop.poi_name 需选自 EvidenceRegistry 中的 POI 证据 title，不添加未检索核实的景点；\n"
        "2. 每个 stop.evidence_ids 填入对应的 POI-xx（及关联的 ROUTE-xx、DOC-xx）编号；"
        "stop.ticket_cost_cny、stop.opening_hours、stop.closed_weekdays 需与对应 POI 证据一致；\n"
        "3. 若某日 weekday_cn 为'周一'，不安排 closed_weekdays 含 0 或周一闭馆的场馆；\n"
        "4. 各站点 start_time~end_time 需在 opening_hours 范围内，后一站 start_time >= 前一站 end_time + transit_from_prev_minutes，"
        f"且单日 sum(visit_minutes + transit_from_prev_minutes) <= {pace_cap_minutes} 分钟；\n"
        f"5. 往返城际交通({intercity_cost}元) + 住宿 + 餐饮 + 门票 + 市内交通 总和 <= {budget_limit} 元"
        f"（当地酒店参考 {hotel_benchmark} 元/晚，餐饮参考 {meal_benchmark} 元/天；最后一天返程日 hotel_cost_cny 设为 0）；\n"
        "6. highlights 与 reservation_tip 保持精炼（各 35 字以内）。"
    )

    repair_block = (
        f"\n\n上一版草稿未通过约束校验（第 {retry_count} 次重排），请修正以下问题：\n{repair_instructions}\n"
        if retry_count > 0 and repair_instructions
        else ""
    )

    user_prompt = (
        f"用户原始需求：{raw_query}\n"
        f"目的地：{outline.destination} | 出发地：{outline.origin} | 起始日：{outline.start_date} | 天数：{outline.days} | 节奏：{constraints.pace} | 预算上限：{budget_limit}元\n"
        f"城际交通段（原样放入 intercity_legs）：{json.dumps([l.model_dump() for l in intercity_legs], ensure_ascii=False, separators=(',', ':'))}\n"
        f"时间轴与预算参考排期（在此基础上完善 theme、highlights、dining_plan、hotel_area、tips，保持时间不重叠且不引入证据库外的景点）：\n"
        f"{json.dumps(schedule_anchor, ensure_ascii=False, separators=(',', ':'))}\n"
        f"证据库 EvidenceRegistry：\n{json.dumps(evidence_digest, ensure_ascii=False, separators=(',', ':'))}"
        f"{repair_block}"
    )

    callbacks = tracer.get_langchain_callbacks(thread_id, "parallel_retrieve_synthesize")
    itinerary, metrics = await llm_gateway.generate_structured(
        StructuredItinerary,
        sys_prompt,
        user_prompt,
        fast=False,
        callbacks=callbacks,
    )
    itinerary.start_date = outline.start_date
    itinerary.budget_limit_cny = budget_limit
    itinerary.pace = constraints.pace
    if intercity_legs:
        itinerary.intercity_legs = intercity_legs

    poi_evs = [ev for ev in evidences.values() if ev.source_type == "amap_poi"]
    route_evs = [ev for ev in evidences.values() if ev.source_type == "amap_route"]
    seen_trip_stems: set[str] = set()

    for idx, d_plan in enumerate(itinerary.daily_plans):
        if idx < len(outline.daily_outlines):
            d_plan.day_index = outline.daily_outlines[idx].day_index
            d_plan.date_str = outline.daily_outlines[idx].date_str
            d_plan.weekday_cn = outline.daily_outlines[idx].weekday_cn
        if "WEATHER-01" in evidences:
            d_plan.weather_evidence_id = "WEATHER-01"
            fc_list = evidences["WEATHER-01"].structured_data.get("forecasts") or []
            if fc_list:
                fc = fc_list[min(idx, len(fc_list) - 1)]
                d_plan.weather_summary = (
                    f"{fc.get('day_weather', '晴')}，{fc.get('temp_min', 5)}~{fc.get('temp_max', 14)}°C"
                    f"（{fc.get('wind', '微风')}）"
                )

        deduped_stops: list[ItineraryStop] = []
        for stop in d_plan.stops:
            st_stem = poi_dedup_stem(outline.destination, stop.poi_name)
            if st_stem and st_stem in seen_trip_stems:
                continue
            if st_stem:
                seen_trip_stems.add(st_stem)
            deduped_stops.append(stop)
        d_plan.stops = deduped_stops

        prev_poi_name = ""
        for st_idx, stop in enumerate(d_plan.stops, start=1):
            stop.stop_index = st_idx
            # Find authoritative POI-xx evidence so price/hours/closures never drift from citation
            matched_poi_ev: EvidenceItem | None = None
            for eid in stop.evidence_ids:
                cand_ev = evidences.get(eid)
                if cand_ev and cand_ev.source_type == "amap_poi":
                    matched_poi_ev = cand_ev
                    break
            if matched_poi_ev is None:
                st_stem = poi_dedup_stem(outline.destination, stop.poi_name)
                matched_poi_ev = next(
                    (
                        ev
                        for ev in poi_evs
                        if ev.title == stop.poi_name
                        or (st_stem and poi_dedup_stem(outline.destination, ev.title) == st_stem)
                    ),
                    None,
                )

            clean_eids: list[str] = []
            if matched_poi_ev is not None:
                clean_eids.append(matched_poi_ev.evidence_id)
                sd = matched_poi_ev.structured_data
                stop.poi_name = matched_poi_ev.title
                if "ticket_cost_cny" in sd:
                    stop.ticket_cost_cny = float(sd["ticket_cost_cny"])
                if sd.get("opening_hours"):
                    stop.opening_hours = str(sd["opening_hours"])
                if "closed_weekdays" in sd:
                    stop.closed_weekdays = list(sd["closed_weekdays"] or [])
                if not (stop.highlights or "").strip() and sd.get("highlights"):
                    stop.highlights = str(sd["highlights"])

            if st_idx == 1:
                stop.transit_from_prev_mode = "起点出发"
                stop.transit_from_prev_minutes = 0
                stop.transit_cost_cny = 0.0
            else:
                matched_route_ev: EvidenceItem | None = None
                for eid in stop.evidence_ids:
                    cand_ev = evidences.get(eid)
                    if cand_ev and cand_ev.source_type == "amap_route":
                        matched_route_ev = cand_ev
                        break
                if matched_route_ev is None and prev_poi_name:
                    matched_route_ev = next(
                        (
                            rev
                            for rev in route_evs
                            if prev_poi_name in rev.title and stop.poi_name in rev.title
                        ),
                        None,
                    )
                if matched_route_ev is not None:
                    clean_eids.append(matched_route_ev.evidence_id)
                    rsd = matched_route_ev.structured_data
                    if "cost_cny" in rsd:
                        stop.transit_cost_cny = float(rsd["cost_cny"])
                    if "duration_minutes" in rsd and int(rsd["duration_minutes"]) > 0:
                        stop.transit_from_prev_minutes = int(rsd["duration_minutes"])

            if clean_eids:
                stop.evidence_ids = clean_eids
            prev_poi_name = stop.poi_name
    return itinerary, metrics


def _build_offline_fallback_itinerary(
    constraints: UserConstraints,
    outline: TripOutline,
    selected_per_day: list[list[tuple[POIResultItem, str]]],
    route_map: dict[tuple[int, int], tuple[RoutePlanOutput, str]],
    intercity_legs: list[IntercityLeg],
    weather_forecasts: list[Any],
    clothing_advice: str,
    weather_ev_id: str,
    rag_evidences: list[EvidenceItem],
    hotel_benchmark: float,
    meal_benchmark: float,
) -> StructuredItinerary:
    """Rule-based fallback itinerary assembly used when LLM API is unconfigured or unreachable."""
    budget_limit = constraints.budget_cny or outline.budget_target_cny
    intercity_total = sum(leg.price_cny for leg in intercity_legs)
    pace_cap = PACE_LIMIT_MINUTES.get(constraints.pace, 390)
    nights = max(0, outline.days - 1)

    planned_tickets_and_transit = sum(
        p.ticket_cost_cny for day_s in selected_per_day for (p, _) in day_s
    ) + sum(r.cost_cny for (r, _) in route_map.values())

    headroom = max(0.0, budget_limit - intercity_total - planned_tickets_and_transit)
    if nights > 0:
        target_hotel_per_night = min(hotel_benchmark, round((headroom * 0.54) / nights, 0))
        target_hotel_per_night = (
            max(90.0, target_hotel_per_night)
            if headroom >= 180
            else round(headroom * 0.45 / nights, 0)
        )
    else:
        target_hotel_per_night = 0.0

    rem_for_meals = max(0.0, headroom - target_hotel_per_night * nights)
    target_meal_per_day = min(meal_benchmark, round((rem_for_meals * 0.88) / max(1, outline.days), 0))
    target_meal_per_day = (
        max(40.0, target_meal_per_day)
        if rem_for_meals >= 80
        else round(rem_for_meals / max(1, outline.days), 0)
    )

    daily_plans: list[DailyItinerary] = []
    for d_i, day_out in enumerate(outline.daily_outlines):
        day_stops_raw = selected_per_day[d_i]
        w_item = weather_forecasts[min(d_i, len(weather_forecasts) - 1)]
        cursor_min = 9 * 60
        day_close_cap = 21 * 60
        if d_i == 0 and intercity_legs:
            arr_parts = intercity_legs[0].arrive_time.split(":")
            arr_min = int(arr_parts[0]) * 60 + int(arr_parts[1]) + 35
            cursor_min = max(cursor_min, arr_min)
            if cursor_min >= 16 * 60:
                day_close_cap = 21 * 60 + 30
        if d_i == outline.days - 1 and len(intercity_legs) >= 2:
            dep_parts = intercity_legs[-1].depart_time.split(":")
            ret_dep_min = int(dep_parts[0]) * 60 + int(dep_parts[1]) - 50
            day_close_cap = min(day_close_cap, ret_dep_min)

        stops_built: list[ItineraryStop] = []
        used_active_min = 0

        for s_i, (poi, poi_eid) in enumerate(day_stops_raw):
            transit_min = 0
            transit_cost = 0.0
            transit_mode = "地铁/步行接驳"
            bound_eids = [poi_eid]

            if s_i > 0 and (d_i, s_i) in route_map:
                r_out, r_eid = route_map[(d_i, s_i)]
                transit_min = r_out.duration_minutes
                transit_cost = r_out.cost_cny
                transit_mode = r_out.mode
                bound_eids.append(r_eid)

            short_poi = poi.name.split("（")[0][:3]
            for rev in rag_evidences:
                if short_poi and short_poi in rev.snippet and rev.evidence_id not in bound_eids:
                    bound_eids.append(rev.evidence_id)
                    break

            arrival_min = cursor_min + transit_min
            if s_i == 1 and arrival_min < 13 * 60:
                arrival_min = max(arrival_min, 13 * 60 + 30)

            window = parse_opening_window(poi.opening_hours)
            open_m, close_m = window if window else (0, 1440)
            effective_close = min(close_m, day_close_cap)
            start_min = max(arrival_min, open_m)

            remaining_pace = pace_cap - used_active_min - transit_min
            if stops_built and remaining_pace < 60:
                continue
            remaining_pace = max(45, remaining_pace)
            max_before_close = max(45, effective_close - start_min)
            default_visit = min(poi.suggested_visit_minutes, 105 if constraints.pace == "relaxed" else 135)
            visit_min = min(default_visit, remaining_pace, max_before_close)

            if start_min + visit_min > effective_close:
                continue

            end_min = start_min + visit_min
            used_active_min += transit_min + visit_min
            cursor_min = end_min

            stops_built.append(
                ItineraryStop(
                    stop_index=len(stops_built) + 1,
                    poi_name=poi.name,
                    category=poi.category,
                    address=poi.address,
                    start_time=_fmt_hhmm(start_min),
                    end_time=_fmt_hhmm(end_min),
                    visit_minutes=visit_min,
                    ticket_cost_cny=poi.ticket_cost_cny,
                    opening_hours=poi.opening_hours,
                    closed_weekdays=poi.closed_weekdays,
                    transit_from_prev_mode="起点出发" if s_i == 0 else transit_mode,
                    transit_from_prev_minutes=transit_min,
                    transit_cost_cny=transit_cost,
                    indoor=poi.indoor,
                    reservation_tip=poi.reservation_tip,
                    highlights=poi.highlights,
                    evidence_ids=bound_eids,
                )
            )

        is_overnight = d_i < outline.days - 1
        daily_plans.append(
            DailyItinerary(
                day_index=day_out.day_index,
                date_str=day_out.date_str,
                weekday_cn=day_out.weekday_cn,
                theme=day_out.theme,
                weather_summary=f"{w_item.day_weather}，{w_item.temp_min}~{w_item.temp_max}°C（{w_item.wind}）",
                stops=stops_built,
                dining_plan=f"{outline.destination}本地特色馆+街巷风味小吃",
                dining_cost_cny=target_meal_per_day,
                hotel_area=f"{outline.destination}地铁换乘商圈舒适型酒店" if is_overnight else "返程日当晚无住宿",
                hotel_cost_cny=target_hotel_per_night if is_overnight else 0.0,
                weather_evidence_id=weather_ev_id,
            )
        )

    tips = [clothing_advice]
    if rag_evidences:
        tips.append("热门博物馆与名园建议提前3-7天在官方渠道预约，留意周一闭馆安排。")

    return StructuredItinerary(
        title=outline.title.replace("大纲", "可执行方案"),
        origin=outline.origin,
        destination=outline.destination,
        start_date=outline.start_date,
        days=outline.days,
        pace=constraints.pace,
        budget_limit_cny=budget_limit,
        intercity_legs=intercity_legs,
        daily_plans=daily_plans,
        tips=[t for t in tips if t],
    )


async def parallel_retrieve_node(state: TravelAgentState) -> dict[str, Any]:
    """Node 3 (并行检索): Concurrently invoke FastMCP tools + Agentic RAG, register numbered evidences,
    and synthesize grounded StructuredItinerary.
    """
    t0 = time.perf_counter()
    thread_id = state.get("thread_id", "default")
    raw_query = state.get("raw_query", "")
    constraints = UserConstraints.model_validate(state["user_constraints"])
    outline = TripOutline.model_validate(state["outline"])
    retry_count = int(state.get("retry_count", 0))
    prev_val = state.get("validation_report") or {}
    prev_violation_codes = {v.get("code") for v in prev_val.get("violations", [])}
    repair_instructions = str(prev_val.get("repair_instructions", ""))

    safe_emit({"event": "node.start", "node": "parallel_retrieve", "label": "MCP 多工具与 Agentic RAG 并行检索"})

    poi_tasks = []
    queried_kw_set: set[str] = set()
    # Always fetch user's explicit must_visit spots first so they get top priority in POI pool
    for mv in constraints.must_visit[:6]:
        mv_clean = mv.strip()
        if mv_clean and mv_clean not in queried_kw_set:
            queried_kw_set.add(mv_clean)
            poi_tasks.append(
                mcp_client.search_pois(
                    city=outline.destination,
                    keywords=mv_clean,
                    limit=3,
                )
            )
    for day_out in outline.daily_outlines:
        is_monday = False
        if day_out.date_str:
            try:
                is_monday = date.fromisoformat(day_out.date_str).weekday() == 0
            except ValueError:
                is_monday = day_out.weekday_cn == "周一"
        if day_out.candidate_pois and retry_count == 0:
            for cand_poi in day_out.candidate_pois[:3]:
                c_clean = cand_poi.strip()
                if c_clean and c_clean not in queried_kw_set:
                    queried_kw_set.add(c_clean)
                    poi_tasks.append(
                        mcp_client.search_pois(
                            city=outline.destination,
                            keywords=c_clean,
                            exclude_monday_closed=(is_monday and retry_count > 0),
                            limit=3,
                        )
                    )
        else:
            poi_tasks.append(
                mcp_client.search_pois(
                    city=outline.destination,
                    keywords="旅游景点",
                    exclude_monday_closed=(is_monday and retry_count > 0),
                    limit=8,
                )
            )
    # Also fetch general top landmarks backup pool
    poi_tasks.append(
        mcp_client.search_pois(
            city=outline.destination,
            keywords="旅游景点",
            limit=10,
        )
    )

    weather_task = mcp_client.get_weather(
        city=outline.destination,
        start_date=outline.start_date,
        days=outline.days,
    )
    return_date_str = (
        date.fromisoformat(outline.start_date) + timedelta(days=max(0, outline.days - 1))
    ).isoformat()
    ticket_task = mcp_client.query_tickets(
        origin=outline.origin or constraints.origin,
        destination=outline.destination,
        travel_date=outline.start_date,
        return_date=return_date_str,
    )
    rag_task = rag_pipeline.search(
        query=raw_query,
        city=outline.destination,
        constraints=constraints,
        outline=outline,
        top_k_recall=8,
        top_n_rerank=5,
    )

    gathered = await asyncio.gather(*poi_tasks, weather_task, ticket_task, rag_task)
    poi_envelopes = gathered[: len(poi_tasks)]
    weather_env = gathered[len(poi_tasks)]
    ticket_env = gathered[len(poi_tasks) + 1]
    rag_resp = gathered[len(poi_tasks) + 2]

    cache_hits = sum(1 for env in [*poi_envelopes, weather_env, ticket_env] if env.cached) + (
        1 if rag_resp.cached else 0
    )

    safe_emit(
        {
            "event": "tool.parallel_summary",
            "poi_batches": len(poi_envelopes),
            "rag_chunks": len(rag_resp.results),
            "cache_hits": cache_hits,
            "reranker": rag_resp.reranker_backend,
        }
    )

    evidences: dict[str, EvidenceItem] = {}
    poi_pool_by_name: dict[str, tuple[POIResultItem, str]] = {}
    all_pois_ordered: list[tuple[POIResultItem, str]] = []
    hotel_benchmark = 240.0
    meal_benchmark = 105.0

    poi_counter = 1
    seen_global_stems: set[str] = set()
    for env in poi_envelopes:
        hotel_benchmark = env.data.hotel_avg_cny
        meal_benchmark = env.data.daily_meal_cny
        for item in env.data.items:
            stem = poi_dedup_stem(outline.destination, item.name)
            if item.name in poi_pool_by_name or (stem and stem in seen_global_stems):
                continue
            if stem:
                seen_global_stems.add(stem)
            ev_id = f"POI-{poi_counter:02d}"
            poi_counter += 1
            closed_note = "（周一闭馆）" if 0 in item.closed_weekdays else ""
            ev = EvidenceItem(
                evidence_id=ev_id,
                source_type="amap_poi",
                source_name=f"高德地图 POI ({env.provider})",
                title=item.name,
                snippet=(
                    f"地址：{item.address} | 门票：{item.ticket_cost_cny}元 | "
                    f"开放时间：{item.opening_hours}{closed_note} | 建议游玩：{item.suggested_visit_minutes}分钟 | "
                    f"{item.highlights}"
                ),
                structured_data=item.model_dump(),
                score=round(item.rating / 5.0, 2),
                cached=env.cached,
                degraded=env.degraded,
                url_or_ref=f"amap://poi/{item.poi_id}",
            )
            evidences[ev_id] = ev
            poi_pool_by_name[item.name] = (item, ev_id)
            all_pois_ordered.append((item, ev_id))

    weather_ev_id = "WEATHER-01"
    w_summary_parts = [
        f"{f.date_str} {f.day_weather} {f.temp_min}~{f.temp_max}°C（{f.wind}）"
        for f in weather_env.data.forecasts
    ]
    evidences[weather_ev_id] = EvidenceItem(
        evidence_id=weather_ev_id,
        source_type="weather",
        source_name=f"天气预报 MCP ({weather_env.provider})",
        title=f"{outline.destination} 出行期天气预报",
        snippet="；".join(w_summary_parts) + f"。{weather_env.data.clothing_advice}",
        structured_data=weather_env.data.model_dump(),
        cached=weather_env.cached,
        degraded=weather_env.degraded,
        url_or_ref=f"weather://{outline.destination}",
    )

    intercity_legs: list[IntercityLeg] = []
    if not ticket_env.data.same_city and ticket_env.data.recommended is not None:
        tk = ticket_env.data.recommended
        ret_price = tk.return_price_cny if tk.return_price_cny > 0 else tk.one_way_price_cny
        ret_dur = tk.return_duration_minutes if tk.return_duration_minutes > 0 else tk.duration_minutes
        tk_ev_id = "TICKET-01"
        note_suffix = f"。{tk.transfer_note}" if tk.transfer_note else ""
        evidences[tk_ev_id] = EvidenceItem(
            evidence_id=tk_ev_id,
            source_type="ticket",
            source_name=f"城际交通 MCP ({ticket_env.provider})",
            title=f"{ticket_env.data.origin} ⇄ {ticket_env.data.destination} 实查交通与换乘方案",
            snippet=(
                f"去程 {tk.train_no} ({tk.depart_station} {tk.depart_time} -> {tk.arrive_station} {tk.arrive_time}, "
                f"{tk.duration_minutes}分钟, {tk.mode} {tk.one_way_price_cny}元)；"
                f"返程 {tk.return_train_no} ({tk.return_depart_time} -> {tk.return_arrive_time}, {ret_price}元，往返合计 {tk.round_trip_price_cny}元){note_suffix}"
            ),
            structured_data=tk.model_dump(),
            cached=ticket_env.cached,
            degraded=ticket_env.degraded,
            url_or_ref=f"rail://{tk.train_no}",
        )
        intercity_legs = [
            IntercityLeg(
                direction="outbound",
                mode=tk.mode,
                train_or_flight_no=tk.train_no,
                depart_station=tk.depart_station,
                arrive_station=tk.arrive_station,
                depart_time=tk.depart_time,
                arrive_time=tk.arrive_time,
                duration_minutes=tk.duration_minutes,
                price_cny=tk.one_way_price_cny,
                transfer_detail=tk.transfer_note,
                evidence_id=tk_ev_id,
            ),
            IntercityLeg(
                direction="return",
                mode=tk.return_mode or tk.mode,
                train_or_flight_no=tk.return_train_no,
                depart_station=tk.arrive_station,
                arrive_station=tk.depart_station,
                depart_time=tk.return_depart_time,
                arrive_time=tk.return_arrive_time,
                duration_minutes=ret_dur,
                price_cny=ret_price,
                evidence_id=tk_ev_id,
            ),
        ]

    rag_evidences = rag_pipeline.to_evidence_items(rag_resp, start_index=1)
    for rev in rag_evidences:
        evidences[rev.evidence_id] = rev

    budget_limit = constraints.budget_cny or outline.budget_target_cny
    intercity_total = sum(leg.price_cny for leg in intercity_legs)
    tight_budget_mode = (
        "BUDGET_EXCEEDED" in prev_violation_codes
        or (budget_limit - intercity_total) < (240.0 * outline.days)
    )
    pace_cap = PACE_LIMIT_MINUTES.get(constraints.pace, 390)
    max_stops_per_day = (
        2 if "DAILY_PACE_EXCEEDED" in prev_violation_codes else (4 if constraints.pace == "intensive" else 3)
    )

    used_poi_names: set[str] = set()
    selected_per_day: list[list[tuple[POIResultItem, str]]] = []

    def _within_same_day_cluster(existing: list[tuple[POIResultItem, str]], cand_p: POIResultItem) -> bool:
        if not existing or not cand_p.location or not existing[0][0].location:
            return True
        # Keep same-day stops within 18 km straight-line so mountain suburbs (e.g. Laoshan) don't mix with downtown
        return haversine_km(existing[0][0].location, cand_p.location) <= 18.0

    for day_out in outline.daily_outlines:
        wd = date.fromisoformat(day_out.date_str).weekday() if day_out.date_str else 5
        day_selected: list[tuple[POIResultItem, str]] = []

        for cand_name in day_out.candidate_pois:
            cand_stem = poi_dedup_stem(outline.destination, cand_name)
            matched = next(
                (
                    (p, eid)
                    for (p, eid) in all_pois_ordered
                    if p.name not in used_poi_names
                    and wd not in p.closed_weekdays
                    and _within_same_day_cluster(day_selected, p)
                    and (
                        cand_name in p.name
                        or p.name in cand_name
                        or (
                            cand_stem
                            and len(cand_stem) >= 2
                            and (cand_stem in p.name or poi_dedup_stem(outline.destination, p.name) in cand_stem)
                        )
                    )
                ),
                None,
            )
            if matched:
                if tight_budget_mode and matched[0].ticket_cost_cny > 50 and retry_count > 0:
                    continue
                day_selected.append(matched)
                used_poi_names.add(matched[0].name)
            if len(day_selected) >= max_stops_per_day:
                break

        remaining_pool = [
            (p, eid)
            for (p, eid) in all_pois_ordered
            if p.name not in used_poi_names
            and wd not in p.closed_weekdays
            and _within_same_day_cluster(day_selected, p)
        ]
        if tight_budget_mode:
            remaining_pool.sort(key=lambda x: x[0].ticket_cost_cny)

        for p, eid in remaining_pool:
            if len(day_selected) >= max_stops_per_day:
                break
            day_selected.append((p, eid))
            used_poi_names.add(p.name)

        selected_per_day.append(day_selected)

    route_requests: list[tuple[int, int, POIResultItem, POIResultItem]] = []
    for d_i, day_stops in enumerate(selected_per_day):
        for s_i in range(1, len(day_stops)):
            route_requests.append((d_i, s_i, day_stops[s_i - 1][0], day_stops[s_i][0]))

    route_envelopes = await asyncio.gather(
        *[
            mcp_client.plan_route(
                city=outline.destination,
                origin_name=prev_p.name,
                destination_name=curr_p.name,
                origin_location=prev_p.location,
                destination_location=curr_p.location,
                mode="transit",
            )
            for (_, _, prev_p, curr_p) in route_requests
        ]
    )
    cache_hits += sum(1 for r_env in route_envelopes if r_env.cached)

    route_map: dict[tuple[int, int], tuple[RoutePlanOutput, str]] = {}
    for idx, ((d_i, s_i, _, _), r_env) in enumerate(zip(route_requests, route_envelopes), start=1):
        r_eid = f"ROUTE-{idx:02d}"
        evidences[r_eid] = EvidenceItem(
            evidence_id=r_eid,
            source_type="amap_route",
            source_name=f"高德路径规划 ({r_env.provider})",
            title=f"{r_env.data.origin_name} → {r_env.data.destination_name}",
            snippet=r_env.data.summary,
            structured_data=r_env.data.model_dump(),
            cached=r_env.cached,
            degraded=r_env.degraded,
            url_or_ref=f"amap://route/{idx}",
        )
        route_map[(d_i, s_i)] = (r_env.data, r_eid)

    for c_idx, ev in enumerate(evidences.values(), start=1):
        ev.citation_index = c_idx

    p_tokens, c_tokens, cost_usd = 0, 0, 0.0
    span_status = "ok"
    synth_mode_label = "LLM合成"

    reference_draft = _build_offline_fallback_itinerary(
        constraints=constraints,
        outline=outline,
        selected_per_day=selected_per_day,
        route_map=route_map,
        intercity_legs=intercity_legs,
        weather_forecasts=weather_env.data.forecasts,
        clothing_advice=weather_env.data.clothing_advice,
        weather_ev_id=weather_ev_id,
        rag_evidences=rag_evidences,
        hotel_benchmark=hotel_benchmark,
        meal_benchmark=meal_benchmark,
    )

    if llm_gateway.is_configured:
        priority_poi_eids = {eid for day_s in selected_per_day for (_, eid) in day_s}
        try:
            draft, metrics = await _synthesize_itinerary_with_llm(
                thread_id=thread_id,
                raw_query=raw_query,
                constraints=constraints,
                outline=outline,
                evidences=evidences,
                priority_poi_eids=priority_poi_eids,
                reference_draft=reference_draft,
                intercity_legs=intercity_legs,
                hotel_benchmark=hotel_benchmark,
                meal_benchmark=meal_benchmark,
                pace_cap_minutes=pace_cap,
                retry_count=retry_count,
                repair_instructions=repair_instructions,
            )
            p_tokens, c_tokens, cost_usd = (
                metrics.prompt_tokens,
                metrics.completion_tokens,
                metrics.cost_usd,
            )
        except Exception as exc:
            logger.warning("LLM itinerary synthesis failed (%s); falling back to rule builder.", exc)
            span_status = "degraded"
            synth_mode_label = "LLM异常降级规则合成"
            draft = reference_draft
    else:
        span_status = "degraded"
        synth_mode_label = "离线规则合成"
        draft = reference_draft

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    span = tracer.record_node_span(
        thread_id=thread_id,
        node="parallel_retrieve",
        latency_ms=latency_ms,
        prompt_tokens=p_tokens,
        completion_tokens=c_tokens,
        cost_usd=cost_usd,
        cache_hits=cache_hits,
        status=span_status,
        detail=f"并行获取 {len(evidences)} 条证据（缓存命中 {cache_hits} 次，{synth_mode_label}）",
    )
    traces = list(state.get("node_traces", [])) + [span.model_dump()]
    safe_emit(
        {
            "event": "node.complete",
            "node": "parallel_retrieve",
            "span": span.model_dump(),
            "evidence_count": len(evidences),
        }
    )

    return {
        "current_node": "parallel_retrieve",
        "evidences": {k: v.model_dump() for k, v in evidences.items()},
        "rag_diagnostics": {
            "rewritten_queries": rag_resp.rewritten_queries,
            "vector_backend": rag_resp.vector_backend,
            "reranker_backend": rag_resp.reranker_backend,
            "latency_ms": rag_resp.latency_ms,
            "top_chunks": [
                {
                    "chunk_id": c.chunk.chunk_id,
                    "title": f"{c.chunk.city} · {c.chunk.section}",
                    "vector_rank": c.vector_rank,
                    "bm25_rank": c.bm25_rank,
                    "rrf_score": c.rrf_score,
                    "rerank_score": c.rerank_score,
                }
                for c in rag_resp.results
            ],
        },
        "draft_itinerary": draft.model_dump(),
        "node_traces": traces,
    }
