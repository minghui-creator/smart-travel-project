from __future__ import annotations

import re
import time
from typing import Any

from app.agent.nodes.clarify import safe_emit
from app.agent.state import TravelAgentState
from app.core.llm import llm_gateway
from app.observability.langfuse_tracer import tracer
from app.schemas.domain import EvidenceItem, StructuredItinerary, ValidationReport


def _cite_badges(eids: list[str], evidences: dict[str, EvidenceItem]) -> str:
    nums = sorted(
        {
            evidences[eid].citation_index
            for eid in eids
            if eid in evidences and evidences[eid].citation_index > 0
        }
    )
    return "".join(f"[{n}]" for n in nums)


def build_deterministic_cited_markdown(
    itinerary: StructuredItinerary,
    evidences: dict[str, EvidenceItem],
    validation: ValidationReport,
) -> str:
    lines: list[str] = []
    lines.append(f"# {itinerary.title}")
    lines.append("")
    pace_cn = {
        "relaxed": "轻松慢游（每日 ≤ 6.5h）",
        "moderate": "舒适标准（每日 ≤ 8.5h）",
        "intensive": "高效深度（每日 ≤ 10.5h）",
    }.get(itinerary.pace, itinerary.pace)
    status_badge = "✅ 全部硬约束校验通过" if validation.passed else "⚠️ 已完成约束收敛（含提示项）"
    lines.append(
        f"> **目的地**：{itinerary.destination} ｜ **出发地**：{itinerary.origin or itinerary.destination} ｜ "
        f"**出行日期**：{itinerary.start_date}（共 {itinerary.days} 天） ｜ **节奏**：{pace_cn}  \n"
        f"> **预算校验**：预估总计 **{validation.total_estimated_cost_cny:.0f} 元** / 预算上限 {itinerary.budget_limit_cny:.0f} 元 ｜ "
        f"**状态**：{status_badge}（约束满足率 `{validation.constraint_satisfaction_rate*100:.1f}%`，引用溯源率 `{validation.citation_accuracy_rate*100:.1f}%`）"
    )
    lines.append("")

    if itinerary.intercity_legs:
        lines.append("## 一、城际往返交通方案")
        for leg in itinerary.intercity_legs:
            dir_cn = "去程" if leg.direction == "outbound" else "返程"
            badge = _cite_badges([leg.evidence_id], evidences)
            lines.append(
                f"- **{dir_cn}（{leg.mode} `{leg.train_or_flight_no}`）**："
                f"{leg.depart_station} `{leg.depart_time}` → {leg.arrive_station} `{leg.arrive_time}` "
                f"（历时 {leg.duration_minutes} 分钟，票价 **{leg.price_cny:g} 元**）{badge}"
            )
            if leg.transfer_detail:
                lines.append(f"  - **换乘与备选说明**：{leg.transfer_detail}")
        lines.append("")

    lines.append("## 二、分日详细行程与溯源安排")
    for day in itinerary.daily_plans:
        w_badge = _cite_badges([day.weather_evidence_id], evidences)
        active_min = validation.daily_active_minutes.get(day.day_index, 0)
        lines.append(f"### {day.theme}（{day.date_str} {day.weekday_cn}）")
        lines.append(f"- **当日天气（{day.date_str}）**：{day.weather_summary} {w_badge}")
        lines.append(
            f"- **游玩+交通总耗时**：`{active_min} 分钟`（{active_min/60:.1f} 小时 / 上限 {validation.pace_limit_minutes/60:.1f} 小时）"
        )
        lines.append("")

        for stop in day.stops:
            route_eids = [
                eid
                for eid in stop.evidence_ids
                if eid in evidences and evidences[eid].source_type == "amap_route"
            ]
            poi_eids = [
                eid
                for eid in stop.evidence_ids
                if eid in evidences and evidences[eid].source_type == "amap_poi"
            ]
            if not poi_eids:
                poi_eids = [eid for eid in stop.evidence_ids if eid not in route_eids]

            route_cites = _cite_badges(route_eids, evidences)
            poi_cites = _cite_badges(poi_eids, evidences)

            if stop.stop_index > 1:
                route_cite_suffix = f" {route_cites}" if route_cites else ""
                lines.append(
                    f"  - *交通接驳*：{stop.transit_from_prev_mode}，约 `{stop.transit_from_prev_minutes} 分钟`"
                    f"{f'（{stop.transit_cost_cny:g} 元）' if stop.transit_cost_cny > 0 else '（免费步行）'}{route_cite_suffix}"
                )
            price_str = "免费开放" if stop.ticket_cost_cny <= 0 else f"门票 {stop.ticket_cost_cny:g} 元"
            lines.append(
                f"- **`{stop.start_time} - {stop.end_time}` ｜ {stop.poi_name}**（{price_str}，建议游玩 {stop.visit_minutes} 分钟，开放时间 `{stop.opening_hours}`）{poi_cites}"
            )
            hl_clean = (stop.highlights or "").strip()
            rt_clean = (stop.reservation_tip or "").strip()
            if hl_clean or rt_clean:
                if hl_clean and rt_clean:
                    lines.append(f"  - **亮点与贴士**：{hl_clean}。*{rt_clean}*")
                elif hl_clean:
                    lines.append(f"  - **亮点与贴士**：{hl_clean}")
                else:
                    lines.append(f"  - **游览贴士**：*{rt_clean}*")

        hotel_text = (
            f"住宿建议 **{day.hotel_area}**（预估 **{day.hotel_cost_cny:.0f} 元/晚**）。"
            if day.hotel_cost_cny > 0
            else ("返程日当晚无需安排住宿（前序住宿已计入总表）。" if itinerary.days >= 2 else "当日往返无需住宿。")
        )
        lines.append(
            f"- **餐饮与住宿安排**：餐饮推荐{day.dining_plan}（预估 **{day.dining_cost_cny:.0f} 元/天**）；{hotel_text}"
        )
        lines.append("")

    cb = validation.cost_breakdown
    lines.append("## 三、预算与约束校验明细表")
    lines.append("| 费用分项 | 预估金额（元） | 校验说明 |")
    lines.append("| :--- | :---: | :--- |")
    lines.append(f"| 城际大交通 | {cb.get('intercity_transport', 0):.0f} | 往返高铁/城际二等座票价 |")
    lines.append(f"| 酒店住宿 | {cb.get('accommodation', 0):.0f} | 核心商圈/交通便利舒适型住宿 {max(0, itinerary.days - 1)} 晚 |")
    lines.append(f"| 景点门票 | {cb.get('tickets', 0):.0f} | 已核实工具与攻略库票价 |")
    lines.append(f"| 市内交通 | {cb.get('intra_city_transit', 0):.0f} | 高德公共交通/接驳分段累加 |")
    lines.append(f"| 地道餐饮 | {cb.get('dining', 0):.0f} | 含正餐与特色小吃人均基准 |")
    lines.append(
        f"| **总计** | **{validation.total_estimated_cost_cny:.0f}** | "
        f"**预算上限 {itinerary.budget_limit_cny:.0f} 元（结余 {max(0.0, itinerary.budget_limit_cny - validation.total_estimated_cost_cny):.0f} 元）** |"
    )
    lines.append("")

    rag_evs = [ev for ev in evidences.values() if ev.source_type == "rag_kb"]
    if itinerary.tips or rag_evs:
        lines.append("## 四、本地攻略避坑与行前提醒")
        for tip in itinerary.tips:
            lines.append(f"- {tip}")
        for rev in rag_evs[:3]:
            badge = f"[{rev.citation_index}]"
            lines.append(f"- **{rev.title}** {badge}：{rev.snippet[:140]}...")
        lines.append("")

    lines.append("## 五、引用溯源列表（References）")
    sorted_evs = sorted(evidences.values(), key=lambda x: x.citation_index)
    for ev in sorted_evs:
        lines.append(
            f"- **[{ev.citation_index}] `{ev.evidence_id}` {ev.source_name}** — *{ev.title}*：{ev.snippet[:120].replace(chr(10), ' ')}"
        )

    return "\n".join(lines)


def split_narrative_and_audit_sections(
    itinerary: StructuredItinerary,
    evidences: dict[str, EvidenceItem],
    validation: ValidationReport,
) -> tuple[str, str]:
    """Split deterministic cited report into (narrative_body, audited_table_and_references).

    Streaming only the narrative walkthrough via fast LLM preserves [n] citation grounding and sub-second
    TTFT while guaranteeing the code-audited budget table and reference bibliography never drift.
    """
    full_md = build_deterministic_cited_markdown(itinerary, evidences, validation)
    marker = "## 三、预算与约束校验明细表"
    if marker not in full_md:
        return full_md, ""
    narrative_part, tail = full_md.split(marker, 1)
    tips_marker = "## 四、本地攻略避坑与行前提醒"
    refs_marker = "## 五、引用溯源列表（References）"
    if tips_marker in tail and refs_marker in tail:
        budget_block, rest = tail.split(tips_marker, 1)
        tips_block, refs_block = rest.split(refs_marker, 1)
        narrative = (
            narrative_part.rstrip()
            + "\n\n## 三、本地攻略避坑与行前提醒"
            + tips_block.rstrip()
        )
        appendix = (
            "\n\n## 四、预算与约束校验明细表"
            + budget_block.rstrip()
            + "\n\n"
            + refs_marker
            + refs_block
        )
        return narrative, appendix
    return narrative_part.rstrip(), "\n\n" + marker + tail


async def generate_report_node(state: TravelAgentState) -> dict[str, Any]:
    """Node 5 (报告生成): Stream cited itinerary report tokens over SSE."""
    t0 = time.perf_counter()
    thread_id = state.get("thread_id", "default")

    safe_emit({"event": "node.start", "node": "generate_report", "label": "带引用与约束校验报告流式生成"})

    itinerary = StructuredItinerary.model_validate(state["draft_itinerary"])
    validation = ValidationReport.model_validate(state["validation_report"])
    evidences = {
        k: EvidenceItem.model_validate(v)
        for k, v in (state.get("evidences") or {}).items()
    }

    grounded_md = build_deterministic_cited_markdown(itinerary, evidences, validation)
    p_tokens, c_tokens, cost_usd = 0, 0, 0.0
    first_token_ms: float | None = None

    if llm_gateway.is_configured:
        try:
            # Split `# Title + > Summary blockquote` header from body so LLM streams a personalized
            # executive highlight note without ever altering verified `[n]` citations, times, or prices!
            first_section_pos = grounded_md.find("\n## ")
            if first_section_pos != -1:
                header_md = grounded_md[:first_section_pos].rstrip()
                body_md = grounded_md[first_section_pos:]
            else:
                header_md = f"# {itinerary.title}"
                body_md = "\n\n" + grounded_md

            stops_overview = "；".join(
                f"Day{d.day_index}({d.weekday_cn}): " + "→".join(s.poi_name for s in d.stops)
                for d in itinerary.daily_plans
            )
            sys_prompt = (
                "你是贴心的旅行规划向导。请根据已通过约束校验的行程概要，用 2~3 句自然简洁的话写出本次行程的路线串联亮点与季节出行提醒（80~130字）。\n"
                "注意：不要使用 Markdown 一二级标题，不要编造具体票价或出现 [1][2] 这类方括号编号（详细数据与引用编号由下方正文精确呈现）。"
            )
            user_prompt = (
                f"目的地：{itinerary.destination}（{itinerary.days}天，节奏：{itinerary.pace}，"
                f"预估总花费 {validation.total_estimated_cost_cny:.0f}/{itinerary.budget_limit_cny:.0f} 元）\n"
                f"分日动线：{stops_overview}"
            )
            callbacks = tracer.get_langchain_callbacks(thread_id, "generate_report")
            stream_iter, metrics = await llm_gateway.stream_markdown(
                sys_prompt,
                user_prompt,
                fast=True,
                max_tokens=260,
                callbacks=callbacks,
            )
            intro_chunks: list[str] = []
            emitted_header = False
            async for delta in stream_iter:
                if not emitted_header:
                    emitted_header = True
                    safe_emit({"event": "report.delta", "delta": header_md + "\n\n## 行前导览亮点\n\n"})
                clean_delta = re.sub(r"\[\d{1,2}\]", "", delta)
                intro_chunks.append(clean_delta)
                safe_emit({"event": "report.delta", "delta": clean_delta})

            intro_text = "".join(intro_chunks).strip()
            if emitted_header and intro_text:
                for i in range(0, len(body_md), 120):
                    safe_emit({"event": "report.delta", "delta": body_md[i : i + 120]})
                final_md = f"{header_md}\n\n## 行前导览亮点\n\n{intro_text}{body_md}"
            else:
                final_md = grounded_md
                for i in range(0, len(final_md), 100):
                    safe_emit({"event": "report.delta", "delta": final_md[i : i + 100]})

            p_tokens = metrics.prompt_tokens
            c_tokens = metrics.completion_tokens
            cost_usd = metrics.cost_usd
            first_token_ms = metrics.first_token_ms
        except Exception:
            final_md = grounded_md
            for i in range(0, len(final_md), 80):
                if first_token_ms is None:
                    first_token_ms = round((time.perf_counter() - t0) * 1000, 2)
                safe_emit({"event": "report.delta", "delta": final_md[i : i + 80]})
    else:
        final_md = grounded_md
        for i in range(0, len(final_md), 80):
            if first_token_ms is None:
                first_token_ms = round((time.perf_counter() - t0) * 1000, 2)
            safe_emit({"event": "report.delta", "delta": final_md[i : i + 80]})

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    span = tracer.record_node_span(
        thread_id=thread_id,
        node="generate_report",
        latency_ms=latency_ms,
        prompt_tokens=p_tokens,
        completion_tokens=c_tokens,
        cost_usd=cost_usd,
        detail=f"输出报告 {len(final_md)} 字（TTFT: {first_token_ms or latency_ms} ms）",
    )
    traces = list(state.get("node_traces", [])) + [span.model_dump()]
    safe_emit({"event": "node.complete", "node": "generate_report", "span": span.model_dump()})

    return {
        "current_node": "generate_report",
        "final_report_markdown": final_md,
        "node_traces": traces,
    }
