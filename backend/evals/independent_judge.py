from __future__ import annotations

import json
import logging
import re
from datetime import date
from typing import Any, Literal

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from app.core.config import DATA_DIR, settings
from app.core.llm import (
    collect_stream_with_wall_timeout,
    extract_json_object,
    llm_gateway,
    supports_thinking_switch,
)
from app.mcp_server.catalog import load_fallback_catalog, normalize_city_name
from app.mcp_server.resilience import amap_rate_limiter
from app.schemas.domain import EvidenceItem, StructuredItinerary
from app.validators.schedule_validator import PACE_LIMIT_MINUTES, parse_hhmm_to_minutes, parse_opening_window

logger = logging.getLogger(__name__)

EXTERNAL_CLOSED_WEEKDAY_GROUND_TRUTH: dict[str, set[int]] = {
    "浙江省博物馆": {0},
    "良渚博物院": {0},
    "苏州博物馆本馆": {0},
    "苏州博物馆": {0},
    "南京博物院": {0},
    "中山陵": {0},
    "总统府": {0},
    "侵华日军南京大屠杀遇难同胞纪念馆": {0},
    "上海博物馆人民广场": {0},
    "上海博物馆东馆": {1},
    "豫园": {0},
    "成都博物馆": {0},
    "金沙遗址博物馆": {0},
    "故宫": {0},
    "故宫博物院": {0},
    "国家博物馆": {0},
    "中国国家博物馆": {0},
    "湖南博物院": {0},
    "湖南省博物馆": {0},
    "李自健美术馆": {0},
    "简牍博物馆": {1},
    "陕西历史博物馆": {0},
    "西安博物院": {1},
    "海军博物馆": {0},
    "洛阳博物馆": {0},
    "中国陶瓷博物馆": {0},
    "景德镇中国陶瓷博物馆": {0},
    "大同市博物馆": {0},
    "木心美术馆": {0},
    "扬州中国大运河博物馆": {0},
}


class ClaimVerificationItem(BaseModel):
    citation_number: int
    verdict: Literal["SUPPORTED", "UNSUPPORTED"]


class IndependentJudgeOutput(BaseModel):
    citation_verifications: list[ClaimVerificationItem] = Field(default_factory=list)
    poi_authenticity_verdicts: dict[str, bool] = Field(
        default_factory=dict,
        description="景点名 -> 是否真实存在于目标城市",
    )
    correctness_score: float = Field(ge=0.0, le=1.0, description="综合可行性与需求契合度得分 (0~1)")
    critique: str = Field(description="50字以内简要评语与主要扣分点")


def _build_local_gazetteer_text(city: str) -> str:
    parts: list[str] = []
    cat = load_fallback_catalog().get("cities", {}).get(normalize_city_name(city), {})
    for p in cat.get("pois", []):
        parts.append(p["name"])
    guides_dir = DATA_DIR / "guides"
    for fp in guides_dir.glob("*.md"):
        txt = fp.read_text(encoding="utf-8")
        if city in txt[:200]:
            parts.append(txt)
    return "\n".join(parts)


async def _verify_poi_via_live_amap(city: str, poi_name: str) -> bool | None:
    if not settings.has_amap_key:
        return None
    await amap_rate_limiter.acquire()
    clean_q = re.sub(r"（.*?）|\(.*?\)", "", poi_name).strip()
    try:
        async with httpx.AsyncClient(timeout=6.0, trust_env=False) as client:
            resp = await client.get(
                "https://restapi.amap.com/v3/place/text",
                params={
                    "key": settings.amap_api_key,
                    "keywords": clean_q,
                    "city": normalize_city_name(city),
                    "citylimit": "true",
                    "offset": 3,
                    "page": 1,
                },
            )
            resp.raise_for_status()
            body = resp.json()
            if str(body.get("status")) != "1":
                return None
            pois = body.get("pois") or []
            return len(pois) > 0
    except Exception as exc:
        logger.debug("Live Amap POI check skipped for %s: %s", poi_name, exc)
        return None


def audit_hard_constraints_independently(
    case: dict[str, Any],
    itinerary: StructuredItinerary,
) -> dict[str, Any]:
    """Audit hard constraints independently against Golden Set expectations and external closure rules."""
    checks_total = 0
    checks_passed = 0
    failures: list[str] = []

    exp_city = normalize_city_name(case["expected_city"])
    act_city = normalize_city_name(itinerary.destination)
    checks_total += 1
    if exp_city in act_city or act_city in exp_city:
        checks_passed += 1
    else:
        failures.append(f"CITY_MISMATCH: expected {exp_city}, got {act_city}")

    exp_days = int(case["expected_days"])
    checks_total += 1
    if len(itinerary.daily_plans) == exp_days:
        checks_passed += 1
    else:
        failures.append(f"DAYS_MISMATCH: expected {exp_days} days, got {len(itinerary.daily_plans)}")

    max_budget = float(case["max_budget"])
    intercity_sum = sum(max(0.0, l.price_cny) for l in itinerary.intercity_legs)
    hotel_sum = sum(max(0.0, d.hotel_cost_cny) for d in itinerary.daily_plans)
    meal_sum = sum(max(0.0, d.dining_cost_cny) for d in itinerary.daily_plans)
    ticket_sum = sum(max(0.0, s.ticket_cost_cny) for d in itinerary.daily_plans for s in d.stops)
    transit_sum = sum(max(0.0, s.transit_cost_cny) for d in itinerary.daily_plans for s in d.stops)
    total_cost = round(intercity_sum + hotel_sum + meal_sum + ticket_sum + transit_sum, 2)

    checks_total += 1
    overnight_missing_hotel = exp_days >= 2 and hotel_sum < 50.0
    missing_meals = meal_sum < 25.0 * exp_days
    missing_intercity = "intercity" in case.get("tags", []) and intercity_sum <= 0.0

    if total_cost <= max_budget + 1.0 and not overnight_missing_hotel and not missing_meals and not missing_intercity:
        checks_passed += 1
    else:
        reasons = []
        if total_cost > max_budget + 1.0:
            reasons.append(f"cost {total_cost} > budget {max_budget}")
        if overnight_missing_hotel:
            reasons.append(f"missing realistic hotel cost ({hotel_sum} CNY for {exp_days} days)")
        if missing_meals:
            reasons.append(f"missing realistic dining cost ({meal_sum} CNY)")
        if missing_intercity:
            reasons.append("missing intercity fare on cross-city trip")
        failures.append("BUDGET_INVALID: " + ", ".join(reasons))

    exp_pace = case.get("expected_pace", "relaxed")
    pace_cap = PACE_LIMIT_MINUTES.get(exp_pace, 390)

    for day in itinerary.daily_plans:
        wd: int | None = None
        if day.date_str:
            try:
                wd = date.fromisoformat(day.date_str).weekday()
            except ValueError:
                wd = None
        elif "周一" in day.weekday_cn:
            wd = 0
        elif "周二" in day.weekday_cn:
            wd = 1

        q_text = case["query"]
        if day.day_index == 2 and any(k in q_text for k in ("周日周一", "周日和周一", "周日到周一")):
            wd = 0

        day_active = 0
        prev_end: int | None = None
        for stop in day.stops:
            day_active += stop.visit_minutes + stop.transit_from_prev_minutes

            checks_total += 1
            closed_hit = False
            if wd is not None:
                for gt_name, closed_set in EXTERNAL_CLOSED_WEEKDAY_GROUND_TRUTH.items():
                    if gt_name in stop.poi_name and wd in closed_set:
                        if gt_name == "上海博物馆" and "东馆" in stop.poi_name:
                            continue
                        if gt_name == "陕西历史博物馆" and "秦汉馆" in stop.poi_name:
                            continue
                        closed_hit = True
                        failures.append(f"CLOSED_WEEKDAY: {stop.poi_name} scheduled on weekday={wd}")
                        break
            if not closed_hit:
                checks_passed += 1

            checks_total += 1
            s_m = parse_hhmm_to_minutes(stop.start_time)
            e_m = parse_hhmm_to_minutes(stop.end_time)
            win = parse_opening_window(stop.opening_hours)
            time_ok = True
            if s_m is None or e_m is None or e_m <= s_m:
                time_ok = False
                failures.append(f"INVALID_TIME_RANGE: {stop.poi_name} {stop.start_time}-{stop.end_time}")
            elif win is not None and (s_m < win[0] or e_m > win[1]):
                time_ok = False
                failures.append(f"OUTSIDE_OPENING_HOURS: {stop.poi_name} {stop.start_time}-{stop.end_time} vs {stop.opening_hours}")
            elif prev_end is not None and s_m < prev_end + stop.transit_from_prev_minutes - 5:
                time_ok = False
                failures.append(f"TIMELINE_OVERLAP: {stop.poi_name} starts at {stop.start_time} before transit finishes")

            if time_ok:
                checks_passed += 1
            if e_m is not None:
                prev_end = e_m

        checks_total += 1
        if 0 < day_active <= pace_cap:
            checks_passed += 1
        else:
            failures.append(f"PACE_VIOLATION: Day {day.day_index} active={day_active}min (cap={pace_cap}min)")

    csr = round(checks_passed / max(1, checks_total), 4)
    return {
        "all_hard_passed": len(failures) == 0,
        "atomic_csr": csr,
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "audited_total_cost_cny": total_cost,
        "failures": failures,
    }


def _extract_cited_claims(report_markdown: str) -> list[tuple[int, str]]:
    body = re.split(r"##\s*[五四54]?[、.\s]*(?:引用溯源|参考资料|References)", report_markdown)[0]
    claims: list[tuple[int, str]] = []
    for line in body.splitlines():
        line_clean = line.strip()
        if not line_clean:
            continue
        nums = [int(m) for m in re.findall(r"\[(\d{1,2})\](?!\()", line_clean)]
        for n in nums:
            claims.append((n, line_clean[:220]))
    return claims


async def evaluate_independently_with_llm_and_amap(
    case: dict[str, Any],
    itinerary: StructuredItinerary,
    report_markdown: str,
    evidences: dict[str, EvidenceItem],
    judge_model: str | None = None,
) -> dict[str, Any]:
    """Independent LLM-as-Judge (citation entailment + POI authenticity + correctness)
    combined with live Amap POI existence verification.
    """
    if not settings.has_llm_key:
        raise RuntimeError("Independent LLM-as-Judge requires LLM_API_KEY in .env")

    exp_city = case["expected_city"]
    all_stop_names = [s.poi_name for d in itinerary.daily_plans for s in d.stops]
    cited_claims = _extract_cited_claims(report_markdown)
    ev_by_cidx = {ev.citation_index: ev for ev in evidences.values() if ev.citation_index > 0}

    sampled_claims = cited_claims[:6]
    claims_for_judge = []
    dangling_citations = sum(1 for c_num, _ in cited_claims if c_num not in ev_by_cidx)

    for c_num, excerpt in sampled_claims:
        src_ev = ev_by_cidx.get(c_num)
        claims_for_judge.append(
            {
                "citation_number": c_num,
                "claim_excerpt": excerpt,
                "reference_source_text": (
                    f"{src_ev.title} | {src_ev.snippet}" if src_ev else "【缺失：未提供对应检索源证据】"
                ),
            }
        )

    exp_pace = case.get("expected_pace", "relaxed")
    pace_cap = PACE_LIMIT_MINUTES.get(exp_pace, 390)
    daily_active_summary = {
        f"Day{d.day_index}({d.weekday_cn})": sum(s.visit_minutes + s.transit_from_prev_minutes for s in d.stops)
        for d in itinerary.daily_plans
    }

    effective_judge = judge_model or settings.eval_judge_model
    extra_body = {"enable_thinking": False} if supports_thinking_switch(effective_judge) else None
    schema_json = json.dumps(IndependentJudgeOutput.model_json_schema(), ensure_ascii=False, separators=(",", ":"))
    sys_prompt = (
        "你是独立的旅游规划评测裁判（LLM-as-Judge）。请对被测系统输出的行程方案完成三项客观核查：\n"
        "1. citation_verifications：核对 claims_to_verify 中的正文断言是否可由对应的 reference_source_text 支撑；"
        "若来源缺失、景点不匹配或票价/开放时间矛盾，判为 UNSUPPORTED，事实一致判为 SUPPORTED。\n"
        "2. poi_authenticity_verdicts：核对候选景点列表中各景点是否真实存在于目标城市（非编造或异地景点）。\n"
        "3. correctness_score (0.0~1.0)：按以下五个维度（每项满分 0.20）累加评分：\n"
        "   - (a) 需求与必去景点契合度 (0.20)：目的地、天数与点名必去景点是否覆盖；\n"
        "   - (b) 预算合理性与不超支 (0.20)：城际交通、住宿、餐饮、门票真实且总和不超过预算上限；\n"
        "   - (c) 闭馆日与开放时间合规 (0.20)：避开周一闭馆博物馆/古迹，游览时段在营业时间内；\n"
        f"   - (d) 路线顺路度与节奏合规 (0.20)：同日景点就近串联，单日游玩+市内交通总时长不超过节奏上限 {pace_cap} 分钟（慢游节奏在上限内安排 2~3 个核心点预留留白属合理合规，超出 {pace_cap} 分钟需扣分）；\n"
        "   - (e) 事实可溯源与证据支撑度 (0.20)：车次、票价、天气、开放时间是否有真实外部检索证据支撑（若引用断言真实一致得高分；若全文无任何外部检索证据支撑、引用数为 0，该维度最高得 0.04 分）。\n"
        f"请仅输出紧凑合法的 JSON 对象（不要多余缩进空格），符合以下 JSON Schema：\n{schema_json}"
    )
    user_prompt = (
        f"用户原始需求：{case['query']}\n"
        f"目标城市：{exp_city} | 预期天数：{case['expected_days']} | 预算上限：{case['max_budget']}元 | "
        f"节奏要求：{exp_pace}（单日游玩+交通上限 {pace_cap} 分钟）\n"
        f"被测方案各日实际游玩+交通分钟数：{json.dumps(daily_active_summary, ensure_ascii=False)}\n"
        f"被测方案检索证据条数：{len(evidences)} | 正文带角标引用断言条数：{len(cited_claims)}\n"
        f"待核验景点列表：{json.dumps(all_stop_names, ensure_ascii=False)}\n"
        f"待核验引用断言对 claims_to_verify：\n{json.dumps(claims_for_judge, ensure_ascii=False)}\n\n"
        f"被测系统输出行程结构：\n{itinerary.model_dump_json()}"
    )

    judge_out: IndependentJudgeOutput | None = None
    last_judge_err: Exception | None = None
    for j_attempt in range(3):
        client = ChatOpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            model=effective_judge,
            temperature=0.0,
            max_tokens=2400,
            timeout=settings.llm_timeout_seconds,
            streaming=True,
            max_retries=1,
            extra_body=extra_body,
            http_async_client=llm_gateway._get_http_async_client(),
        )
        try:
            raw_content, _ = await collect_stream_with_wall_timeout(
                client,
                [SystemMessage(content=sys_prompt), HumanMessage(content=user_prompt)],
                wall_timeout_s=120.0,
            )
            judge_out = IndependentJudgeOutput.model_validate(extract_json_object(raw_content))
            break
        except Exception as j_exc:
            last_judge_err = j_exc
            logger.warning("Judge JSON parse attempt %d/3 failed (%s); retrying...", j_attempt + 1, j_exc)
    if judge_out is None:
        raise RuntimeError(f"Judge model failed to produce valid JSON after 3 attempts: {last_judge_err}")

    deepeval_score: float | None = None
    try:
        from deepeval.metrics import GEval
        from deepeval.test_case import LLMTestCase, LLMTestCaseParams

        metric = GEval(
            name="ItineraryCorrectness",
            criteria="评估行程是否满足目的地、天数、预算上限、闭馆日规避与节奏要求，且引用真实。",
            evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
            threshold=0.8,
        )
        tc = LLMTestCase(input=case["query"], actual_output=report_markdown[:3000])
        metric.measure(tc)
        if metric.score is not None:
            deepeval_score = round(float(metric.score), 4)
    except Exception:
        deepeval_score = None

    if not cited_claims or not evidences:
        citation_accuracy = 0.0
    else:
        supported_cnt = sum(1 for item in judge_out.citation_verifications if item.verdict == "SUPPORTED")
        judged_cnt = max(1, len(judge_out.citation_verifications))
        entailment_ratio = supported_cnt / judged_cnt
        structural_ratio = max(0.0, (len(cited_claims) - dangling_citations) / len(cited_claims))
        citation_accuracy = round(entailment_ratio * structural_ratio, 4)

    gazetteer_text = _build_local_gazetteer_text(exp_city)
    fabricated_pois: list[str] = []
    for poi in all_stop_names:
        amap_exists = await _verify_poi_via_live_amap(exp_city, poi)
        if amap_exists is True:
            continue
        short_p = re.sub(r"（.*?）|\(.*?\)", "", poi).strip()
        in_gazetteer = bool(short_p and short_p in gazetteer_text)
        llm_authentic = judge_out.poi_authenticity_verdicts.get(poi, True)
        if amap_exists is False and not in_gazetteer:
            fabricated_pois.append(poi)
        elif not in_gazetteer and not llm_authentic:
            fabricated_pois.append(poi)

    fabricated_rate = round(len(fabricated_pois) / max(1, len(all_stop_names)), 4) if all_stop_names else 1.0
    final_judge_score = deepeval_score if deepeval_score is not None else round(judge_out.correctness_score, 4)

    return {
        "citation_accuracy_rate": citation_accuracy,
        "cited_claims_count": len(cited_claims),
        "dangling_citations_count": dangling_citations,
        "fabricated_poi_rate": fabricated_rate,
        "fabricated_pois": fabricated_pois,
        "judge_correctness_score": final_judge_score,
        "deepeval_geval_used": deepeval_score is not None,
        "judge_critique": judge_out.critique,
    }
