from __future__ import annotations

import re
import time
from datetime import timedelta
from typing import Any

from langgraph.config import get_stream_writer
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from app.agent.state import TravelAgentState
from app.core.cache import cache_manager
from app.core.llm import llm_gateway
from app.mcp_server.catalog import load_fallback_catalog
from app.observability.langfuse_tracer import tracer
from app.schemas.domain import ClarificationQuestion, UserConstraints, resolve_upcoming_saturday


def safe_emit(payload: dict[str, Any]) -> None:
    try:
        writer = get_stream_writer()
        if writer:
            writer(payload)
    except Exception:
        pass


class ClarifyExtractionResult(BaseModel):
    constraints: UserConstraints
    needs_clarification: bool = False
    questions: list[ClarificationQuestion] = Field(default_factory=list)


KNOWN_CITIES = [
    "杭州", "苏州", "南京", "上海", "成都", "北京", "厦门", "长沙", "西安", "青岛",
    "武汉", "重庆", "广州", "深圳", "大理", "丽江", "三亚", "宁波", "无锡", "扬州",
]

RELAXED_KEYWORDS = ("别太赶", "不赶", "轻松", "慢游", "休闲", "躺平", "带父母", "老人", "亲子")
INTENSIVE_KEYWORDS = ("特种兵", "紧凑", "高密度", "多逛")


def _rule_extract_constraints(raw_query: str) -> UserConstraints:
    q = raw_query.strip()
    origin = ""
    destination = ""

    route_match = re.search(r"(?:从)?([\u4e00-\u9fff]{2,5}?)(?:出发)?(?:去|到|飞|坐高铁去)([\u4e00-\u9fff]{2,5})", q)
    if route_match:
        c1, c2 = route_match.group(1), route_match.group(2)
        for city in KNOWN_CITIES:
            if city in c1:
                origin = city
            if city in c2:
                destination = city

    if not destination:
        found = [c for c in KNOWN_CITIES if c in q]
        if len(found) >= 2 and ("去" in q or "到" in q):
            origin, destination = found[0], found[1]
        elif found:
            destination = found[0]

    days = 0
    day_cn_map = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5}
    m_day_num = re.search(r"(\d+)\s*[天日]", q)
    m_day_cn = re.search(r"([一两二三四五])\s*[天日]", q)
    if m_day_num:
        days = min(10, max(1, int(m_day_num.group(1))))
    elif m_day_cn:
        days = day_cn_map.get(m_day_cn.group(1), 2)
    elif "周末" in q:
        days = 2

    sat = resolve_upcoming_saturday()
    start_date = ""
    m_iso = re.search(r"(202\d-\d{2}-\d{2})", q)
    if m_iso:
        start_date = m_iso.group(1)
    elif "周日周一" in q or "周日和周一" in q or "周日到周一" in q:
        start_date = (sat + timedelta(days=1)).isoformat()
    elif "周一" in q and days <= 2:
        start_date = (sat + timedelta(days=2)).isoformat() if days == 1 else (sat + timedelta(days=1)).isoformat()
    elif "周末" in q or "周六" in q:
        start_date = sat.isoformat()

    budget: float | None = None
    m_budget = re.search(r"(?:预算|人均|控制在|花|不超过)\s*(\d{3,5})", q)
    if not m_budget:
        m_budget = re.search(r"(\d{3,5})\s*(?:元|块|以内|左右|预算)", q)
    if m_budget:
        budget = float(m_budget.group(1))

    pace = "moderate"
    if any(k in q for k in RELAXED_KEYWORDS):
        pace = "relaxed"
    elif any(k in q for k in INTENSIVE_KEYWORDS):
        pace = "intensive"

    travelers = "成人单人"
    if any(k in q for k in ("父母", "爸妈", "老人", "长辈")):
        travelers = "带父母长辈"
    elif any(k in q for k in ("孩子", "小朋友", "亲子", "带娃")):
        travelers = "亲子家庭"
    elif any(k in q for k in ("情侣", "女朋友", "男朋友", "对象", "两人")):
        travelers = "情侣双人"

    prefs: list[str] = []
    for kw, tag in (
        ("自然", "自然风光"), ("西湖", "自然风光"), ("海", "海滨日落"),
        ("博物", "博物馆人文"), ("历史", "历史古迹"), ("古迹", "历史古迹"),
        ("寺", "禅意祈福"), ("园林", "古典园林"), ("美食", "地道美食"),
        ("吃", "地道美食"), ("拍照", "出片打卡"), ("citywalk", "街巷漫步"),
    ):
        if kw in q.lower() and tag not in prefs:
            prefs.append(tag)

    must_visit: list[str] = []
    cat = load_fallback_catalog().get("cities", {}).get(destination, {})
    for p in cat.get("pois", []):
        short = p["name"].split("（")[0][:4]
        if short and short in q:
            must_visit.append(p["name"])

    avoid: list[str] = []
    if any(k in q for k in ("不爬山", "别爬", "少走路", "省腿")):
        avoid.append("高强度爬山")
    if "商业" in q and ("不去" in q or "避开" in q):
        avoid.append("过度商业化街区")

    return UserConstraints(
        origin=origin,
        destination=destination,
        days=days,
        start_date=start_date,
        budget_cny=budget,
        pace=pace,  # type: ignore[arg-type]
        travelers=travelers,
        preferences=prefs,
        must_visit=must_visit,
        avoid=avoid,
    )


def _build_missing_questions(c: UserConstraints) -> list[ClarificationQuestion]:
    questions: list[ClarificationQuestion] = []
    if not c.destination:
        questions.append(
            ClarificationQuestion(
                field="destination",
                question="请问这次想去哪座城市游玩？",
                options=["杭州", "苏州", "南京", "长沙", "成都", "厦门"],
            )
        )
    if not c.origin:
        questions.append(
            ClarificationQuestion(
                field="origin",
                question="请问从哪座城市出发？（用于核算往返城际车票是否计入总预算）",
                options=[f"{c.destination or '同城'}本地出发", "上海", "南京", "苏州", "杭州"],
            )
        )
    if c.days <= 0:
        questions.append(
            ClarificationQuestion(
                field="days",
                question="计划游玩几天？",
                options=["2天1晚（周末）", "3天2晚（小长假）", "1天当日往返"],
            )
        )
    if c.budget_cny is None:
        questions.append(
            ClarificationQuestion(
                field="budget_cny",
                question="本次出行人均总预算大约控制在多少元以内？",
                options=["800元以内", "1000元左右", "1500元左右", "2500元以上"],
            )
        )
    if not c.preferences and len(questions) < 3:
        questions.append(
            ClarificationQuestion(
                field="preferences",
                question="更偏爱哪类体验？",
                options=["自然山水与慢步", "历史古迹与博物馆", "寺庙禅意与茶园", "地道平价美食"],
            )
        )
    return questions[:3]


def _merge_user_answers(c: UserConstraints, resume_data: Any) -> UserConstraints:
    updated = c.model_copy(deep=True)
    if isinstance(resume_data, str):
        extra = _rule_extract_constraints(resume_data)
        if extra.destination and not updated.destination:
            updated.destination = extra.destination
        if "本地" in resume_data or "同城" in resume_data:
            updated.origin = updated.destination
        elif extra.origin:
            updated.origin = extra.origin
        else:
            for city in KNOWN_CITIES:
                if city in resume_data and city != updated.destination:
                    updated.origin = city
                    break
        if extra.days > 0 and updated.days <= 0:
            updated.days = extra.days
        if extra.budget_cny is not None and updated.budget_cny is None:
            updated.budget_cny = extra.budget_cny
        for p in extra.preferences:
            if p not in updated.preferences:
                updated.preferences.append(p)
    elif isinstance(resume_data, dict):
        answers = resume_data.get("answers", resume_data)
        if isinstance(answers, dict):
            if answers.get("destination"):
                updated.destination = str(answers["destination"]).replace("市", "").strip()
            if answers.get("origin"):
                orig_val = str(answers["origin"])
                if "本地" in orig_val or "同城" in orig_val:
                    updated.origin = updated.destination
                else:
                    updated.origin = orig_val.replace("出发", "").replace("市", "").strip()
            if answers.get("days"):
                m = re.search(r"(\d+)", str(answers["days"]))
                if m:
                    updated.days = int(m.group(1))
            if answers.get("budget_cny"):
                m = re.search(r"(\d+)", str(answers["budget_cny"]))
                if m:
                    updated.budget_cny = float(m.group(1))
            if answers.get("preferences"):
                raw_p = answers["preferences"]
                p_list = raw_p if isinstance(raw_p, list) else [str(raw_p)]
                for item in p_list:
                    if item and item not in updated.preferences:
                        updated.preferences.append(str(item))
            if answers.get("extra_note"):
                note_c = _rule_extract_constraints(str(answers["extra_note"]))
                for mv in note_c.must_visit:
                    if mv not in updated.must_visit:
                        updated.must_visit.append(mv)
                for av in note_c.avoid:
                    if av not in updated.avoid:
                        updated.avoid.append(av)
    return updated


def _finalize_defaults(c: UserConstraints) -> UserConstraints:
    out = c.model_copy(deep=True)
    if not out.destination:
        out.destination = "杭州"
    if not out.origin:
        out.origin = out.destination
    if out.days <= 0:
        out.days = 2
    if not out.start_date:
        out.start_date = resolve_upcoming_saturday().isoformat()
    if out.budget_cny is None or out.budget_cny <= 0:
        out.budget_cny = 1000.0
    if not out.preferences:
        out.preferences = ["自然风光", "人文古迹", "地道美食"]
    return out


async def clarify_node(state: TravelAgentState) -> dict[str, Any]:
    """Node 1 (澄清): Extract constraints from fuzzy input and trigger HITL interrupt #1 when ambiguous."""
    t0 = time.perf_counter()
    thread_id = state.get("thread_id", "default")
    raw_query = state.get("raw_query", "")
    auto_approve = bool(state.get("auto_approve", False))

    safe_emit({"event": "node.start", "node": "clarify", "label": "需求理解与反问澄清"})

    cache_key = cache_manager.build_key("clarify_extract", raw_query)
    cached_ext = await cache_manager.get_json(cache_key)
    p_tokens, c_tokens, cost_usd = 0, 0, 0.0

    if cached_ext:
        constraints = UserConstraints.model_validate(cached_ext["constraints"])
        questions = [ClarificationQuestion.model_validate(q) for q in cached_ext["questions"]]
    else:
        rule_c = _rule_extract_constraints(raw_query)
        constraints = rule_c
        if llm_gateway.is_configured:
            try:
                sys_prompt = (
                    "你是出行规划需求澄清节点。请从用户输入中提取结构化约束 UserConstraints，"
                    "并判断是否存在未明确的关键项（如出发城市 origin、目的地 destination、游玩天数 days、总预算 budget_cny、偏好 preferences）。\n"
                    f"若用户说'周末'，start_date 默认设为 {resolve_upcoming_saturday().isoformat()}（若提到周日周一，则设为对应周日日期）。"
                    "若原话包含'别太赶/轻松/慢游/带父母'，pace 必须设为 'relaxed'。生成最多 3 个简短追问及选项。"
                )
                callbacks = tracer.get_langchain_callbacks(thread_id, "clarify")
                res, metrics = await llm_gateway.generate_structured(
                    ClarifyExtractionResult,
                    sys_prompt,
                    f"用户输入：{raw_query}",
                    fast=True,
                    callbacks=callbacks,
                )
                p_tokens, c_tokens, cost_usd = metrics.prompt_tokens, metrics.completion_tokens, metrics.cost_usd
                merged = res.constraints
                if not merged.start_date and rule_c.start_date:
                    merged.start_date = rule_c.start_date
                if rule_c.budget_cny and not merged.budget_cny:
                    merged.budget_cny = rule_c.budget_cny
                if rule_c.days and not merged.days:
                    merged.days = rule_c.days
                if any(k in raw_query for k in RELAXED_KEYWORDS):
                    merged.pace = "relaxed"
                elif any(k in raw_query for k in INTENSIVE_KEYWORDS):
                    merged.pace = "intensive"
                constraints = merged
                questions = res.questions or _build_missing_questions(constraints)
            except Exception:
                questions = _build_missing_questions(constraints)
        else:
            questions = _build_missing_questions(constraints)

        await cache_manager.set_json(
            cache_key,
            {
                "constraints": constraints.model_dump(),
                "questions": [q.model_dump() for q in questions],
            },
            ttl_seconds=1800,
        )

    if questions and not auto_approve and not state.get("is_clarified"):
        user_response = interrupt(
            {
                "interrupt_type": "clarification",
                "node": "clarify",
                "message": "为了确保预算与路线测算准确，请确认以下出行信息：",
                "extracted_so_far": constraints.model_dump(),
                "questions": [q.model_dump() for q in questions],
            }
        )
        constraints = _merge_user_answers(constraints, user_response)

    final_constraints = _finalize_defaults(constraints)
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    span = tracer.record_node_span(
        thread_id=thread_id,
        node="clarify",
        latency_ms=latency_ms,
        prompt_tokens=p_tokens,
        completion_tokens=c_tokens,
        cost_usd=cost_usd,
        cache_hits=1 if cached_ext else 0,
        detail=f"{final_constraints.origin}->{final_constraints.destination}, {final_constraints.days}天, 预算{final_constraints.budget_cny}元, 节奏={final_constraints.pace}",
    )
    traces = list(state.get("node_traces", [])) + [span.model_dump()]
    safe_emit({"event": "node.complete", "node": "clarify", "span": span.model_dump()})

    return {
        "current_node": "clarify",
        "user_constraints": final_constraints.model_dump(),
        "clarification_questions": [q.model_dump() for q in questions],
        "clarification_round": int(state.get("clarification_round", 0)) + 1,
        "is_clarified": True,
        "node_traces": traces,
    }
