from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any, Literal

from pydantic import BaseModel, Field

PaceType = Literal["relaxed", "moderate", "intensive"]
EvidenceSourceType = Literal["amap_poi", "amap_route", "weather", "ticket", "rag_kb"]


class UserConstraints(BaseModel):
    """Structured travel constraints parsed and clarified from user input."""

    origin: str = Field(default="", description="出发城市")
    destination: str = Field(default="", description="目标旅游城市")
    days: int = Field(default=0, ge=0, le=14, description="出行天数")
    start_date: str = Field(default="", description="出发日期 YYYY-MM-DD")
    budget_cny: float | None = Field(default=None, description="总预算上限（元）")
    pace: PaceType = Field(default="relaxed", description="行程节奏：relaxed | moderate | intensive")
    travelers: str = Field(default="成人单人", description="同行人群类型")
    preferences: list[str] = Field(default_factory=list, description="偏好标签")
    must_visit: list[str] = Field(default_factory=list, description="必去景点")
    avoid: list[str] = Field(default_factory=list, description="排斥或避雷项")


class ClarificationQuestion(BaseModel):
    field: str
    question: str
    options: list[str] = Field(default_factory=list)


class DayOutline(BaseModel):
    day_index: int = Field(ge=1)
    date_str: str = ""
    weekday_cn: str = ""
    theme: str
    focus_areas: list[str] = Field(default_factory=list)
    candidate_pois: list[str] = Field(default_factory=list)
    max_active_hours: float = 6.5
    notes: str = ""


class BudgetAllocation(BaseModel):
    intercity_transport_cny: float = 0.0
    accommodation_cny: float = 0.0
    tickets_cny: float = 0.0
    intra_city_transit_cny: float = 0.0
    dining_cny: float = 0.0

    @property
    def total_cny(self) -> float:
        return round(
            self.intercity_transport_cny
            + self.accommodation_cny
            + self.tickets_cny
            + self.intra_city_transit_cny
            + self.dining_cny,
            2,
        )


class TripOutline(BaseModel):
    title: str
    destination: str
    origin: str = ""
    days: int
    start_date: str
    pace: PaceType = "relaxed"
    budget_target_cny: float = 1000.0
    budget_allocation: BudgetAllocation = Field(default_factory=BudgetAllocation)
    daily_outlines: list[DayOutline] = Field(default_factory=list)
    planning_rationale: str = ""


class EvidenceItem(BaseModel):
    """Provenance record produced by MCP tools or Agentic RAG retrieval."""

    evidence_id: str
    citation_index: int = 0
    source_type: EvidenceSourceType
    source_name: str
    title: str
    snippet: str
    structured_data: dict[str, Any] = Field(default_factory=dict)
    score: float = 1.0
    cached: bool = False
    degraded: bool = False
    url_or_ref: str = ""


class ItineraryStop(BaseModel):
    stop_index: int
    poi_name: str
    category: str = "景点"
    address: str = ""
    start_time: str
    end_time: str
    visit_minutes: int = Field(ge=15, le=600)
    ticket_cost_cny: float = Field(default=0.0, ge=0.0)
    opening_hours: str = "全天开放"
    closed_weekdays: list[int] = Field(default_factory=list, description="0=周一 ... 6=周日")
    transit_from_prev_mode: str = "地铁/公交"
    transit_from_prev_minutes: int = Field(default=0, ge=0)
    transit_cost_cny: float = Field(default=0.0, ge=0.0)
    indoor: bool = False
    reservation_tip: str = ""
    highlights: str = ""
    evidence_ids: list[str] = Field(default_factory=list)


class DailyItinerary(BaseModel):
    day_index: int
    date_str: str
    weekday_cn: str
    theme: str
    weather_summary: str = ""
    stops: list[ItineraryStop] = Field(default_factory=list)
    dining_plan: str = ""
    dining_cost_cny: float = 120.0
    hotel_area: str = ""
    hotel_cost_cny: float = 0.0
    weather_evidence_id: str = ""


class IntercityLeg(BaseModel):
    direction: Literal["outbound", "return"]
    mode: str = "高铁二等座"
    train_or_flight_no: str = ""
    depart_station: str = ""
    arrive_station: str = ""
    depart_time: str = ""
    arrive_time: str = ""
    duration_minutes: int = 0
    price_cny: float = 0.0
    transfer_detail: str = ""
    evidence_id: str = ""


class StructuredItinerary(BaseModel):
    title: str
    origin: str = ""
    destination: str
    start_date: str
    days: int
    pace: PaceType
    budget_limit_cny: float
    intercity_legs: list[IntercityLeg] = Field(default_factory=list)
    daily_plans: list[DailyItinerary] = Field(default_factory=list)
    tips: list[str] = Field(default_factory=list)


class ConstraintViolation(BaseModel):
    code: Literal[
        "BUDGET_EXCEEDED",
        "OPENING_HOURS_CONFLICT",
        "CLOSED_WEEKDAY",
        "DAILY_PACE_EXCEEDED",
        "TIMELINE_OVERLAP",
        "UNGROUNDED_POI",
        "PRICE_MISMATCH",
        "MISSING_EVIDENCE",
    ]
    severity: Literal["hard", "warning"] = "hard"
    day_index: int | None = None
    poi_name: str = ""
    message: str
    expected: str = ""
    actual: str = ""
    suggested_fix: str = ""


class ValidationReport(BaseModel):
    passed: bool
    overall_score: float = Field(ge=0.0, le=1.0)
    constraint_satisfaction_rate: float = Field(ge=0.0, le=1.0)
    citation_accuracy_rate: float = Field(ge=0.0, le=1.0)
    ungrounded_poi_rate: float = Field(ge=0.0, le=1.0)
    total_estimated_cost_cny: float = 0.0
    budget_limit_cny: float = 0.0
    cost_breakdown: dict[str, float] = Field(default_factory=dict)
    daily_active_minutes: dict[int, int] = Field(default_factory=dict)
    pace_limit_minutes: int = 390
    checked_items_count: int = 0
    passed_items_count: int = 0
    violations: list[ConstraintViolation] = Field(default_factory=list)
    repair_action: Literal["pass", "re_retrieve", "re_plan"] = "pass"
    repair_instructions: str = ""


class NodeTraceSpan(BaseModel):
    node: str
    status: Literal["ok", "interrupt", "retry", "degraded", "error"] = "ok"
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    cache_hits: int = 0
    detail: str = ""
    timestamp: str = ""


_CN_WEEKDAY_TO_INT: dict[str, int] = {
    "一": 0,
    "二": 1,
    "三": 2,
    "四": 3,
    "五": 4,
    "六": 5,
    "日": 6,
    "天": 6,
}


def resolve_upcoming_saturday(today: date | None = None) -> date:
    base = today or date.today()
    days_ahead = (5 - base.weekday()) % 7
    return base if days_ahead == 0 else base + timedelta(days=days_ahead)


def resolve_upcoming_weekday(target_weekday: int, today: date | None = None, next_week: bool = False) -> date:
    base = today or date.today()
    if next_week:
        # Start of next Monday-based calendar week + target_weekday
        days_to_next_monday = 7 - base.weekday()
        return base + timedelta(days=days_to_next_monday + target_weekday)
    days_ahead = (target_weekday - base.weekday()) % 7
    return base if days_ahead == 0 else base + timedelta(days=days_ahead)


def parse_natural_date_and_days(raw_query: str, today: date | None = None) -> tuple[str, int, bool]:
    """Deterministically resolve Chinese natural-language date expressions using real calendar math.

    Returns `(start_date_iso, inferred_days, calendar_locked)`:
    When `calendar_locked` is True, Python calendar arithmetic takes precedence over LLM date guesses.
    """
    q = raw_query.strip()
    base = today or date.today()
    sat = resolve_upcoming_saturday(base)

    inferred_days = 0
    day_cn_map = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7}
    m_day_num = re.search(r"(\d+)\s*[天日](?:游|\b|一|两|二|三|四|五|晚|\s|，|,|。|$)", q)
    if not m_day_num:
        m_day_num = re.search(r"玩\s*(\d+)\s*[天日]", q)
    m_day_cn = re.search(r"([一两二三四五六七])\s*[天日]", q)
    if m_day_num:
        inferred_days = min(14, max(1, int(m_day_num.group(1))))
    elif m_day_cn:
        inferred_days = day_cn_map.get(m_day_cn.group(1), 0)

    # 1. Explicit ISO date YYYY-MM-DD or YYYY/MM/DD or YYYY年M月D日
    m_iso = re.search(r"(202\d)[-/年](\d{1,2})[-/月](\d{1,2})[日号]?", q)
    if m_iso:
        try:
            dt = date(int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3)))
            return dt.isoformat(), inferred_days, True
        except ValueError:
            pass

    # 2. Explicit M月D日/号
    m_md = re.search(r"(?<!\d)(\d{1,2})月(\d{1,2})[日号]", q)
    if m_md:
        month, day_num = int(m_md.group(1)), int(m_md.group(2))
        for yr in (base.year, base.year + 1):
            try:
                dt = date(yr, month, day_num)
                if dt >= base - timedelta(days=1):
                    return dt.isoformat(), inferred_days, True
            except ValueError:
                continue

    # 3. Relative day offsets: 今天 / 明天 / 后天 / 大后天
    for kw, offset in (("大后天", 3), ("后天", 2), ("明天", 1), ("今天", 0)):
        if kw in q:
            return (base + timedelta(days=offset)).isoformat(), inferred_days, True

    # 4. Weekday range or compound sequence: e.g. 周末周一周二 (4d), 周五周末 (3d), 周六周末 (2d), 周日周一 (2d), 周三到周五 (3d)
    is_next_wk = "下周" in q or "下个周" in q or "下星期" in q

    # Check compound "周末 + 周一/周二..." or "周五 + 周末"
    if "周末" in q:
        extra_after = re.findall(r"周末[和与及加、\s]*(?:(?:周|星期|礼拜)[一二三四五六日天][和与及加、\s]*)+", q)
        if extra_after:
            tail_wds = [_CN_WEEKDAY_TO_INT[c] for c in re.findall(r"(?:周|星期|礼拜)([一二三四五六日天])", extra_after[0])]
            if tail_wds:
                start_dt = resolve_upcoming_weekday(5, base, next_week=("下周末" in q))
                span_days = ((tail_wds[-1] - 5) % 7) + 1
                return start_dt.isoformat(), (inferred_days or max(2, span_days)), True
        if re.search(r"(?:周|星期|礼拜)五[和与及加、到至\s]*周末", q):
            start_dt = resolve_upcoming_weekday(4, base, next_week=is_next_wk)
            return start_dt.isoformat(), (inferred_days or 3), True

    if any(k in q for k in ("周日周一", "周日和周一", "周日到周一", "星期日和星期一", "周天周一")) and "周二" not in q:
        start_dt = resolve_upcoming_weekday(6, base, next_week=is_next_wk)
        return start_dt.isoformat(), (inferred_days or 2), True

    if any(k in q for k in ("周六周末", "周六周日", "周六和周日", "周六到周日", "双休")) and "周一" not in q:
        start_dt = resolve_upcoming_weekday(5, base, next_week=is_next_wk)
        return start_dt.isoformat(), (inferred_days or 2), True

    all_wd_mentions = re.findall(r"(下周|本周|这周)?(?:周|星期|礼拜)([一二三四五六日天])", q)
    if len(all_wd_mentions) >= 2:
        w_first = _CN_WEEKDAY_TO_INT[all_wd_mentions[0][1]]
        w_last = _CN_WEEKDAY_TO_INT[all_wd_mentions[-1][1]]
        first_is_next = bool(all_wd_mentions[0][0] == "下周" or is_next_wk)
        start_dt = resolve_upcoming_weekday(w_first, base, next_week=first_is_next)
        span_days = ((w_last - w_first) % 7) + 1
        return start_dt.isoformat(), (inferred_days or span_days), True

    # 5. 下周末 / 本周末 / 这周末 / 周末
    if "下周末" in q or "下个周末" in q:
        start_dt = resolve_upcoming_weekday(5, base, next_week=True)
        return start_dt.isoformat(), (inferred_days or 2), True

    # 6. Single explicit weekday: 下周X / 这周X / 周X
    m_single_wd = re.search(r"(下周|本周|这周)?(?:周|星期|礼拜)([一二三四五六日天])", q)
    if m_single_wd:
        w_target = _CN_WEEKDAY_TO_INT[m_single_wd.group(2)]
        start_dt = resolve_upcoming_weekday(
            w_target,
            base,
            next_week=bool(m_single_wd.group(1) == "下周"),
        )
        default_d = 2 if ("周末" in q and w_target == 5) else (inferred_days or (2 if w_target == 5 else 0))
        return start_dt.isoformat(), default_d, True

    if "周末" in q:
        return sat.isoformat(), (inferred_days or 2), True

    return "", inferred_days, False
