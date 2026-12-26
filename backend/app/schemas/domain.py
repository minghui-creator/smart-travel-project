from __future__ import annotations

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


def resolve_upcoming_saturday(today: date | None = None) -> date:
    base = today or date.today()
    days_ahead = (5 - base.weekday()) % 7
    return base if days_ahead == 0 else base + timedelta(days=days_ahead)
