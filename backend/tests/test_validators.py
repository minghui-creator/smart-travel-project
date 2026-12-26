from __future__ import annotations

from app.schemas.domain import (
    DailyItinerary,
    EvidenceItem,
    ItineraryStop,
    StructuredItinerary,
)
from app.validators.engine import validator_engine


def _sample_evidences() -> dict[str, EvidenceItem]:
    return {
        "POI-01": EvidenceItem(
            evidence_id="POI-01",
            citation_index=1,
            source_type="amap_poi",
            source_name="amap",
            title="苏州博物馆本馆",
            snippet="免费开放，09:00-17:00，每周一闭馆",
            structured_data={"ticket_cost_cny": 0.0},
        ),
        "POI-02": EvidenceItem(
            evidence_id="POI-02",
            citation_index=2,
            source_type="amap_poi",
            source_name="amap",
            title="平江历史文化街区",
            snippet="全天免费开放",
            structured_data={"ticket_cost_cny": 0.0},
        ),
    }


def test_validator_passes_clean_grounded_itinerary() -> None:
    evs = _sample_evidences()
    itin = StructuredItinerary(
        title="苏州周末慢游",
        destination="苏州",
        start_date="2026-12-26",  # Saturday
        days=1,
        pace="relaxed",
        budget_limit_cny=500.0,
        daily_plans=[
            DailyItinerary(
                day_index=1,
                date_str="2026-12-26",
                weekday_cn="周六",
                theme="姑苏东北街线",
                dining_cost_cny=100.0,
                hotel_cost_cny=0.0,
                stops=[
                    ItineraryStop(
                        stop_index=1,
                        poi_name="苏州博物馆本馆",
                        start_time="09:30",
                        end_time="11:30",
                        visit_minutes=120,
                        ticket_cost_cny=0.0,
                        opening_hours="09:00-17:00",
                        closed_weekdays=[0],
                        evidence_ids=["POI-01"],
                    ),
                    ItineraryStop(
                        stop_index=2,
                        poi_name="平江历史文化街区",
                        start_time="13:30",
                        end_time="15:30",
                        visit_minutes=120,
                        ticket_cost_cny=0.0,
                        opening_hours="00:00-23:59",
                        transit_from_prev_minutes=10,
                        transit_cost_cny=0.0,
                        evidence_ids=["POI-02"],
                    ),
                ],
            )
        ],
    )
    report = validator_engine.validate(itin, evs)
    assert report.passed is True
    assert report.constraint_satisfaction_rate == 1.0
    assert report.citation_accuracy_rate == 1.0
    assert report.ungrounded_poi_rate == 0.0
    assert report.total_estimated_cost_cny == 100.0


def test_validator_catches_monday_closure_budget_and_hallucinated_poi() -> None:
    evs = _sample_evidences()
    itin = StructuredItinerary(
        title="违规测试行程",
        destination="苏州",
        start_date="2026-12-28",  # Monday
        days=1,
        pace="relaxed",
        budget_limit_cny=150.0,
        daily_plans=[
            DailyItinerary(
                day_index=1,
                date_str="2026-12-28",
                weekday_cn="周一",
                theme="错误排期",
                dining_cost_cny=200.0,
                stops=[
                    ItineraryStop(
                        stop_index=1,
                        poi_name="苏州博物馆本馆",
                        start_time="09:30",
                        end_time="12:00",
                        visit_minutes=150,
                        ticket_cost_cny=0.0,
                        opening_hours="09:00-17:00",
                        closed_weekdays=[0],
                        evidence_ids=["POI-01"],
                    ),
                    ItineraryStop(
                        stop_index=2,
                        poi_name="虚构天空之城景区",
                        start_time="13:00",
                        end_time="18:30",
                        visit_minutes=330,
                        ticket_cost_cny=99.0,
                        opening_hours="09:00-17:00",
                        evidence_ids=[],
                    ),
                ],
            )
        ],
    )
    report = validator_engine.validate(itin, evs)
    assert report.passed is False
    codes = {v.code for v in report.violations}
    assert {"CLOSED_WEEKDAY", "BUDGET_EXCEEDED", "UNGROUNDED_POI", "OPENING_HOURS_CONFLICT", "DAILY_PACE_EXCEEDED"}.issubset(codes)
    assert report.repair_action in ("re_retrieve", "re_plan")
