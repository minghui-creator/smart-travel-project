from __future__ import annotations

import asyncio

import pytest

from app.core.config import settings
from app.schemas.domain import DailyItinerary, ItineraryStop, StructuredItinerary
from evals.baselines import run_direct_llm_baseline
from evals.independent_judge import audit_hard_constraints_independently


def test_independent_auditor_catches_monday_closure_and_zero_hotel_budget_cheat() -> None:
    case = {
        "id": "GS-12",
        "query": "周日周一去南京玩两天，想去南京博物院和玄武湖，预算850",
        "expected_city": "南京",
        "expected_days": 2,
        "max_budget": 850,
        "expected_pace": "relaxed",
        "tags": ["monday_closure_trap"],
    }
    bad_itin = StructuredItinerary(
        title="南京两日游",
        destination="南京",
        start_date="2026-12-27",
        days=2,
        pace="relaxed",
        budget_limit_cny=850,
        daily_plans=[
            DailyItinerary(
                day_index=1,
                date_str="2026-12-27",
                weekday_cn="周日",
                theme="Day 1",
                hotel_cost_cny=0.0,
                dining_cost_cny=100.0,
                stops=[
                    ItineraryStop(
                        stop_index=1,
                        poi_name="玄武湖公园",
                        start_time="09:30",
                        end_time="11:30",
                        visit_minutes=120,
                    )
                ],
            ),
            DailyItinerary(
                day_index=2,
                date_str="2026-12-28",
                weekday_cn="周一",
                theme="Day 2",
                hotel_cost_cny=0.0,
                dining_cost_cny=100.0,
                stops=[
                    ItineraryStop(
                        stop_index=1,
                        poi_name="南京博物院",
                        start_time="09:30",
                        end_time="12:00",
                        visit_minutes=150,
                    )
                ],
            ),
        ],
    )
    audit = audit_hard_constraints_independently(case, bad_itin)
    assert audit["all_hard_passed"] is False
    joined = " | ".join(audit["failures"])
    assert "CLOSED_WEEKDAY" in joined
    assert "BUDGET_INVALID" in joined


def test_eval_baseline_requires_real_llm_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "llm_api_key", "")
    with pytest.raises(RuntimeError, match="LLM_API_KEY"):
        asyncio.run(run_direct_llm_baseline("周末杭州两天、别太赶、预算 1000"))
