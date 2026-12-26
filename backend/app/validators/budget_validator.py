from __future__ import annotations

from app.schemas.domain import ConstraintViolation, StructuredItinerary


def validate_budget(
    itinerary: StructuredItinerary,
    tolerance_cny: float = 1.0,
) -> tuple[dict[str, float], float, list[ConstraintViolation]]:
    """Sum all five cost categories and verify against budget_limit_cny."""
    intercity_cost = round(sum(leg.price_cny for leg in itinerary.intercity_legs), 2)
    hotel_cost = round(sum(day.hotel_cost_cny for day in itinerary.daily_plans), 2)
    dining_cost = round(sum(day.dining_cost_cny for day in itinerary.daily_plans), 2)
    ticket_cost = round(
        sum(stop.ticket_cost_cny for day in itinerary.daily_plans for stop in day.stops),
        2,
    )
    transit_cost = round(
        sum(stop.transit_cost_cny for day in itinerary.daily_plans for stop in day.stops),
        2,
    )

    breakdown = {
        "intercity_transport": intercity_cost,
        "accommodation": hotel_cost,
        "tickets": ticket_cost,
        "intra_city_transit": transit_cost,
        "dining": dining_cost,
    }
    total_cost = round(sum(breakdown.values()), 2)
    violations: list[ConstraintViolation] = []

    limit = itinerary.budget_limit_cny
    if limit > 0 and total_cost > limit + tolerance_cny:
        over = round(total_cost - limit, 2)
        violations.append(
            ConstraintViolation(
                code="BUDGET_EXCEEDED",
                severity="hard",
                message=f"总预估花费 {total_cost} 元超出预算上限 {limit} 元（超支 {over} 元）",
                expected=f"<= {limit} 元",
                actual=f"{total_cost} 元（大交通{intercity_cost}+住宿{hotel_cost}+门票{ticket_cost}+餐饮{dining_cost}+市内交通{transit_cost}）",
                suggested_fix=f"需削减至少 {over} 元：将高票价景点替换为免费开放景区，或下调住宿/餐饮预估档次。",
            )
        )

    return breakdown, total_cost, violations
