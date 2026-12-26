from __future__ import annotations

from typing import Literal

from app.schemas.domain import EvidenceItem, StructuredItinerary, ValidationReport
from app.validators.budget_validator import validate_budget
from app.validators.grounding_validator import validate_grounding_and_citations
from app.validators.schedule_validator import validate_schedule_and_opening_hours


class ConstraintValidatorEngine:
    """Deterministic constraint validator driving LangGraph conditional self-repair."""

    def validate(
        self,
        itinerary: StructuredItinerary,
        evidences: dict[str, EvidenceItem],
    ) -> ValidationReport:
        cost_breakdown, total_cost, budget_violations = validate_budget(itinerary)
        daily_minutes, pace_cap, schedule_violations = validate_schedule_and_opening_hours(itinerary)
        citation_acc, ungrounded_rate, grounding_violations = validate_grounding_and_citations(
            itinerary,
            evidences,
        )

        all_violations = budget_violations + schedule_violations + grounding_violations
        hard_violations = [v for v in all_violations if v.severity == "hard"]

        num_days = max(1, len(itinerary.daily_plans))
        num_stops = sum(len(d.stops) for d in itinerary.daily_plans)
        total_checks = 1 + num_days + max(1, num_stops) * 3
        failed_checks = min(total_checks, len(hard_violations))
        passed_checks = max(0, total_checks - failed_checks)
        csr = round(passed_checks / total_checks, 4)

        overall_score = round(0.5 * csr + 0.3 * citation_acc + 0.2 * (1.0 - ungrounded_rate), 4)
        passed = len(hard_violations) == 0

        repair_action: Literal["pass", "re_retrieve", "re_plan"] = "pass"
        repair_instructions = ""
        if not passed:
            codes = {v.code for v in hard_violations}
            intercity_share = cost_breakdown.get("intercity_transport", 0.0) / max(1.0, itinerary.budget_limit_cny)
            if "BUDGET_EXCEEDED" in codes and intercity_share > 0.72:
                repair_action = "re_plan"
            elif any(
                c in codes
                for c in (
                    "CLOSED_WEEKDAY",
                    "UNGROUNDED_POI",
                    "BUDGET_EXCEEDED",
                    "DAILY_PACE_EXCEEDED",
                    "OPENING_HOURS_CONFLICT",
                    "PRICE_MISMATCH",
                    "TIMELINE_OVERLAP",
                )
            ):
                repair_action = "re_retrieve"
            else:
                repair_action = "re_plan"

            repair_instructions = "；".join(
                f"[{v.code}] {v.message} -> 建议：{v.suggested_fix}" for v in hard_violations
            )

        return ValidationReport(
            passed=passed,
            overall_score=overall_score,
            constraint_satisfaction_rate=csr,
            citation_accuracy_rate=citation_acc,
            ungrounded_poi_rate=ungrounded_rate,
            total_estimated_cost_cny=total_cost,
            budget_limit_cny=itinerary.budget_limit_cny,
            cost_breakdown=cost_breakdown,
            daily_active_minutes=daily_minutes,
            pace_limit_minutes=pace_cap,
            checked_items_count=total_checks,
            passed_items_count=passed_checks,
            violations=all_violations,
            repair_action=repair_action,
            repair_instructions=repair_instructions,
        )


validator_engine = ConstraintValidatorEngine()
