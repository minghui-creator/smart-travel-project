from __future__ import annotations

import re
from datetime import date

from app.schemas.domain import ConstraintViolation, PaceType, StructuredItinerary

PACE_LIMIT_MINUTES: dict[PaceType, int] = {
    "relaxed": 390,    # 6.5h
    "moderate": 510,   # 8.5h
    "intensive": 630,  # 10.5h
}

WEEKDAY_NAMES_CN = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]


def parse_hhmm_to_minutes(hhmm: str) -> int | None:
    m = re.search(r"(\d{1,2}):(\d{2})", hhmm.strip())
    if not m:
        return None
    h, mins = int(m.group(1)), int(m.group(2))
    if h == 24 and mins == 0:
        return 1440
    if 0 <= h <= 23 and 0 <= mins <= 59:
        return h * 60 + mins
    return None


def parse_opening_window(opening_str: str) -> tuple[int, int] | None:
    if not opening_str or "全天" in opening_str or "24小时" in opening_str or "00:00-23:59" in opening_str:
        return (0, 1440)
    matches = re.findall(r"(\d{1,2}:\d{2})\s*[-~至–]\s*(\d{1,2}:\d{2})", opening_str)
    if not matches:
        return None
    open_m = parse_hhmm_to_minutes(matches[0][0])
    close_m = parse_hhmm_to_minutes(matches[0][1])
    if open_m is None or close_m is None:
        return None
    if close_m <= open_m:
        close_m = 1440
    return (open_m, close_m)


def validate_schedule_and_opening_hours(
    itinerary: StructuredItinerary,
) -> tuple[dict[int, int], int, list[ConstraintViolation]]:
    """Check closed weekdays (e.g., Monday museum closures), opening hours, transit overlap, and daily pace caps."""
    pace_cap = PACE_LIMIT_MINUTES.get(itinerary.pace, 390)
    daily_minutes: dict[int, int] = {}
    violations: list[ConstraintViolation] = []

    for day in itinerary.daily_plans:
        weekday_num: int | None = None
        if day.date_str:
            try:
                weekday_num = date.fromisoformat(day.date_str).weekday()
            except ValueError:
                weekday_num = None

        active_total = 0
        prev_end_min: int | None = None

        for stop in day.stops:
            active_total += stop.visit_minutes + stop.transit_from_prev_minutes
            s_min = parse_hhmm_to_minutes(stop.start_time)
            e_min = parse_hhmm_to_minutes(stop.end_time)

            inferred_closed = set(stop.closed_weekdays)
            tip_text = f"{stop.opening_hours} {stop.reservation_tip}"
            if "周一闭" in tip_text:
                inferred_closed.add(0)
            if "周二闭" in tip_text:
                inferred_closed.add(1)

            if weekday_num is not None and weekday_num in inferred_closed:
                wd_cn = WEEKDAY_NAMES_CN[weekday_num]
                violations.append(
                    ConstraintViolation(
                        code="CLOSED_WEEKDAY",
                        severity="hard",
                        day_index=day.day_index,
                        poi_name=stop.poi_name,
                        message=f"Day {day.day_index} ({day.date_str} {wd_cn}) 安排的「{stop.poi_name}」在{wd_cn}闭馆",
                        expected=f"避开{wd_cn}或更换为当日开放景点",
                        actual=f"{day.date_str} ({wd_cn}) 闭馆",
                        suggested_fix=f"将「{stop.poi_name}」调换至非闭馆日，或替换为{wd_cn}正常开放景区。",
                    )
                )

            window = parse_opening_window(stop.opening_hours)
            if window is not None and s_min is not None and e_min is not None:
                open_m, close_m = window
                if s_min < open_m or e_min > close_m:
                    violations.append(
                        ConstraintViolation(
                            code="OPENING_HOURS_CONFLICT",
                            severity="hard",
                            day_index=day.day_index,
                            poi_name=stop.poi_name,
                            message=f"「{stop.poi_name}」游览时段 {stop.start_time}-{stop.end_time} 超出开放时间 {stop.opening_hours}",
                            expected=stop.opening_hours,
                            actual=f"{stop.start_time}-{stop.end_time}",
                            suggested_fix=f"将「{stop.poi_name}」时间调整至 {stop.opening_hours} 内。",
                        )
                    )

            if prev_end_min is not None and s_min is not None:
                earliest_arrival = prev_end_min + stop.transit_from_prev_minutes
                if s_min < earliest_arrival - 5:
                    violations.append(
                        ConstraintViolation(
                            code="TIMELINE_OVERLAP",
                            severity="hard",
                            day_index=day.day_index,
                            poi_name=stop.poi_name,
                            message=(
                                f"Day {day.day_index} 前序景点结束加交通 {stop.transit_from_prev_minutes} 分钟后，"
                                f"无法在 {stop.start_time} 抵达「{stop.poi_name}」"
                            ),
                            expected=f">= {earliest_arrival // 60:02d}:{earliest_arrival % 60:02d}",
                            actual=stop.start_time,
                            suggested_fix="顺延开始时间或缩短前序景点停留时长。",
                        )
                    )

            if e_min is not None:
                prev_end_min = e_min

        daily_minutes[day.day_index] = active_total
        if active_total > pace_cap:
            violations.append(
                ConstraintViolation(
                    code="DAILY_PACE_EXCEEDED",
                    severity="hard",
                    day_index=day.day_index,
                    message=(
                        f"Day {day.day_index} 总游玩+交通时长 {active_total} 分钟（{round(active_total/60, 1)}h）"
                        f"超过「{itinerary.pace}」节奏上限 {pace_cap} 分钟（{round(pace_cap/60, 1)}h）"
                    ),
                    expected=f"<= {pace_cap} 分钟",
                    actual=f"{active_total} 分钟",
                    suggested_fix=f"Day {day.day_index} 删减 1 个景点或缩短停留时长至少 {active_total - pace_cap} 分钟。",
                )
            )

    return daily_minutes, pace_cap, violations
