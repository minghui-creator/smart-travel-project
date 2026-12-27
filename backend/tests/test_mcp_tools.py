from __future__ import annotations

import pytest

from app.core.cache import cache_manager
from app.mcp_server.client import mcp_client
from app.mcp_server.resilience import execute_resilient_tool
from app.mcp_server.schemas import TicketQueryOutput


@pytest.mark.asyncio
async def test_mcp_jsonrpc_list_tools_and_live_or_fallback_calls() -> None:
    tools = await mcp_client.list_tool_specs_live()
    names = {t["name"] for t in tools}
    assert {"amap_poi_search", "amap_route_plan", "weather_forecast", "intercity_ticket_query"}.issubset(names)

    poi_res1 = await mcp_client.search_pois(
        city="苏州",
        keywords="拙政园 苏州博物馆",
        exclude_monday_closed=True,
        limit=5,
    )
    assert poi_res1.ok is True
    assert len(poi_res1.data.items) >= 1
    assert all(0 not in item.closed_weekdays for item in poi_res1.data.items)

    # Repeat identical request -> must hit Redis / memory cache
    poi_res2 = await mcp_client.search_pois(
        city="苏州",
        keywords="拙政园 苏州博物馆",
        exclude_monday_closed=True,
        limit=5,
    )
    assert poi_res2.cached is True

    route_res = await mcp_client.plan_route(city="杭州", origin_name="断桥残雪", destination_name="雷峰塔")
    assert route_res.ok is True
    assert route_res.data.duration_minutes > 0

    weather_res = await mcp_client.get_weather(city="杭州", days=2)
    assert weather_res.ok is True
    assert len(weather_res.data.forecasts) == 2

    ticket_res = await mcp_client.query_tickets(origin="上海", destination="杭州")
    assert ticket_res.ok is True
    assert ticket_res.data.recommended is not None
    assert ticket_res.data.recommended.round_trip_price_cny > 0

    await cache_manager.close()


@pytest.mark.asyncio
async def test_resilient_tool_retries_and_degrades_gracefully_on_upstream_error() -> None:
    attempts = 0

    async def failing_upstream() -> TicketQueryOutput:
        nonlocal attempts
        attempts += 1
        raise TimeoutError("simulated upstream API timeout")

    async def local_fallback() -> TicketQueryOutput:
        return TicketQueryOutput(origin="上海", destination="南京", same_city=False, recommended=None)

    env = await execute_resilient_tool(
        tool_name="test_degrade_tool",
        cache_namespace="test_degrade_ns",
        cache_params={"run": "degrade_check_001"},
        ttl_seconds=30,
        output_model=TicketQueryOutput,
        primary_provider_name="primary_api",
        primary_call=failing_upstream,
        fallback_provider_name="fallback_catalog",
        fallback_call=local_fallback,
    )
    assert env.ok is True
    assert env.degraded is True
    assert env.provider == "fallback_catalog"
    assert attempts >= 2
    await cache_manager.close()
