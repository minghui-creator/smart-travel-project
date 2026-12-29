from __future__ import annotations

import json
from typing import Any, Literal, Type, TypeVar

from fastmcp import Client
from pydantic import BaseModel

from app.core.config import settings
from app.mcp_server.schemas import (
    POISearchOutput,
    RoutePlanOutput,
    TicketQueryOutput,
    ToolEnvelope,
    WeatherQueryOutput,
)
from app.mcp_server.server import mcp as inprocess_mcp_server

T = TypeVar("T", bound=BaseModel)


class MCPToolClient:
    """MCP JSON-RPC protocol client backed by fastmcp.Client (remote SSE or in-process transport)."""

    def _transport_target(self) -> Any:
        if settings.mcp_server_url.strip():
            return settings.mcp_server_url.strip()
        return inprocess_mcp_server

    async def _call_mcp_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        output_type: Type[T],
    ) -> ToolEnvelope[T]:
        target = self._transport_target()
        async with Client(target) as client:
            call_result = await client.call_tool(tool_name, arguments)

        payload: Any = getattr(call_result, "structured_content", None) or getattr(call_result, "data", None)
        if payload is None:
            content_blocks = getattr(call_result, "content", []) or []
            if content_blocks and hasattr(content_blocks[0], "text"):
                payload = json.loads(content_blocks[0].text)
        if isinstance(payload, str):
            payload = json.loads(payload)
        if not isinstance(payload, dict):
            raise RuntimeError(f"Unexpected MCP response payload from {tool_name}: {type(payload)}")

        parsed_data = output_type.model_validate(payload["data"])
        return ToolEnvelope[T](
            ok=bool(payload.get("ok", True)),
            tool_name=str(payload.get("tool_name", tool_name)),
            provider=str(payload.get("provider", "mcp")),
            cached=bool(payload.get("cached", False)),
            degraded=bool(payload.get("degraded", False)),
            latency_ms=float(payload.get("latency_ms", 0.0)),
            warning=str(payload.get("warning", "")),
            data=parsed_data,
        )

    async def search_pois(
        self,
        city: str,
        keywords: str = "景点",
        exclude_monday_closed: bool = False,
        indoor_only: bool = False,
        limit: int = 8,
    ) -> ToolEnvelope[POISearchOutput]:
        return await self._call_mcp_tool(
            "amap_poi_search",
            {
                "city": city,
                "keywords": keywords,
                "exclude_Monday_closed": exclude_monday_closed,
                "indoor_only": indoor_only,
                "limit": limit,
            },
            POISearchOutput,
        )

    async def plan_route(
        self,
        city: str,
        origin_name: str,
        destination_name: str,
        origin_location: str = "",
        destination_location: str = "",
        mode: Literal["transit", "driving", "walking"] = "transit",
    ) -> ToolEnvelope[RoutePlanOutput]:
        return await self._call_mcp_tool(
            "amap_route_plan",
            {
                "city": city,
                "origin_name": origin_name,
                "destination_name": destination_name,
                "origin_location": origin_location,
                "destination_location": destination_location,
                "mode": mode,
            },
            RoutePlanOutput,
        )

    async def get_weather(
        self,
        city: str,
        start_date: str = "",
        days: int = 2,
    ) -> ToolEnvelope[WeatherQueryOutput]:
        return await self._call_mcp_tool(
            "weather_forecast",
            {"city": city, "start_date": start_date, "days": days},
            WeatherQueryOutput,
        )

    async def query_tickets(
        self,
        origin: str,
        destination: str,
        travel_date: str = "",
        return_date: str = "",
    ) -> ToolEnvelope[TicketQueryOutput]:
        return await self._call_mcp_tool(
            "intercity_ticket_query",
            {
                "origin": origin,
                "destination": destination,
                "travel_date": travel_date,
                "return_date": return_date,
            },
            TicketQueryOutput,
        )

    async def list_tool_specs_live(self) -> list[dict[str, Any]]:
        async with Client(self._transport_target()) as client:
            tools = await client.list_tools()
        return [
            {
                "name": t.name,
                "description": t.description or "",
                "input_schema": getattr(t, "input_schema", None) or {},
            }
            for t in tools
        ]

    @staticmethod
    def list_tool_specs() -> list[dict[str, str]]:
        return [
            {
                "name": "amap_poi_search",
                "description": "高德地图 POI 检索（门票、开放时间、闭馆日、建议游玩时长）",
                "schema": "POISearchRequest -> ToolEnvelope[POISearchOutput]",
            },
            {
                "name": "amap_route_plan",
                "description": "高德路径规划（公共交通/网约车/步行距离、耗时与交通费）",
                "schema": "RoutePlanRequest -> ToolEnvelope[RoutePlanOutput]",
            },
            {
                "name": "weather_forecast",
                "description": "目的地多日天气预报、降雨预警与穿搭建议",
                "schema": "WeatherQueryRequest -> ToolEnvelope[WeatherQueryOutput]",
            },
            {
                "name": "intercity_ticket_query",
                "description": "跨城高铁/动车车次时刻表、历时与往返二等座票价查询",
                "schema": "TicketQueryRequest -> ToolEnvelope[TicketQueryOutput]",
            },
        ]


mcp_client = MCPToolClient()
