from __future__ import annotations

import argparse
from typing import Any, Literal

from fastmcp import FastMCP

from app.mcp_server.schemas import (
    POISearchRequest,
    RoutePlanRequest,
    TicketQueryRequest,
    WeatherQueryRequest,
)
from app.mcp_server.tools.amap_poi import search_pois_tool
from app.mcp_server.tools.amap_route import plan_route_tool
from app.mcp_server.tools.tickets import query_tickets_tool
from app.mcp_server.tools.weather import get_weather_tool

mcp = FastMCP(
    "SmartTravelMCP",
    instructions="智能出行规划 MCP 工具服务：高德 POI 检索、路径规划、天气预报与跨城高铁时刻票价查询。",
)


@mcp.tool(name="amap_poi_search", description="检索目标城市景点/场馆 POI（门票价格、开放时间、闭馆日与建议游玩时长）")
async def mcp_search_pois(
    city: str,
    keywords: str = "景点",
    exclude_Monday_closed: bool = False,
    indoor_only: bool = False,
    limit: int = 8,
) -> dict[str, Any]:
    req = POISearchRequest(
        city=city,
        keywords=keywords,
        exclude_Monday_closed=exclude_Monday_closed,
        indoor_only=indoor_only,
        limit=limit,
    )
    res = await search_pois_tool(req)
    return res.model_dump()


@mcp.tool(name="amap_route_plan", description="计算两地点间公共交通、驾车或步行距离、耗时（分钟）与费用")
async def mcp_plan_route(
    city: str,
    origin_name: str,
    destination_name: str,
    origin_location: str = "",
    destination_location: str = "",
    mode: Literal["transit", "driving", "walking"] = "transit",
) -> dict[str, Any]:
    req = RoutePlanRequest(
        city=city,
        origin_name=origin_name,
        destination_name=destination_name,
        origin_location=origin_location,
        destination_location=destination_location,
        mode=mode,
    )
    res = await plan_route_tool(req)
    return res.model_dump()


@mcp.tool(name="weather_forecast", description="查询目的地出行日期天气预报、温度区间、降雨风险与穿搭建议")
async def mcp_weather_forecast(
    city: str,
    start_date: str = "",
    days: int = 2,
) -> dict[str, Any]:
    req = WeatherQueryRequest(city=city, start_date=start_date, days=days)
    res = await get_weather_tool(req)
    return res.model_dump()


@mcp.tool(name="intercity_ticket_query", description="查询出发地与目的地间12306实时车次票价，无直达火车时自动规划高铁中转或高德城际大巴/打车接驳")
async def mcp_query_tickets(
    origin: str,
    destination: str,
    travel_date: str = "",
    return_date: str = "",
) -> dict[str, Any]:
    req = TicketQueryRequest(
        origin=origin,
        destination=destination,
        travel_date=travel_date,
        return_date=return_date,
    )
    res = await query_tickets_tool(req)
    return res.model_dump()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SmartTravel FastMCP Server")
    parser.add_argument("--transport", choices=["stdio", "sse", "streamable-http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()

    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        mcp.run(transport=args.transport, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
