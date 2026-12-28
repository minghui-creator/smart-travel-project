from __future__ import annotations

import httpx

from app.core.config import settings
from app.mcp_server.catalog import get_city_catalog, haversine_km, normalize_city_name
from app.mcp_server.resilience import amap_rate_limiter, execute_resilient_tool
from app.mcp_server.schemas import RoutePlanOutput, RoutePlanRequest, ToolEnvelope


def _lookup_catalog_coords(city: str, poi_name: str) -> str:
    cat = get_city_catalog(city)
    if not cat:
        return ""
    for p in cat.get("pois", []):
        if poi_name in p["name"] or p["name"] in poi_name:
            return str(p.get("location", ""))
    return ""


async def _geocode_amap(city: str, address: str) -> str:
    await amap_rate_limiter.acquire()
    async with httpx.AsyncClient(timeout=settings.mcp_tool_timeout_seconds, trust_env=False) as client:
        resp = await client.get(
            "https://restapi.amap.com/v3/geocode/geo",
            params={"key": settings.amap_api_key, "city": city, "address": f"{city}{address}"},
        )
        resp.raise_for_status()
        body = resp.json()
    geocodes = body.get("geocodes") or []
    return str(geocodes[0].get("location", "")) if geocodes else ""


async def _amap_route_live(req: RoutePlanRequest) -> RoutePlanOutput:
    city_norm = normalize_city_name(req.city)
    orig_loc = req.origin_location or _lookup_catalog_coords(city_norm, req.origin_name) or await _geocode_amap(city_norm, req.origin_name)
    dest_loc = req.destination_location or _lookup_catalog_coords(city_norm, req.destination_name) or await _geocode_amap(city_norm, req.destination_name)
    if not orig_loc or not dest_loc:
        raise RuntimeError(f"Could not geocode route endpoints: {req.origin_name} -> {req.destination_name}")

    await amap_rate_limiter.acquire()
    async with httpx.AsyncClient(timeout=settings.mcp_tool_timeout_seconds, trust_env=False) as client:
        if req.mode == "walking":
            resp = await client.get(
                "https://restapi.amap.com/v3/direction/walking",
                params={"key": settings.amap_api_key, "origin": orig_loc, "destination": dest_loc},
            )
            resp.raise_for_status()
            paths = (resp.json().get("route") or {}).get("paths") or []
            if not paths:
                raise RuntimeError("Amap walking route empty")
            dist_km = round(float(paths[0].get("distance", 1000)) / 1000.0, 2)
            dur_min = max(5, round(float(paths[0].get("duration", 900)) / 60.0))
            return RoutePlanOutput(
                city=city_norm,
                origin_name=req.origin_name,
                destination_name=req.destination_name,
                mode="步行",
                distance_km=dist_km,
                duration_minutes=dur_min,
                cost_cny=0.0,
                summary=f"高德步行导航 {dist_km}km，约 {dur_min} 分钟",
            )

        if req.mode == "driving":
            resp = await client.get(
                "https://restapi.amap.com/v3/direction/driving",
                params={"key": settings.amap_api_key, "origin": orig_loc, "destination": dest_loc, "extensions": "all"},
            )
            resp.raise_for_status()
            route_obj = resp.json().get("route") or {}
            paths = route_obj.get("paths") or []
            if not paths:
                raise RuntimeError("Amap driving route empty")
            dist_km = round(float(paths[0].get("distance", 5000)) / 1000.0, 2)
            dur_min = max(8, round(float(paths[0].get("duration", 1200)) / 60.0))
            taxi_cost = float(route_obj.get("taxi_cost") or max(14.0, round(13 + dist_km * 2.6, 1)))
            return RoutePlanOutput(
                city=city_norm,
                origin_name=req.origin_name,
                destination_name=req.destination_name,
                mode="打车/网约车",
                distance_km=dist_km,
                duration_minutes=dur_min,
                cost_cny=round(taxi_cost, 1),
                summary=f"高德驾车/打车 {dist_km}km，约 {dur_min} 分钟（预估 {round(taxi_cost)} 元）",
            )

        resp = await client.get(
            "https://restapi.amap.com/v3/direction/transit/integrated",
            params={"key": settings.amap_api_key, "origin": orig_loc, "destination": dest_loc, "city": city_norm},
        )
        resp.raise_for_status()
        route_obj = resp.json().get("route") or {}
        transits = route_obj.get("transits") or []
        if not transits:
            dist_km = haversine_km(orig_loc, dest_loc)
            dur_min = max(8, int(dist_km * 14))
            return RoutePlanOutput(
                city=city_norm,
                origin_name=req.origin_name,
                destination_name=req.destination_name,
                mode="步行直达",
                distance_km=dist_km,
                duration_minutes=dur_min,
                cost_cny=0.0,
                summary=f"两景点相距 {dist_km}km，步行约 {dur_min} 分钟直达",
            )

        best = transits[0]
        dist_km = round(float(best.get("distance") or route_obj.get("distance") or 4500) / 1000.0, 2)
        dur_min = max(10, round(float(best.get("duration", 1500)) / 60.0))
        cost = float(best.get("cost") or 4.0)
        return RoutePlanOutput(
            city=city_norm,
            origin_name=req.origin_name,
            destination_name=req.destination_name,
            mode="地铁/公交",
            distance_km=dist_km,
            duration_minutes=dur_min,
            cost_cny=round(cost, 1),
            summary=f"高德公共交通 {dist_km}km，约 {dur_min} 分钟（票价 {round(cost, 1)} 元）",
        )


async def _amap_route_fallback(req: RoutePlanRequest) -> RoutePlanOutput:
    city_norm = normalize_city_name(req.city)
    loc1 = req.origin_location or _lookup_catalog_coords(city_norm, req.origin_name)
    loc2 = req.destination_location or _lookup_catalog_coords(city_norm, req.destination_name)
    straight_km = haversine_km(loc1, loc2) if (loc1 and loc2) else 4.2
    road_km = round(max(0.6, straight_km * 1.32), 2)

    if road_km <= 1.5 or req.mode == "walking":
        dur = max(8, int(road_km * 13))
        return RoutePlanOutput(
            city=city_norm,
            origin_name=req.origin_name,
            destination_name=req.destination_name,
            mode="步行",
            distance_km=road_km,
            duration_minutes=dur,
            cost_cny=0.0,
            summary=f"同片区步行 {road_km}km，约 {dur} 分钟",
        )

    if req.mode == "driving":
        dur = max(12, int(road_km * 2.5 + 6))
        cost = round(13.0 + max(0.0, road_km - 3.0) * 2.6, 1)
        return RoutePlanOutput(
            city=city_norm,
            origin_name=req.origin_name,
            destination_name=req.destination_name,
            mode="打车/网约车",
            distance_km=road_km,
            duration_minutes=dur,
            cost_cny=cost,
            summary=f"网约车 {road_km}km，约 {dur} 分钟（约 {cost} 元）",
        )

    dur = max(15, int(road_km * 3.8 + 10))
    cost = 3.0 if road_km < 6 else (4.0 if road_km < 14 else 6.0)
    return RoutePlanOutput(
        city=city_norm,
        origin_name=req.origin_name,
        destination_name=req.destination_name,
        mode="地铁/公交",
        distance_km=road_km,
        duration_minutes=dur,
        cost_cny=cost,
        summary=f"地铁/公交 {road_km}km，约 {dur} 分钟（票价 {int(cost)} 元）",
    )


async def plan_route_tool(req: RoutePlanRequest) -> ToolEnvelope[RoutePlanOutput]:
    live_fn = (lambda: _amap_route_live(req)) if settings.has_amap_key else None
    return await execute_resilient_tool(
        tool_name="amap_route_plan",
        cache_namespace="mcp_route",
        cache_params=req.model_dump(),
        ttl_seconds=settings.cache_ttl_route_seconds,
        output_model=RoutePlanOutput,
        primary_provider_name="amap_direction_api",
        primary_call=live_fn,
        fallback_provider_name="geo_transit_estimator",
        fallback_call=lambda: _amap_route_fallback(req),
    )
