from __future__ import annotations

import re
from typing import Any

import httpx

from app.core.config import settings
from app.mcp_server.catalog import get_city_catalog, normalize_city_name
from app.mcp_server.resilience import amap_rate_limiter, execute_resilient_tool
from app.mcp_server.schemas import POIResultItem, POISearchOutput, POISearchRequest, ToolEnvelope


def _strip_poi_affixes(city_norm: str, name: str) -> str:
    cleaned = re.sub(r"（.*?）|\(.*?\)|风景名胜区|风景区|景区", "", name).strip()
    if city_norm and cleaned.startswith(city_norm) and len(cleaned) > len(city_norm) + 1:
        cleaned = cleaned[len(city_norm) :].strip()
    return cleaned


_GENERIC_SUBTOKENS = {"景区", "公园", "联票", "外景", "往返船票", "观光小火车", "博物馆", "博物院", "古街", "历史街区"}


def _extract_core_aliases(city_norm: str, full_name: str) -> list[str]:
    stripped = _strip_poi_affixes(city_norm, full_name)
    parts = [stripped] + re.split(r"[与—\-/（()）含及、\s]+", full_name)
    aliases: list[str] = []
    for raw_p in parts:
        p = _strip_poi_affixes(city_norm, raw_p)
        p = re.sub(r"^(含|与|及)", "", p).strip()
        if len(p) >= 2 and p not in _GENERIC_SUBTOKENS and p not in aliases:
            aliases.append(p)
    return aliases


def _match_catalog_enrichment(city: str, poi_name: str) -> dict[str, Any] | None:
    city_norm = normalize_city_name(city)
    city_cat = get_city_catalog(city_norm)
    if not city_cat:
        return None
    query_aliases = _extract_core_aliases(city_norm, poi_name)
    for item in city_cat.get("pois", []):
        cat_aliases = _extract_core_aliases(city_norm, item["name"])
        for qa in query_aliases:
            for ca in cat_aliases:
                if qa == ca or (len(qa) >= 3 and qa in ca) or (len(ca) >= 3 and ca in qa):
                    return item
    return None


async def _amap_poi_live(req: POISearchRequest) -> POISearchOutput:
    await amap_rate_limiter.acquire()
    city_norm = normalize_city_name(req.city)
    city_cat = get_city_catalog(city_norm) or {}
    hotel_avg = float(city_cat.get("hotel_avg_cny", 250.0))
    meal_avg = float(city_cat.get("daily_meal_cny", 110.0))

    params = {
        "key": settings.amap_api_key,
        "keywords": req.keywords or "旅游景点",
        "city": city_norm,
        "citylimit": "true",
        "types": "110000|140100|140200",
        "offset": min(req.limit + 4, 15),
        "page": 1,
        "extensions": "all",
    }
    async with httpx.AsyncClient(timeout=settings.mcp_tool_timeout_seconds, trust_env=False) as client:
        resp = await client.get("https://restapi.amap.com/v3/place/text", params=params)
        resp.raise_for_status()
        payload = resp.json()

    if str(payload.get("status")) != "1":
        raise RuntimeError(f"Amap POI API error: {payload.get('info', 'unknown')}")

    items: list[POIResultItem] = []
    for raw in payload.get("pois", []):
        name = str(raw.get("name", "")).strip()
        if not name:
            continue
        enrich = _match_catalog_enrichment(city_norm, name) or {}
        biz = raw.get("business_ext") if isinstance(raw.get("business_ext"), dict) else {}

        raw_cost = biz.get("cost")
        ticket_cost = float(enrich.get("ticket_cost_cny", 0.0))
        if raw_cost and isinstance(raw_cost, (str, int, float)):
            try:
                parsed_cost = float(str(raw_cost).split(";")[0])
                if parsed_cost >= 0 and "ticket_cost_cny" not in enrich:
                    ticket_cost = parsed_cost
            except ValueError:
                pass

        raw_rating = biz.get("rating")
        rating = 4.7
        if raw_rating and isinstance(raw_rating, (str, int, float)):
            try:
                rating = float(raw_rating)
            except ValueError:
                rating = 4.7

        closed_days: list[int] = list(enrich.get("closed_weekdays", []))
        if ("博物" in name or "纪念馆" in name) and not closed_days and "东馆" not in name and "啤酒" not in name:
            closed_days = [0]

        indoor = bool(enrich.get("indoor", "博物" in name or "美术馆" in name or "纪念馆" in name))
        if req.exclude_Monday_closed and 0 in closed_days:
            continue
        if req.indoor_only and not indoor:
            continue

        open_time = str(biz.get("open_time") or biz.get("opentime2") or enrich.get("opening_hours") or "08:30-17:30")
        items.append(
            POIResultItem(
                poi_id=str(raw.get("id") or enrich.get("id") or f"AMAP-{len(items)+1}"),
                name=name,
                city=city_norm,
                category=str(raw.get("type", "风景名胜")).split(";")[0],
                address=str(raw.get("address") or enrich.get("address") or city_norm),
                location=str(raw.get("location") or enrich.get("location") or ""),
                ticket_cost_cny=ticket_cost,
                suggested_visit_minutes=int(enrich.get("visit_minutes", 120)),
                opening_hours=open_time,
                closed_weekdays=closed_days,
                indoor=indoor,
                area=str(raw.get("adname") or enrich.get("area") or city_norm),
                rating=rating,
                highlights=str(enrich.get("highlights") or f"{city_norm}知名景点（高德评分 {rating}）"),
                reservation_tip=str(enrich.get("reservation_tip") or ("周一闭馆需提前预约" if 0 in closed_days else "出行前可留意景区官方预约公告")),
            )
        )
        if len(items) >= req.limit:
            break

    if len(items) < min(3, req.limit) and city_cat:
        existing_names = {x.name for x in items}
        for fb in _build_fallback_items(req, city_norm, city_cat):
            if fb.name not in existing_names:
                items.append(fb)
            if len(items) >= req.limit:
                break

    return POISearchOutput(
        city=city_norm,
        keywords=req.keywords,
        items=items,
        hotel_avg_cny=hotel_avg,
        daily_meal_cny=meal_avg,
    )


def _build_fallback_items(req: POISearchRequest, city_norm: str, city_cat: dict[str, Any]) -> list[POIResultItem]:
    kw_tokens = [k.strip() for k in re.split(r"[\s,，、]+", req.keywords) if k.strip() and k.strip() != "景点"]
    raw_pois = city_cat.get("pois", [])
    matched: list[dict[str, Any]] = []
    others: list[dict[str, Any]] = []

    for p in raw_pois:
        closed_days = p.get("closed_weekdays", [])
        if req.exclude_Monday_closed and 0 in closed_days:
            continue
        if req.indoor_only and not p.get("indoor", False):
            continue
        haystack = f"{p['name']} {p.get('category', '')} {p.get('area', '')} {p.get('highlights', '')}"
        if kw_tokens and any(tok in haystack for tok in kw_tokens):
            matched.append(p)
        else:
            others.append(p)

    ordered = matched + others
    return [
        POIResultItem(
            poi_id=p["id"],
            name=p["name"],
            city=city_norm,
            category=p.get("category", "景点"),
            address=p.get("address", ""),
            location=p.get("location", ""),
            ticket_cost_cny=float(p.get("ticket_cost_cny", 0.0)),
            suggested_visit_minutes=int(p.get("visit_minutes", 120)),
            opening_hours=p.get("opening_hours", "08:30-17:30"),
            closed_weekdays=list(p.get("closed_weekdays", [])),
            indoor=bool(p.get("indoor", False)),
            area=p.get("area", ""),
            rating=4.8,
            highlights=p.get("highlights", ""),
            reservation_tip=p.get("reservation_tip", ""),
        )
        for p in ordered[: req.limit]
    ]


async def _amap_poi_fallback(req: POISearchRequest) -> POISearchOutput:
    city_norm = normalize_city_name(req.city)
    city_cat = get_city_catalog(city_norm)
    if city_cat:
        items = _build_fallback_items(req, city_norm, city_cat)
        return POISearchOutput(
            city=city_norm,
            keywords=req.keywords,
            items=items,
            hotel_avg_cny=float(city_cat.get("hotel_avg_cny", 250.0)),
            daily_meal_cny=float(city_cat.get("daily_meal_cny", 110.0)),
        )

    generic_items = [
        POIResultItem(
            poi_id=f"GEN-{city_norm}-01",
            name=f"{city_norm}历史文化街区",
            city=city_norm,
            category="历史街区",
            address=f"{city_norm}老城区",
            ticket_cost_cny=0.0,
            suggested_visit_minutes=150,
            opening_hours="00:00-23:59",
            highlights=f"{city_norm}传统街巷与地道小吃片区",
            reservation_tip="免费开放",
        ),
        POIResultItem(
            poi_id=f"GEN-{city_norm}-02",
            name=f"{city_norm}市博物馆",
            city=city_norm,
            category="博物馆",
            address=f"{city_norm}文化中心",
            ticket_cost_cny=0.0,
            suggested_visit_minutes=120,
            opening_hours="09:00-17:00",
            closed_weekdays=[0],
            indoor=True,
            highlights=f"{city_norm}历史人文馆藏陈列",
            reservation_tip="周一闭馆，需提前预约",
        ),
    ]
    return POISearchOutput(city=city_norm, keywords=req.keywords, items=generic_items[: req.limit])


async def search_pois_tool(req: POISearchRequest) -> ToolEnvelope[POISearchOutput]:
    live_fn = (lambda: _amap_poi_live(req)) if settings.has_amap_key else None
    return await execute_resilient_tool(
        tool_name="amap_poi_search",
        cache_namespace="mcp_poi",
        cache_params=req.model_dump(),
        ttl_seconds=settings.cache_ttl_poi_seconds,
        output_model=POISearchOutput,
        primary_provider_name="amap_web_api",
        primary_call=live_fn,
        fallback_provider_name="curated_city_catalog",
        fallback_call=lambda: _amap_poi_fallback(req),
    )
