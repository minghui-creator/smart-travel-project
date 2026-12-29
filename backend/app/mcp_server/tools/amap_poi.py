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


_NOISE_POI_PATTERN = re.compile(
    r"(?:校区|教学楼|办公楼|实验楼|委员会|办事处|政府|法院|检察院|公安局|派出所|停车场|充电站|公厕|卫生间|厕所|售票处|游客中心|管理处|服务中心|门卫|东门|西门|南门|北门|正门|入口|出口|地铁站|公交站|社区|宾馆|酒店|餐吧|餐厅)"
)

_EXCLUDED_TYPECODE_PREFIXES = (
    "05",  # 餐饮服务
    "0601", "0602", "0603", "0604",  # 商场超市/专卖店 (保留0610步行街)
    "07",  # 生活服务
    "09",  # 医疗保健
    "10",  # 住宿服务
    "12",  # 商务住宅
    "13",  # 政府机构及社会团体
    "15",  # 交通设施服务(地铁站/公交站/停车场)
    "16",  # 金融保险
    "17",  # 公司企业
    "18",  # 道路附属设施
    "20",  # 公共设施(公厕等)
)


def poi_dedup_stem(city_norm: str, name: str) -> str:
    """Extract canonical landmark stem so near-duplicates like '凤凰岛旅游度假区' & '印象凤凰岛' deduplicate."""
    s = re.sub(r"（.*?）|\(.*?\)", "", name).strip()
    if "-" in s:
        s = s.split("-", 1)[0].strip()
    if city_norm and s.startswith(city_norm) and len(s) > len(city_norm) + 1:
        s = s[len(city_norm) :].strip()
    s = re.sub(r"^(?:印象|中国|山东|江苏|浙江|四川|陕西|湖南|福建|国家级|省级|市级)", "", s)
    s = re.sub(r"(?:国家级风景名胜区|省级旅游度假区|国家地质公园|旅游度假区|风景名胜区|历史文化街区|风景区|度假区|旅游区|景区|公园)$", "", s)
    return s.strip() or name.strip()


def _parse_v5_opening_and_closures(biz: dict[str, Any], name: str, enrich: dict[str, Any]) -> tuple[str, list[int]]:
    raw_week = str(biz.get("opentime_week") or "")
    raw_today = str(biz.get("opentime_today") or "")
    combined = f"{raw_week} {raw_today}".strip()

    closed_days: list[int] = []
    if any(k in combined for k in ("周一 全天关闭", "周一关闭", "周一闭馆", "周一不开放", "每周一闭")):
        closed_days.append(0)
    if any(k in combined for k in ("周二 全天关闭", "周二关闭", "周二闭馆")):
        closed_days.append(1)
    if not closed_days:
        closed_days = list(enrich.get("closed_weekdays", []))
    if ("博物" in name or "纪念馆" in name) and not closed_days and "东馆" not in name and "啤酒" not in name:
        closed_days = [0]

    if "24小时" in combined or "全天开放" in combined or "00:00-24:00" in combined:
        open_str = "00:00-23:59"
    else:
        m_win = re.search(r"(\d{1,2}:\d{2}\s*-\s*\d{1,2}:\d{2})", raw_today) or re.search(
            r"(\d{1,2}:\d{2}\s*-\s*\d{1,2}:\d{2})", raw_week
        )
        if m_win:
            open_str = m_win.group(1).replace(" ", "")
            if open_str == "00:00-24:00":
                open_str = "00:00-23:59"
        else:
            open_str = str(enrich.get("opening_hours") or "08:30-17:30")
    return open_str, closed_days


async def _amap_poi_live(req: POISearchRequest) -> POISearchOutput:
    await amap_rate_limiter.acquire()
    city_norm = normalize_city_name(req.city)
    city_cat = get_city_catalog(city_norm) or {}
    hotel_avg = float(city_cat.get("hotel_avg_cny", 220.0))
    meal_avg = float(city_cat.get("daily_meal_cny", 100.0))

    raw_kw = (req.keywords or "").strip()
    is_general_kw = raw_kw in ("", "景点", "旅游景点", "热门景点", "风景名胜 旅游景点", "风景名胜")
    search_kw = "旅游景点" if is_general_kw else raw_kw

    query_params: dict[str, Any] = {
        "key": settings.amap_api_key,
        "keywords": search_kw,
        "region": city_norm,
        "city_limit": "true",
        "page_size": min(req.limit + 8, 20),
        "page_num": 1,
        "show_fields": "business",
    }
    if is_general_kw:
        query_params["types"] = "110000|110100|110200|140100|140200|080109"

    async with httpx.AsyncClient(timeout=settings.mcp_tool_timeout_seconds, trust_env=False) as client:
        resp = await client.get(
            "https://restapi.amap.com/v5/place/text",
            params=query_params,
        )
        resp.raise_for_status()
        payload = resp.json()

        # If region-strict search yielded nothing (e.g. scenic town name like 乌镇/莫干山), retry without city_limit
        if str(payload.get("status")) == "1" and not payload.get("pois"):
            await amap_rate_limiter.acquire()
            fallback_params: dict[str, Any] = {
                "key": settings.amap_api_key,
                "keywords": f"{city_norm} {search_kw}",
                "page_size": min(req.limit + 6, 20),
                "page_num": 1,
                "show_fields": "business",
            }
            if is_general_kw:
                fallback_params["types"] = "110000|110100|110200|140100|140200|080109"
            resp = await client.get(
                "https://restapi.amap.com/v5/place/text",
                params=fallback_params,
            )
            resp.raise_for_status()
            payload = resp.json()

    if str(payload.get("status")) != "1":
        raise RuntimeError(f"Amap POI API error: {payload.get('info', 'unknown')}")

    items: list[POIResultItem] = []
    seen_names: set[str] = set()
    seen_stems: set[str] = set()
    for raw in payload.get("pois", []):
        raw_name = str(raw.get("name", "")).strip()
        typecode = str(raw.get("typecode") or "")
        if not raw_name or typecode.startswith(_EXCLUDED_TYPECODE_PREFIXES):
            continue

        # Handle seasonal "(暂停营业)" / "(暂停开放)" tags from Amap v5:
        # Outdoor coastal beaches / parks remain open for seaside walks in winter; indoor closed venues are skipped.
        winter_beach_note = ""
        if any(tag in raw_name for tag in ("暂停营业", "暂停开放", "装修中", "闭馆")):
            if any(k in raw_name for k in ("海水浴场", "海滩", "沙滩", "公园", "栈桥", "广场")):
                raw_name = re.sub(r"[（(](?:暂停营业|暂停开放)[)）]", "", raw_name).strip()
                winter_beach_note = "非泳期暂停下海游泳服务，海岸沙滩与堤坝礁石全天免费开放漫步观海"
            else:
                continue

        name = raw_name
        if name in seen_names or _NOISE_POI_PATTERN.search(name):
            continue
        # Normalize hyphenated or unhyphenated sub-spots inside a parent scenic area
        # (e.g. "青岛崂山国家级风景名胜区-海狮石" or "青岛崂山国家级风景名胜区天心池" -> "青岛崂山风景区")
        if "-" in name and name.split("-", 1)[1].strip() not in raw_kw:
            parent_name = re.sub(r"(?:国家级|省级)", "", name.split("-", 1)[0]).strip()
            if len(parent_name) >= 3:
                name = parent_name
        m_sub = re.match(r"^(.+?(?:国家级|省级)?(?:风景名胜区|旅游度假区))([\u4e00-\u9fff]{2,6})$", name)
        if m_sub and m_sub.group(2) not in raw_kw:
            name = re.sub(r"(?:国家级|省级)", "", m_sub.group(1)).strip()
        stem = poi_dedup_stem(city_norm, name)
        if name in seen_names or (stem and stem in seen_stems):
            continue

        biz = raw.get("business") if isinstance(raw.get("business"), dict) else {}
        raw_rating = biz.get("rating")
        rating = 4.6
        if raw_rating and isinstance(raw_rating, (str, int, float)):
            try:
                rating = float(raw_rating)
            except ValueError:
                rating = 4.6
        if rating < 3.8 and len(payload.get("pois", [])) > 5:
            continue

        seen_names.add(name)
        if stem:
            seen_stems.add(stem)
        enrich = _match_catalog_enrichment(city_norm, name) or {}

        # Priority 1: Live Amap cost; Priority 2: Known 5A ticket reference if Amap omitted cost
        ticket_cost = 0.0
        raw_cost = biz.get("cost")
        if raw_cost and isinstance(raw_cost, (str, int, float)):
            try:
                parsed_cost = float(str(raw_cost).split(";")[0])
                if parsed_cost >= 0:
                    ticket_cost = parsed_cost
            except ValueError:
                ticket_cost = float(enrich.get("ticket_cost_cny", 0.0))
        elif "ticket_cost_cny" in enrich:
            ticket_cost = float(enrich["ticket_cost_cny"])

        open_time, closed_days = _parse_v5_opening_and_closures(biz, name, enrich)
        indoor = bool(enrich.get("indoor", "博物" in name or "美术馆" in name or "纪念馆" in name))
        if req.exclude_Monday_closed and 0 in closed_days:
            continue
        if req.indoor_only and not indoor:
            continue

        tag_label = str(biz.get("keytag") or biz.get("rectag") or str(raw.get("type", "风景名胜")).split(";")[-1]).strip()
        alias_str = f"（又名{biz['alias']}）" if biz.get("alias") else ""
        area_str = str(biz.get("business_area") or raw.get("adname") or raw.get("cityname") or city_norm)
        addr_str = str(raw.get("address") or area_str)

        live_highlight_parts = [p for p in (tag_label + alias_str, f"高德评分 {rating}", f"位于{area_str}（{addr_str}）") if p]
        highlights_text = str(enrich.get("highlights") or " · ".join(live_highlight_parts))

        raw_week_tip = str(biz.get("opentime_week") or "")
        if winter_beach_note:
            open_time = "00:00-23:59"
            res_tip = winter_beach_note
        elif "周一" in raw_week_tip and ("关闭" in raw_week_tip or "闭馆" in raw_week_tip):
            res_tip = "每周一闭馆维护，出行前请留意开放时段"
        elif enrich.get("reservation_tip"):
            res_tip = str(enrich["reservation_tip"])
        elif 0 in closed_days:
            res_tip = "周一闭馆，建议提前查询公众号预约要求"
        else:
            res_tip = "建议按景区当日公示开放时间合理安排游览"

        items.append(
            POIResultItem(
                poi_id=str(raw.get("id") or f"AMAP-{len(items)+1}"),
                name=name,
                city=city_norm,
                category=tag_label or "风景名胜",
                address=addr_str,
                location=str(raw.get("location") or ""),
                ticket_cost_cny=ticket_cost,
                suggested_visit_minutes=int(enrich.get("visit_minutes", 120 if "公园" not in name else 90)),
                opening_hours=open_time,
                closed_weekdays=closed_days,
                indoor=indoor,
                area=area_str,
                rating=rating,
                highlights=highlights_text,
                reservation_tip=res_tip,
            )
        )
        if len(items) >= req.limit:
            break

    if not items and city_cat:
        items = _build_fallback_items(req, city_norm, city_cat)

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
        cache_namespace="mcp_poi_v4",
        cache_params=req.model_dump(),
        ttl_seconds=settings.cache_ttl_poi_seconds,
        output_model=POISearchOutput,
        primary_provider_name="amap_web_api",
        primary_call=live_fn,
        fallback_provider_name="curated_city_catalog",
        fallback_call=lambda: _amap_poi_fallback(req),
    )
