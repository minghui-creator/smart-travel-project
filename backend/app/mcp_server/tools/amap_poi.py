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
    r"(?:校区|教学楼|办公楼|实验楼|委员会|办事处|政府|法院|检察院|公安局|派出所|停车场|充电站|公厕|卫生间|厕所|售票处|售票点|游客中心|管理处|服务中心|门卫|东门|西门|南门|北门|正门|入口|出口|地铁站|公交站|社区|宾馆|酒店|餐吧|餐厅|何以|印象·|·印象|沉浸式|VR体验|剧本杀|密室|摄影基地|婚纱|采摘园|农家乐|垂钓)"
)

_NICHE_INDUSTRY_MUSEUM_PATTERN = re.compile(
    r"(?:体育博物馆|税务博物馆|消防博物馆|电力博物馆|公安博物馆|邮政博物馆|水务博物馆|气象博物馆|粮食博物馆)"
)

# Official public adult admission reference (CNY) used ONLY when Amap v5 leaves `business.cost` empty
# (or falsely attaches an optional inner-pavilion fee to an open free landmark like 栈桥/信号山).
_EXPLICIT_FREE_LANDMARKS = (
    "栈桥", "五四广场", "奥帆中心", "小麦岛", "八大关", "太平角", "信号山", "老虎石海上公园",
    "火炬八街", "猫头山", "外滩", "武康路", "南京路步行街", "玄武湖", "老门东", "夫子庙",
    "西湖风景名胜区", "断桥残雪", "平江路", "山塘街", "金鸡湖", "宽窄巷子", "锦里", "人民公园",
    "什刹海", "南锣鼓巷", "前门大街", "橘子洲", "太平街", "五一广场", "大唐不夜城", "回民街",
    "环岛路", "沙坡尾", "中山路步行街", "曾厝垵", "东关街", "鲁迅故里", "西街", "开元寺", "蟳埔村",
    "牌坊街", "东西巷", "两江四湖", "象鼻山", "水上市场", "弹幕墙",
    "南京博物院", "苏州博物馆", "湖南博物院", "湖南省博物馆", "洛阳博物馆", "中国陶瓷博物馆",
    "景德镇中国陶瓷博物馆", "大同市博物馆", "陕西历史博物馆", "成都博物馆", "浙江省博物馆",
)

_KNOWN_PAID_LANDMARK_TICKETS_CNY: tuple[tuple[str, float], ...] = (
    ("东方明珠", 199.0),
    ("黄山风景区", 190.0),
    ("乌镇西栅", 150.0),
    ("西栅", 150.0),
    ("秦始皇帝陵", 120.0),
    ("兵马俑", 120.0),
    ("云冈石窟", 120.0),
    ("悬空寺", 115.0),
    ("瘦西湖", 100.0),
    ("宏村", 94.0),
    ("西递", 94.0),
    ("鼓浪屿", 90.0),
    ("崂山", 90.0),
    ("龙门石窟", 90.0),
    ("乐山大佛", 80.0),
    ("灵隐", 75.0),
    ("飞来峰", 75.0),
    ("拙政园", 70.0),
    ("虎丘", 70.0),
    ("明孝陵", 70.0),
    ("故宫", 60.0),
    ("大明宫", 60.0),
    ("青岛啤酒博物馆", 60.0),
    ("留园", 55.0),
    ("大熊猫繁育研究基地", 55.0),
    ("西安城墙", 54.0),
    ("杜甫草堂", 50.0),
    ("武侯祠", 50.0),
    ("个园", 45.0),
    ("何园", 45.0),
    ("雷峰塔", 40.0),
    ("狮子林", 40.0),
    ("豫园", 40.0),
    ("沈园", 40.0),
    ("大慈恩寺", 40.0),
    ("大雁塔", 40.0),
    ("总统府", 35.0),
    ("鸽子窝", 35.0),
    ("颐和园", 30.0),
    ("钟楼", 30.0),
    ("鼓楼", 30.0),
    ("台城", 30.0),
    ("南京城墙", 30.0),
    ("植物园", 30.0),
    ("民俗园", 30.0),
    ("寒山寺", 20.0),
    ("胡雪岩旧居", 20.0),
    ("木心美术馆", 20.0),
    ("广济桥", 20.0),
    ("天坛", 15.0),
    ("北海公园", 10.0),
    ("景山公园", 2.0),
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
    """Extract canonical landmark stem so near-duplicates and parent-child complexes deduplicate."""
    s = re.sub(r"（.*?）|\(.*?\)", "", name).strip()
    if any(k in s for k in ("兵马俑", "秦始皇")):
        return "秦始皇帝陵兵马俑"
    if any(k in s for k in ("灵隐", "飞来峰")):
        return "灵隐飞来峰"
    if "木心美术馆" in s:
        return "木心美术馆"
    if "鼓浪屿" in s:
        return "鼓浪屿"
    if "大雁塔" in s or "大慈恩寺" in s:
        return "大慈恩寺大雁塔"
    if "-" in s:
        s = s.split("-", 1)[0].strip()
    if city_norm and s.startswith(city_norm) and len(s) > len(city_norm) + 1:
        s = s[len(city_norm) :].strip()
    s = re.sub(r"^(?:印象|中国|山东|江苏|浙江|四川|陕西|湖南|福建|河南|山西|国家级|省级|市级)", "", s)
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
    if (
        any(k in name for k in ("博物", "纪念馆", "美术馆"))
        and not closed_days
        and "东馆" not in name
        and "啤酒" not in name
        and "失恋" not in name
    ):
        closed_days = [0]
    if any(k in name for k in ("故宫", "中山陵", "总统府")) or name in ("豫园", "上海豫园"):
        if 0 not in closed_days:
            closed_days.append(0)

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
        if is_general_kw and _NICHE_INDUSTRY_MUSEUM_PATTERN.search(name):
            continue
        if "豫园老街" in name and "豫园老街" not in raw_kw:
            continue
        if "木心美术馆" in name:
            name = "木心美术馆"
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

        # Priority 1: Explicit free open landmarks (prevents optional inner-pavilion fee false positives)
        # Priority 2: Live Amap cost (> 0); Priority 3: Curated catalog or public 5A/4A tariff reference
        ticket_cost = 0.0
        raw_cost = biz.get("cost")
        is_explicit_free = any(fk in name for fk in _EXPLICIT_FREE_LANDMARKS) and "植物园" not in name and "啤酒博物馆" not in name
        if is_explicit_free:
            ticket_cost = 0.0
        else:
            parsed_amap_cost: float | None = None
            if raw_cost and isinstance(raw_cost, (str, int, float)):
                try:
                    val = float(str(raw_cost).split(";")[0])
                    if val > 0:
                        parsed_amap_cost = val
                except ValueError:
                    parsed_amap_cost = None
            if parsed_amap_cost is not None:
                ticket_cost = parsed_amap_cost
            elif "ticket_cost_cny" in enrich and float(enrich["ticket_cost_cny"]) > 0:
                ticket_cost = float(enrich["ticket_cost_cny"])
            else:
                for kw_ref, ref_price in _KNOWN_PAID_LANDMARK_TICKETS_CNY:
                    if kw_ref in name:
                        ticket_cost = ref_price
                        break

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
        cache_namespace="mcp_poi_v5",
        cache_params=req.model_dump(),
        ttl_seconds=settings.cache_ttl_poi_seconds,
        output_model=POISearchOutput,
        primary_provider_name="amap_web_api",
        primary_call=live_fn,
        fallback_provider_name="curated_city_catalog",
        fallback_call=lambda: _amap_poi_fallback(req),
    )
