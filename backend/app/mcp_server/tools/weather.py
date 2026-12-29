from __future__ import annotations

from datetime import date, timedelta

import httpx

from app.core.config import settings
from app.mcp_server.catalog import get_city_catalog, normalize_city_name
from app.mcp_server.resilience import amap_rate_limiter, execute_resilient_tool
from app.mcp_server.schemas import DailyWeatherItem, ToolEnvelope, WeatherQueryOutput, WeatherQueryRequest
from app.schemas.domain import resolve_upcoming_saturday


def _parse_base_date(date_str: str) -> date:
    if date_str:
        try:
            return date.fromisoformat(date_str)
        except ValueError:
            pass
    return resolve_upcoming_saturday()


async def _amap_weather_live(req: WeatherQueryRequest) -> WeatherQueryOutput:
    await amap_rate_limiter.acquire()
    city_norm = normalize_city_name(req.city)
    city_cat = get_city_catalog(city_norm)
    city_param = city_cat["adcode"] if city_cat and "adcode" in city_cat else city_norm

    async with httpx.AsyncClient(timeout=settings.mcp_tool_timeout_seconds, trust_env=False) as client:
        resp = await client.get(
            "https://restapi.amap.com/v3/weather/weatherInfo",
            params={"key": settings.amap_api_key, "city": city_param, "extensions": "all"},
        )
        resp.raise_for_status()
        body = resp.json()

        forecasts_raw = body.get("forecasts") or []
        # Scenic towns (e.g. 乌镇 / 莫干山) lack their own weather adcode; resolve parent county adcode via place search
        if not forecasts_raw:
            await amap_rate_limiter.acquire()
            r_pl = await client.get(
                "https://restapi.amap.com/v3/place/text",
                params={"key": settings.amap_api_key, "keywords": city_norm, "types": "190100|110000", "offset": 1, "page": 1},
            )
            pois = r_pl.json().get("pois") or []
            parent_adcode = str(pois[0].get("adcode") or pois[0].get("adname") or "") if pois else ""
            if parent_adcode:
                await amap_rate_limiter.acquire()
                resp = await client.get(
                    "https://restapi.amap.com/v3/weather/weatherInfo",
                    params={"key": settings.amap_api_key, "city": parent_adcode, "extensions": "all"},
                )
                resp.raise_for_status()
                body = resp.json()
                forecasts_raw = body.get("forecasts") or []
    if str(body.get("status")) != "1" or not forecasts_raw:
        raise RuntimeError(f"Amap weather error: {body.get('info', 'empty forecasts')}")

    casts = forecasts_raw[0].get("casts") or []
    if not casts:
        raise RuntimeError("Amap weather casts empty")

    items: list[DailyWeatherItem] = []
    base = _parse_base_date(req.start_date)
    for idx in range(req.days):
        target_d = (base + timedelta(days=idx)).isoformat()
        matched = next((c for c in casts if c.get("date") == target_d), casts[min(idx, len(casts) - 1)])
        day_w = str(matched.get("dayweather", "多云"))
        night_w = str(matched.get("nightweather", "晴"))
        t_max = int(matched.get("daytemp", 20))
        t_min = int(matched.get("nighttemp", 12))
        if t_min > t_max:
            t_min, t_max = t_max, t_min
        rain = any(k in day_w for k in ("雨", "雪", "暴"))
        items.append(
            DailyWeatherItem(
                date_str=target_d,
                day_weather=day_w,
                night_weather=night_w,
                temp_min=t_min,
                temp_max=t_max,
                wind=f"{matched.get('daywind', '东')}风{matched.get('daypower', '2')}级",
                rain_risk=rain,
            )
        )

    has_rain = any(x.rain_risk for x in items)
    avg_max = sum(x.temp_max for x in items) / max(1, len(items))
    advice = (
        "预计有降水时段，建议随身备伞并可适当增加博物馆/茶室等室内点位。"
        if has_rain
        else ("天气适宜户外漫步，早晚有温差建议备薄外套。" if avg_max < 22 else "气温偏暖注意防晒补水。")
    )
    return WeatherQueryOutput(city=city_norm, forecasts=items, clothing_advice=advice)


async def _weather_fallback(req: WeatherQueryRequest) -> WeatherQueryOutput:
    city_norm = normalize_city_name(req.city)
    city_cat = get_city_catalog(city_norm) or {}
    w_def = city_cat.get("weather_default") or {
        "day_weather": "多云转晴",
        "night_weather": "晴",
        "temp_min": 11,
        "temp_max": 19,
        "wind": "微风2级",
        "rain_risk": False,
    }
    base = _parse_base_date(req.start_date)
    items = [
        DailyWeatherItem(
            date_str=(base + timedelta(days=i)).isoformat(),
            day_weather=w_def["day_weather"],
            night_weather=w_def["night_weather"],
            temp_min=int(w_def["temp_min"]),
            temp_max=int(w_def["temp_max"]),
            wind=w_def.get("wind", "微风"),
            rain_risk=bool(w_def.get("rain_risk", False)),
        )
        for i in range(req.days)
    ]
    return WeatherQueryOutput(
        city=city_norm,
        forecasts=items,
        clothing_advice="气候平稳适宜出行，建议穿轻便步行鞋并备薄外套。",
    )


async def get_weather_tool(req: WeatherQueryRequest) -> ToolEnvelope[WeatherQueryOutput]:
    live_fn = (lambda: _amap_weather_live(req)) if settings.has_amap_key else None
    return await execute_resilient_tool(
        tool_name="weather_forecast",
        cache_namespace="mcp_weather",
        cache_params=req.model_dump(),
        ttl_seconds=settings.cache_ttl_weather_seconds,
        output_model=WeatherQueryOutput,
        primary_provider_name="amap_weather_api",
        primary_call=live_fn,
        fallback_provider_name="seasonal_climate_catalog",
        fallback_call=lambda: _weather_fallback(req),
    )
