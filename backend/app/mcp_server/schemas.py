from __future__ import annotations

from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")


class ToolEnvelope(BaseModel, Generic[T]):
    """Unified Pydantic v2 response envelope across all MCP tools."""

    ok: bool = True
    tool_name: str
    provider: str
    cached: bool = False
    degraded: bool = False
    latency_ms: float = 0.0
    warning: str = ""
    data: T


class POISearchRequest(BaseModel):
    city: str = Field(description="目标城市名，如：杭州、苏州、南京")
    keywords: str = Field(default="景点", description="检索关键词")
    exclude_Monday_closed: bool = Field(default=False, description="是否过滤周一闭馆场馆")
    indoor_only: bool = Field(default=False, description="是否仅筛选室内场馆")
    limit: int = Field(default=8, ge=1, le=20)


class POIResultItem(BaseModel):
    poi_id: str
    name: str
    city: str
    category: str = "景点"
    address: str = ""
    location: str = Field(default="", description="经度,纬度")
    ticket_cost_cny: float = 0.0
    suggested_visit_minutes: int = 120
    opening_hours: str = "08:30-17:30"
    closed_weekdays: list[int] = Field(default_factory=list)
    indoor: bool = False
    area: str = ""
    rating: float = 4.7
    highlights: str = ""
    reservation_tip: str = ""


class POISearchOutput(BaseModel):
    city: str
    keywords: str
    items: list[POIResultItem] = Field(default_factory=list)
    hotel_avg_cny: float = 250.0
    daily_meal_cny: float = 110.0


class RoutePlanRequest(BaseModel):
    city: str
    origin_name: str
    destination_name: str
    origin_location: str = ""
    destination_location: str = ""
    mode: Literal["transit", "driving", "walking"] = "transit"


class RoutePlanOutput(BaseModel):
    city: str
    origin_name: str
    destination_name: str
    mode: str
    distance_km: float
    duration_minutes: int
    cost_cny: float
    summary: str


class WeatherQueryRequest(BaseModel):
    city: str
    start_date: str = ""
    days: int = Field(default=2, ge=1, le=7)


class DailyWeatherItem(BaseModel):
    date_str: str
    day_weather: str
    night_weather: str
    temp_min: int
    temp_max: int
    wind: str = "微风"
    rain_risk: bool = False


class WeatherQueryOutput(BaseModel):
    city: str
    forecasts: list[DailyWeatherItem] = Field(default_factory=list)
    clothing_advice: str = ""


class TicketQueryRequest(BaseModel):
    origin: str
    destination: str
    travel_date: str = ""
    return_date: str = ""


class TicketOption(BaseModel):
    train_no: str
    return_train_no: str
    mode: str = "高铁二等座"
    return_mode: str = ""
    depart_station: str
    arrive_station: str
    depart_time: str = "08:05"
    arrive_time: str = "09:20"
    return_depart_time: str = "18:30"
    return_arrive_time: str = "19:45"
    duration_minutes: int
    return_duration_minutes: int = 0
    one_way_price_cny: float
    return_price_cny: float = 0.0
    round_trip_price_cny: float
    transfer_note: str = ""


class TicketQueryOutput(BaseModel):
    origin: str
    destination: str
    same_city: bool = False
    route_type: Literal["direct_rail", "hub_transfer", "intercity_road", "offline_estimate"] = "direct_rail"
    recommended: TicketOption | None = None
    alternatives: list[str] = Field(default_factory=list)
