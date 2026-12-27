from __future__ import annotations

import json
import math
from functools import lru_cache
from typing import Any

from app.core.config import DATA_DIR


@lru_cache(maxsize=1)
def load_fallback_catalog() -> dict[str, Any]:
    fp = DATA_DIR / "fallback_catalog.json"
    if not fp.exists():
        return {"cities": {}, "intercity_routes": {}}
    return json.loads(fp.read_text(encoding="utf-8"))


def normalize_city_name(city: str) -> str:
    return city.strip().replace("市", "").replace("特别行政区", "")


def get_city_catalog(city: str) -> dict[str, Any] | None:
    cat = load_fallback_catalog()
    norm = normalize_city_name(city)
    cities = cat.get("cities", {})
    if norm in cities:
        return cities[norm]
    for k, v in cities.items():
        if norm and (norm in k or k in norm):
            return v
    return None


def parse_lng_lat(loc: str) -> tuple[float, float] | None:
    if not loc or "," not in loc:
        return None
    try:
        lng_s, lat_s = loc.split(",", 1)
        return float(lng_s.strip()), float(lat_s.strip())
    except ValueError:
        return None


def haversine_km(loc1: str, loc2: str) -> float:
    p1 = parse_lng_lat(loc1)
    p2 = parse_lng_lat(loc2)
    if not p1 or not p2:
        return 5.2
    lng1, lat1 = map(math.radians, p1)
    lng2, lat2 = map(math.radians, p2)
    dlng = lng2 - lng1
    dlat = lat2 - lat1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlng / 2) ** 2
    c = 2 * math.asin(math.sqrt(a))
    return round(6371.0 * c, 2)
