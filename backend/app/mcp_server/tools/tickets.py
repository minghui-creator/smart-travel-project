from __future__ import annotations

import json
import logging
import re
import time
from datetime import date, timedelta
from typing import Any

import httpx

from app.core.config import RUNTIME_DIR, settings
from app.mcp_server.catalog import get_city_catalog, haversine_km, load_fallback_catalog, normalize_city_name
from app.mcp_server.resilience import amap_rate_limiter, execute_resilient_tool
from app.mcp_server.schemas import TicketOption, TicketQueryOutput, TicketQueryRequest, ToolEnvelope
from app.schemas.domain import resolve_upcoming_saturday

logger = logging.getLogger(__name__)

_STATION_CACHE_FILE = RUNTIME_DIR / "12306_stations.json"
_STATION_MEM_CACHE: dict[str, str] = {}

_PROVINCE_RAIL_HUBS: dict[str, list[str]] = {
    "山东省": ["青岛", "烟台", "济南", "潍坊"],
    "江苏省": ["南京", "苏州", "徐州", "无锡"],
    "浙江省": ["杭州", "嘉兴", "宁波", "温州"],
    "安徽省": ["合肥", "黄山", "芜湖"],
    "福建省": ["厦门", "福州", "泉州"],
    "广东省": ["广州", "深圳", "珠海"],
    "四川省": ["成都", "绵阳", "乐山"],
    "湖北省": ["武汉", "宜昌"],
    "湖南省": ["长沙", "衡阳", "张家界"],
    "陕西省": ["西安", "宝鸡"],
    "河南省": ["郑州", "洛阳"],
    "河北省": ["石家庄", "保定", "秦皇岛"],
    "云南省": ["昆明", "大理", "丽江"],
    "江西省": ["南昌", "上饶", "九江"],
    "广西壮族自治区": ["南宁", "桂林", "柳州"],
    "辽宁省": ["沈阳", "大连"],
    "黑龙江省": ["哈尔滨"],
    "吉林省": ["长春", "延吉"],
    "山西省": ["太原", "大同"],
    "海南省": ["海口", "三亚"],
}


def _format_minutes_after(start_hhmm: str, add_min: int) -> str:
    try:
        h, m = map(int, start_hhmm.split(":"))
    except Exception:
        h, m = 8, 0
    total = (h * 60 + m + max(0, add_min)) % (24 * 60)
    return f"{total // 60:02d}:{total % 60:02d}"


def _hhmm_to_min(hhmm: str) -> int:
    try:
        h, m = map(int, hhmm.strip().split(":")[:2])
        return h * 60 + m
    except Exception:
        return 480


def _clamp_12306_date(raw_date: str, default_offset_days: int = 0) -> str:
    today = date.today()
    base_sat = resolve_upcoming_saturday(today) + timedelta(days=default_offset_days)
    target = base_sat
    if raw_date:
        try:
            target = date.fromisoformat(raw_date)
        except ValueError:
            target = base_sat

    if today <= target <= today + timedelta(days=14):
        return target.isoformat()

    # Map out-of-window future/past date to same weekday within [today + 1, today + 7]
    for delta in range(1, 8):
        cand = today + timedelta(days=delta)
        if cand.weekday() == target.weekday():
            return cand.isoformat()
    return (today + timedelta(days=2)).isoformat()


_PROVINCE_PREFIX_RE = re.compile(
    r"^(?:山西|山东|江苏|浙江|安徽|福建|江西|广东|广西|河南|河北|湖南|湖北|四川|云南|贵州|陕西|甘肃|青海|辽宁|吉林|黑龙江|海南|内蒙古|新疆|西藏|宁夏)(?:省|自治区|壮族自治区|回族自治区|维吾尔自治区)?"
)


def _clean_admin_name(name: str) -> str:
    s = re.sub(r"(?:特别行政区|壮族自治区|回族自治区|维吾尔自治区|自治区|自治州|地区)$", "", name.strip())
    s_stripped = _PROVINCE_PREFIX_RE.sub("", s).strip()
    if len(s_stripped) >= 2:
        s = s_stripped
    if len(s) > 2 and s.endswith(("市", "县", "区", "镇")):
        s = s[:-1]
    return s.strip()


async def _load_12306_stations() -> dict[str, str]:
    global _STATION_MEM_CACHE
    if _STATION_MEM_CACHE:
        return _STATION_MEM_CACHE

    if _STATION_CACHE_FILE.exists():
        age_sec = time.time() - _STATION_CACHE_FILE.stat().st_mtime
        if age_sec < 7 * 86400:
            try:
                _STATION_MEM_CACHE = json.loads(_STATION_CACHE_FILE.read_text(encoding="utf-8"))
                if _STATION_MEM_CACHE:
                    return _STATION_MEM_CACHE
            except Exception:
                pass

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Referer": "https://kyfw.12306.cn/otn/leftTicket/init",
    }
    async with httpx.AsyncClient(timeout=10.0, trust_env=False, follow_redirects=True, headers=headers) as client:
        resp = await client.get("https://kyfw.12306.cn/otn/resources/js/framework/station_name.js")
        resp.raise_for_status()
        mapping: dict[str, str] = {}
        for m in re.finditer(r"@[^|]+\|([^|]+)\|([A-Z]+)\|", resp.text):
            mapping[m.group(1).strip()] = m.group(2).strip()

    if not mapping:
        raise RuntimeError("12306 station_name.js returned empty mapping")

    _STATION_MEM_CACHE = mapping
    try:
        _STATION_CACHE_FILE.write_text(json.dumps(mapping, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass
    return mapping


def _match_station_telecode(place_name: str, stations: dict[str, str]) -> tuple[str, str] | None:
    raw = place_name.strip()
    clean = _clean_admin_name(normalize_city_name(raw))
    candidates = [raw, clean]
    for suffix in ("南", "东", "北", "西"):
        candidates.append(f"{clean}{suffix}")
    for cand in candidates:
        if cand and cand in stations:
            return cand, stations[cand]
    return None


def _extract_12306_price_and_mode(dto: dict[str, Any], train_code: str) -> tuple[float, str] | None:
    train_cls = str(dto.get("train_class_name") or "")
    is_high_speed = (
        train_code.startswith(("G", "D", "C"))
        or train_cls.startswith(("高", "动", "城"))
        or bool(str(dto.get("zy_price") or "").strip().isdigit() and int(str(dto.get("zy_price"))) > 0)
    )
    seat_candidates = [
        ("ze_price", "高铁/动车二等座" if is_high_speed else "动集/快速二等座"),
        ("yz_price", "普速硬座"),
        ("wz_price", "二等/无座"),
        ("yw_price", "普速硬卧"),
        ("zy_price", "一等座"),
    ]
    for field, mode_label in seat_candidates:
        val = str(dto.get(field) or "").strip()
        if val and val.isdigit() and int(val) > 0:
            return round(int(val) / 10.0, 1), mode_label
    return None


async def _query_12306_public_trains(from_code: str, to_code: str, query_date: str) -> list[dict[str, Any]]:
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Referer": "https://kyfw.12306.cn/otn/leftTicket/init",
    }
    async with httpx.AsyncClient(timeout=10.0, trust_env=False, follow_redirects=True, headers=headers) as client:
        await client.get("https://kyfw.12306.cn/otn/leftTicket/init")
        resp = await client.get(
            "https://kyfw.12306.cn/otn/leftTicketPrice/queryAllPublicPrice",
            params={
                "leftTicketDTO.train_date": query_date,
                "leftTicketDTO.from_station": from_code,
                "leftTicketDTO.to_station": to_code,
                "purpose_codes": "ADULT",
            },
        )
        resp.raise_for_status()
        payload = resp.json()

    rows = payload.get("data") or []
    parsed: list[dict[str, Any]] = []
    for row in rows:
        dto = row.get("queryLeftNewDTO") or {}
        code = str(dto.get("station_train_code") or "").strip()
        lishi = str(dto.get("lishi") or "")
        if not code or not lishi or lishi.startswith("99"):
            continue
        price_mode = _extract_12306_price_and_mode(dto, code)
        if not price_mode:
            continue
        price_cny, mode_label = price_mode
        dur_parts = lishi.split(":")
        dur_min = int(dur_parts[0]) * 60 + int(dur_parts[1]) if len(dur_parts) == 2 else 120
        parsed.append(
            {
                "train_no": code,
                "mode": mode_label,
                "from_station": str(dto.get("from_station_name") or ""),
                "to_station": str(dto.get("to_station_name") or ""),
                "depart_time": str(dto.get("start_time") or "08:00"),
                "arrive_time": str(dto.get("arrive_time") or "10:00"),
                "duration_minutes": dur_min,
                "price_cny": price_cny,
            }
        )
    return parsed


def _station_penalty(city: str, station: str) -> float:
    """Prefer main city stations (上海/上海虹桥/上海南) over suburban/outer stations (金山北/松江)."""
    if not city or not station:
        return 0.0
    c = normalize_city_name(city)
    s = station.strip()
    if re.fullmatch(rf"{re.escape(c)}(?:站|东|南|西|北|虹桥|东站|南站|西站|北站|虹桥站)?", s):
        return 0.0
    return 120.0


def _train_type_penalty(train_no: str) -> float:
    """Prefer G/D/C high-speed/EMU trains over slow K/T/Z trains when available."""
    code = (train_no or "").strip().upper()
    if code.startswith(("G", "D", "C")):
        return 0.0
    return 110.0


def _pick_outbound_train(trains: list[dict[str, Any]], city: str = "", dest_city: str = "") -> dict[str, Any]:
    def _score(t: dict[str, Any]) -> float:
        dep = _hhmm_to_min(t["depart_time"])
        # Ideal weekend outbound departure: 07:00 - 10:20
        if 420 <= dep <= 620:
            time_pen = 0.0
        elif 370 <= dep < 420 or 620 < dep <= 760:
            time_pen = 80.0
        else:
            time_pen = 220.0
        return (
            float(t["duration_minutes"])
            + float(t["price_cny"]) * 0.35
            + time_pen
            + _train_type_penalty(str(t.get("train_no", "")))
            + _station_penalty(city, str(t.get("from_station", "")))
            + _station_penalty(dest_city, str(t.get("to_station", "")))
        )

    return min(trains, key=_score)


def _pick_feeder_leg1_train(trains: list[dict[str, Any]], city: str = "") -> dict[str, Any]:
    """For 2-leg rail transfer, strongly prefer morning/midday Leg 1 arrivals so Leg 2 connects same day."""
    def _score(t: dict[str, Any]) -> float:
        arr = _hhmm_to_min(t["arrive_time"])
        dep = _hhmm_to_min(t["depart_time"])
        if 420 <= arr <= 870 and dep >= 360:
            time_pen = 0.0
        elif 870 < arr <= 1050:
            time_pen = 140.0
        else:
            time_pen = 600.0
        return (
            float(t["duration_minutes"])
            + float(t["price_cny"]) * 0.35
            + time_pen
            + _station_penalty(city, str(t.get("from_station", "")))
        )

    return min(trains, key=_score)


def _pick_return_train(trains: list[dict[str, Any]], city: str = "", dest_city: str = "") -> dict[str, Any]:
    def _score(t: dict[str, Any]) -> float:
        dep = _hhmm_to_min(t["depart_time"])
        # Ideal return departure: 17:00 - 20:40 so full Day 2 sightseeing is preserved
        if 1020 <= dep <= 1240:
            time_pen = 0.0
        elif 930 <= dep < 1020 or 1240 < dep <= 1300:
            time_pen = 55.0
        elif 780 <= dep < 930:
            time_pen = 135.0
        else:
            time_pen = 250.0
        return (
            float(t["duration_minutes"])
            + float(t["price_cny"]) * 0.35
            + time_pen
            + _train_type_penalty(str(t.get("train_no", "")))
            + _station_penalty(city, str(t.get("from_station", "")))
            + _station_penalty(dest_city, str(t.get("to_station", "")))
        )

    return min(trains, key=_score)


async def _amap_resolve_place_hierarchy(place: str) -> dict[str, str]:
    """Use Amap popularity-ranked place search to resolve exact coordinates + county/city/province."""
    if not settings.has_amap_key:
        return {}
    await amap_rate_limiter.acquire()
    async with httpx.AsyncClient(timeout=settings.mcp_tool_timeout_seconds, trust_env=False) as client:
        resp = await client.get(
            "https://restapi.amap.com/v3/place/text",
            params={
                "key": settings.amap_api_key,
                "keywords": place,
                "types": "190100|110000|150200",
                "offset": 1,
                "page": 1,
            },
        )
        resp.raise_for_status()
        pois = resp.json().get("pois") or []
        if not pois:
            return {}
        top = pois[0]
        return {
            "name": str(top.get("name") or place),
            "pname": str(top.get("pname") or ""),
            "cityname": str(top.get("cityname") or ""),
            "adname": str(top.get("adname") or ""),
            "location": str(top.get("location") or ""),
        }


async def _amap_road_and_bus_leg(
    orig_loc: str,
    dest_loc: str,
    orig_city: str,
    dest_city: str,
) -> dict[str, Any] | None:
    """Query live Amap driving & cross-city transit between two coordinates."""
    if not settings.has_amap_key or not orig_loc or not dest_loc:
        return None
    await amap_rate_limiter.acquire()
    async with httpx.AsyncClient(timeout=settings.mcp_tool_timeout_seconds, trust_env=False) as client:
        r_drv = await client.get(
            "https://restapi.amap.com/v3/direction/driving",
            params={
                "key": settings.amap_api_key,
                "origin": orig_loc,
                "destination": dest_loc,
                "extensions": "all",
            },
        )
        r_drv.raise_for_status()
        route_obj = r_drv.json().get("route") or {}
        paths = route_obj.get("paths") or []
        if not paths:
            return None
        road_km = round(float(paths[0].get("distance", 0)) / 1000.0, 1)
        drive_min = max(12, round(float(paths[0].get("duration", 1800)) / 60.0))
        taxi_cost = round(float(route_obj.get("taxi_cost") or max(20.0, 12.0 + road_km * 2.4)), 0)

        # Also check Amap integrated public transit / intercity bus when distance <= 130km
        bus_summary = ""
        bus_min = 0
        bus_cost = 0.0
        if road_km <= 130.0:
            try:
                await amap_rate_limiter.acquire()
                r_tr = await client.get(
                    "https://restapi.amap.com/v3/direction/transit/integrated",
                    params={
                        "key": settings.amap_api_key,
                        "origin": orig_loc,
                        "destination": dest_loc,
                        "city": orig_city or dest_city,
                        "cityd": dest_city or orig_city,
                    },
                )
                tr_list = (r_tr.json().get("route") or {}).get("transits") or []
                if tr_list:
                    best_tr = tr_list[0]
                    bus_min = max(15, round(float(best_tr.get("duration", 0)) / 60.0))
                    raw_c = best_tr.get("cost")
                    bus_cost = round(float(raw_c), 1) if raw_c and str(raw_c).replace(".", "").isdigit() else 0.0
                    bus_summary = f"高德公共交通约 {bus_min} 分钟"
            except Exception:
                pass

        # Intercity coach / shuttle realistic reference when Amap bus cost isn't itemized
        coach_cost = bus_cost if bus_cost > 0 else round(max(6.0, road_km * 0.42), 0)
        coach_min = bus_min if bus_min > 0 else int(drive_min * 1.25 + 15)
        return {
            "road_km": road_km,
            "drive_min": drive_min,
            "taxi_cost": taxi_cost,
            "coach_min": coach_min,
            "coach_cost": coach_cost,
            "bus_summary": bus_summary,
        }


async def _query_live_12306_and_amap(req: TicketQueryRequest) -> TicketQueryOutput:
    orig = normalize_city_name(req.origin)
    dest = normalize_city_name(req.destination)
    if not orig or orig == dest:
        return TicketQueryOutput(origin=orig or dest, destination=dest, same_city=True, recommended=None)

    out_date = _clamp_12306_date(req.travel_date, default_offset_days=0)
    ret_date = (
        _clamp_12306_date(req.return_date, default_offset_days=1)
        if req.return_date
        else _clamp_12306_date(
            (date.fromisoformat(out_date) + timedelta(days=1)).isoformat(),
            default_offset_days=1,
        )
    )

    stations = await _load_12306_stations()
    orig_st = _match_station_telecode(orig, stations)
    dest_st = _match_station_telecode(dest, stations)

    # 1. Direct 12306 rail query when both cities have railway stations
    if orig_st and dest_st:
        out_trains = await _query_12306_public_trains(orig_st[1], dest_st[1], out_date)
        if out_trains:
            ret_trains = await _query_12306_public_trains(dest_st[1], orig_st[1], ret_date)
            best_out = _pick_outbound_train(out_trains, orig, dest)
            best_ret = _pick_return_train(ret_trains, dest, orig) if ret_trains else None

            alt_lines = [
                f"去程备选 {t['train_no']} ({t['from_station']} {t['depart_time']}→{t['to_station']} {t['arrive_time']}, 历时{t['duration_minutes']}分, {t['price_cny']}元)"
                for t in out_trains
                if t["train_no"] != best_out["train_no"]
            ][:3]

            ret_price = float(best_ret["price_cny"]) if best_ret else float(best_out["price_cny"])
            ret_dur = int(best_ret["duration_minutes"]) if best_ret else int(best_out["duration_minutes"])
            ret_mode = str(best_ret["mode"]) if best_ret else str(best_out["mode"])
            ret_no = str(best_ret["train_no"]) if best_ret else f"{best_out['train_no']}(返)"
            ret_dep = str(best_ret["depart_time"]) if best_ret else "17:30"
            ret_arr = str(best_ret["arrive_time"]) if best_ret else _format_minutes_after("17:30", ret_dur)

            # Smart County-Station Upgrade:
            # If the ONLY direct train from a county station arrives very late (>= 20:00) AND returns very early (<= 09:00),
            # check if transferring via the nearby prefecture/provincial rail hub gives a daytime arrival + afternoon return!
            direct_wastes_two_days = (
                _hhmm_to_min(best_out["arrive_time"]) >= 20 * 60
                and best_ret is not None
                and _hhmm_to_min(ret_dep) <= 9 * 60
            )
            if direct_wastes_two_days:
                orig_geo_hint = await _amap_resolve_place_hierarchy(orig)
                nearby_hubs: list[str] = []
                for cand_hub in (
                    _clean_admin_name(orig_geo_hint.get("cityname", "")),
                    *_PROVINCE_RAIL_HUBS.get(orig_geo_hint.get("pname", ""), [])[:2],
                ):
                    if cand_hub and cand_hub not in (orig, dest, _clean_admin_name(orig), _clean_admin_name(dest)) and cand_hub not in nearby_hubs:
                        nearby_hubs.append(cand_hub)

                for nhub in nearby_hubs[:2]:
                    nhub_st = _match_station_telecode(nhub, stations)
                    if not nhub_st or nhub_st[1] in (orig_st[1], dest_st[1]):
                        continue
                    l1_list = await _query_12306_public_trains(orig_st[1], nhub_st[1], out_date)
                    l2_list = await _query_12306_public_trains(nhub_st[1], dest_st[1], out_date)
                    if not l1_list or not l2_list:
                        continue
                    best_upg: tuple[dict[str, Any], dict[str, Any]] | None = None
                    best_upg_sc = 1e9
                    for l1 in l1_list:
                        l1_arr = _hhmm_to_min(l1["arrive_time"])
                        l1_dep = _hhmm_to_min(l1["depart_time"])
                        if l1_dep < 390:
                            continue
                        for l2 in l2_list:
                            l2_dep = _hhmm_to_min(l2["depart_time"])
                            l2_arr = _hhmm_to_min(l2["arrive_time"])
                            wait_m = l2_dep - l1_arr
                            if 25 <= wait_m <= 180 and l2_arr <= _hhmm_to_min(best_out["arrive_time"]) - 150:
                                sc = (l2_arr - l1_dep) + (float(l1["price_cny"]) + float(l2["price_cny"])) * 0.35
                                if sc < best_upg_sc:
                                    best_upg_sc = sc
                                    best_upg = (l1, l2)
                    if best_upg is not None:
                        u1, u2 = best_upg
                        rl1_list = await _query_12306_public_trains(dest_st[1], nhub_st[1], ret_date)
                        rl2_list = await _query_12306_public_trains(nhub_st[1], orig_st[1], ret_date)
                        ret_pair: tuple[dict[str, Any], dict[str, Any]] | None = None
                        for rl1 in rl1_list:
                            if _hhmm_to_min(rl1["depart_time"]) < 10 * 60 + 30:
                                continue
                            rl1_arr = _hhmm_to_min(rl1["arrive_time"])
                            cands_rl2 = [
                                x for x in rl2_list if 22 <= (_hhmm_to_min(x["depart_time"]) - rl1_arr) <= 180
                            ]
                            if cands_rl2:
                                ret_pair = (rl1, min(cands_rl2, key=lambda x: _hhmm_to_min(x["arrive_time"])))
                                break

                        u_out_min = (
                            int(u1["duration_minutes"])
                            + (_hhmm_to_min(u2["depart_time"]) - _hhmm_to_min(u1["arrive_time"]))
                            + int(u2["duration_minutes"])
                        )
                        u_out_price = round(float(u1["price_cny"]) + float(u2["price_cny"]), 1)
                        if ret_pair:
                            ru1, ru2 = ret_pair
                            u_ret_min = (
                                int(ru1["duration_minutes"])
                                + (_hhmm_to_min(ru2["depart_time"]) - _hhmm_to_min(ru1["arrive_time"]))
                                + int(ru2["duration_minutes"])
                            )
                            u_ret_price = round(float(ru1["price_cny"]) + float(ru2["price_cny"]), 1)
                            u_ret_no = f"{ru1['train_no']}+{ru2['train_no']}(经{nhub})"
                            u_ret_dep = ru1["depart_time"]
                            u_ret_arr = ru2["arrive_time"]
                            ret_desc = (
                                f"返程 {ru1['train_no']}（{ru1['from_station']} {ru1['depart_time']}→{ru1['to_station']} {ru1['arrive_time']}）"
                                f"换乘 {ru2['train_no']}（{ru2['depart_time']}→{ru2['to_station']} {ru2['arrive_time']}，合计{u_ret_price}元）"
                            )
                        else:
                            u_ret_min = ret_dur
                            u_ret_price = ret_price
                            u_ret_no = ret_no
                            u_ret_dep = ret_dep
                            u_ret_arr = ret_arr
                            ret_desc = f"返程直达 {ret_no}（{ret_dep}→{ret_arr}，{ret_price}元）"

                        upg_note = (
                            f"直达车 {best_out['train_no']} 到站较晚（{best_out['depart_time']}→{best_out['arrive_time']}，{best_out['price_cny']}元）且直达返程 {ret_no} 发车较早（{ret_dep}），"
                            f"为留足首尾游玩时间，优选经【{nhub}】同日动车联程："
                            f"去程 {u1['train_no']}（{u1['from_station']} {u1['depart_time']}→{u1['to_station']} {u1['arrive_time']}）"
                            f"换乘 {u2['train_no']}（{u2['depart_time']}→{u2['to_station']} {u2['arrive_time']}，合计{u_out_price}元）；{ret_desc}。"
                            f"（如倾向免换乘，也可直接购买 {best_out['from_station']}⇄{best_out['to_station']} 直达 {best_out['train_no']}/{ret_no}）"
                        )
                        return TicketQueryOutput(
                            origin=orig,
                            destination=dest,
                            same_city=False,
                            route_type="hub_transfer",
                            recommended=TicketOption(
                                train_no=f"{u1['train_no']}+{u2['train_no']}(经{nhub})",
                                return_train_no=u_ret_no,
                                mode="高铁/动车同日联程",
                                return_mode="高铁/动车同日联程",
                                depart_station=u1["from_station"],
                                arrive_station=u2["to_station"],
                                depart_time=u1["depart_time"],
                                arrive_time=u2["arrive_time"],
                                return_depart_time=u_ret_dep,
                                return_arrive_time=u_ret_arr,
                                duration_minutes=u_out_min,
                                return_duration_minutes=u_ret_min,
                                one_way_price_cny=u_out_price,
                                return_price_cny=u_ret_price,
                                round_trip_price_cny=round(u_out_price + u_ret_price, 1),
                                transfer_note=upg_note,
                            ),
                            alternatives=[upg_note, *alt_lines],
                        )

            note_parts = []
            if alt_lines:
                note_parts.append("12306 实查直达备选：" + "；".join(alt_lines))
            if best_ret and _hhmm_to_min(ret_dep) < 840:
                note_parts.append(
                    f"注：{dest}直达返程车次 {ret_no} 发车较早（{ret_dep}），若希望最后一天玩到傍晚，可就近乘动车/城际大巴至邻近枢纽站中转晚班高铁返程"
                )

            return TicketQueryOutput(
                origin=orig,
                destination=dest,
                same_city=False,
                route_type="direct_rail",
                recommended=TicketOption(
                    train_no=best_out["train_no"],
                    return_train_no=ret_no,
                    mode=best_out["mode"],
                    return_mode=ret_mode,
                    depart_station=best_out["from_station"],
                    arrive_station=best_out["to_station"],
                    depart_time=best_out["depart_time"],
                    arrive_time=best_out["arrive_time"],
                    return_depart_time=ret_dep,
                    return_arrive_time=ret_arr,
                    duration_minutes=int(best_out["duration_minutes"]),
                    return_duration_minutes=ret_dur,
                    one_way_price_cny=float(best_out["price_cny"]),
                    return_price_cny=ret_price,
                    round_trip_price_cny=round(float(best_out["price_cny"]) + ret_price, 1),
                    transfer_note="。".join(note_parts),
                ),
                alternatives=alt_lines,
            )

    # 2. No direct train (or county/town without a train station): resolve via Amap + 12306 Hub Transfer!
    orig_geo = await _amap_resolve_place_hierarchy(orig)
    dest_geo = await _amap_resolve_place_hierarchy(dest)
    direct_road = await _amap_road_and_bus_leg(
        orig_geo.get("location", ""),
        dest_geo.get("location", ""),
        _clean_admin_name(orig_geo.get("cityname", "") or orig),
        _clean_admin_name(dest_geo.get("cityname", "") or dest),
    )

    # 2A. Short-distance neighboring town/county (<= 170 km): direct intercity bus / ride-share / taxi
    if direct_road and direct_road["road_km"] <= 170.0:
        use_taxi = direct_road["road_km"] <= 35.0
        one_way_cny = direct_road["taxi_cost"] if use_taxi else direct_road["coach_cost"]
        dur_m = direct_road["drive_min"] if use_taxi else direct_road["coach_min"]
        mode_str = "城际网约车/打车直达" if use_taxi else "城际客运大巴/公交直达"
        note = (
            f"12306 无直达火车；高德导航实测公路距离 {direct_road['road_km']} km："
            f"推荐乘城际客运大巴/景区巴士（约 {direct_road['coach_min']} 分钟，参考票价 {direct_road['coach_cost']:.0f} 元），"
            f"或打车/顺风车直达（约 {direct_road['drive_min']} 分钟，高德预估打车约 {direct_road['taxi_cost']:.0f} 元）"
        )
        return TicketQueryOutput(
            origin=orig,
            destination=dest,
            same_city=False,
            route_type="intercity_road",
            recommended=TicketOption(
                train_no="城际直达",
                return_train_no="城际返程",
                mode=mode_str,
                depart_station=f"{orig}汽车客运站/市区",
                arrive_station=f"{dest}客运站/景区",
                depart_time="08:30",
                arrive_time=_format_minutes_after("08:30", dur_m),
                return_depart_time="17:30",
                return_arrive_time=_format_minutes_after("17:30", dur_m),
                duration_minutes=dur_m,
                return_duration_minutes=dur_m,
                one_way_price_cny=one_way_cny,
                return_price_cny=one_way_cny,
                round_trip_price_cny=round(one_way_cny * 2, 1),
                transfer_note=note,
            ),
            alternatives=[note],
        )

    # 2B. Medium/Long distance without direct train: find nearest reachable 12306 Hub + Amap last-mile transfer!
    effective_orig_st = orig_st
    orig_prefix_note = ""
    if not effective_orig_st and orig_geo:
        for cand_o in (
            _clean_admin_name(orig_geo.get("adname", "")),
            _clean_admin_name(orig_geo.get("cityname", "")),
        ):
            st_m = _match_station_telecode(cand_o, stations) if cand_o else None
            if st_m:
                effective_orig_st = st_m
                orig_prefix_note = f"先由{orig}乘接驳车至{st_m[0]}站；"
                break

    hub_candidates: list[str] = []
    # Prioritize Origin's nearby provincial/prefecture HSR hub first (e.g. 县域支线站 -> 省会高铁枢纽站直达),
    # followed by Destination's prefecture/provincial HSR hubs (e.g. 乌镇 -> 桐乡站).
    for raw_h in (
        _clean_admin_name(dest_geo.get("adname", "")),
        _clean_admin_name(dest_geo.get("cityname", "")),
        _clean_admin_name(orig_geo.get("cityname", "")),
        *_PROVINCE_RAIL_HUBS.get(orig_geo.get("pname", ""), []),
        *_PROVINCE_RAIL_HUBS.get(dest_geo.get("pname", ""), []),
        "太原", "石家庄", "济南", "青岛", "徐州", "南京", "杭州", "上海", "武汉", "郑州", "成都", "西安", "广州",
    ):
        if raw_h and raw_h not in (orig, dest, _clean_admin_name(orig), _clean_admin_name(dest)) and raw_h not in hub_candidates:
            hub_candidates.append(raw_h)

    if effective_orig_st:
        for hub in hub_candidates[:10]:
            hub_st = _match_station_telecode(hub, stations)
            if not hub_st or hub_st[1] == effective_orig_st[1]:
                continue
            leg1_trains = await _query_12306_public_trains(effective_orig_st[1], hub_st[1], out_date)
            if not leg1_trains:
                continue

            # Case A: Destination has a railway station -> look for daytime 12306 rail-to-rail connection!
            if dest_st and dest_st[1] != hub_st[1]:
                leg2_trains = await _query_12306_public_trains(hub_st[1], dest_st[1], out_date)
                if leg2_trains:
                    best_pair: tuple[dict[str, Any], dict[str, Any]] | None = None
                    best_pair_score = 1e9
                    for l1 in leg1_trains:
                        l1_arr = _hhmm_to_min(l1["arrive_time"])
                        l1_dep = _hhmm_to_min(l1["depart_time"])
                        for l2 in leg2_trains:
                            l2_dep = _hhmm_to_min(l2["depart_time"])
                            wait_m = l2_dep - l1_arr
                            if 25 <= wait_m <= 210 and l2_dep >= l1_dep:
                                tot_m = int(l1["duration_minutes"]) + wait_m + int(l2["duration_minutes"])
                                tot_p = float(l1["price_cny"]) + float(l2["price_cny"])
                                dep_pen = 0.0 if 390 <= l1_dep <= 660 else 90.0
                                sc = tot_m + tot_p * 0.4 + dep_pen
                                if sc < best_pair_score:
                                    best_pair_score = sc
                                    best_pair = (l1, l2)
                    if best_pair is not None:
                        best_leg1, best_l2 = best_pair
                        ret_l1 = await _query_12306_public_trains(dest_st[1], hub_st[1], ret_date)
                        ret_l2 = await _query_12306_public_trains(hub_st[1], effective_orig_st[1], ret_date)
                        tot_out_min = (
                            int(best_leg1["duration_minutes"])
                            + (_hhmm_to_min(best_l2["depart_time"]) - _hhmm_to_min(best_leg1["arrive_time"]))
                            + int(best_l2["duration_minutes"])
                        )
                        out_price = round(float(best_leg1["price_cny"]) + float(best_l2["price_cny"]), 1)
                        ret_price = out_price
                        ret_dep_t = "14:00"
                        ret_arr_t = _format_minutes_after("14:00", tot_out_min)
                        ret_label = f"经{hub}高铁中转"
                        if ret_l1 and ret_l2:
                            for rl1 in ret_l1:
                                rl1_arr = _hhmm_to_min(rl1["arrive_time"])
                                matching_rl2 = [
                                    x for x in ret_l2 if 25 <= (_hhmm_to_min(x["depart_time"]) - rl1_arr) <= 210
                                ]
                                if matching_rl2 and _hhmm_to_min(rl1["depart_time"]) >= 720:
                                    rl2 = min(matching_rl2, key=lambda x: _hhmm_to_min(x["arrive_time"]))
                                    ret_price = round(float(rl1["price_cny"]) + float(rl2["price_cny"]), 1)
                                    ret_dep_t = rl1["depart_time"]
                                    ret_arr_t = rl2["arrive_time"]
                                    ret_label = f"{rl1['train_no']}+{rl2['train_no']}(经{hub})"
                                    break

                        note = (
                            f"{orig}至{dest}无直达列车，12306 优选经【{hub}】同日高铁联程："
                            f"第一程 {best_leg1['train_no']}（{best_leg1['from_station']} {best_leg1['depart_time']}→{best_leg1['to_station']} {best_leg1['arrive_time']}，{best_leg1['price_cny']}元）"
                            f" → 换乘第二程 {best_l2['train_no']}（{best_l2['from_station']} {best_l2['depart_time']}→{best_l2['to_station']} {best_l2['arrive_time']}，{best_l2['price_cny']}元）"
                        )
                        return TicketQueryOutput(
                            origin=orig,
                            destination=dest,
                            same_city=False,
                            route_type="hub_transfer",
                            recommended=TicketOption(
                                train_no=f"{best_leg1['train_no']}+{best_l2['train_no']}(经{hub})",
                                return_train_no=ret_label,
                                mode="高铁联程中转",
                                return_mode="高铁联程中转",
                                depart_station=best_leg1["from_station"],
                                arrive_station=best_l2["to_station"],
                                depart_time=best_leg1["depart_time"],
                                arrive_time=best_l2["arrive_time"],
                                return_depart_time=ret_dep_t,
                                return_arrive_time=ret_arr_t,
                                duration_minutes=tot_out_min,
                                return_duration_minutes=tot_out_min,
                                one_way_price_cny=out_price,
                                return_price_cny=ret_price,
                                round_trip_price_cny=round(out_price + ret_price, 1),
                                transfer_note=orig_prefix_note + note,
                            ),
                            alternatives=[note],
                        )

            # Case B: Last-mile bus/taxi transfer from Hub Station ONLY when Hub is genuinely close (<= 115 km)!
            # Never propose a 376 km midnight bus/taxi between major rail cities like Jinan -> Qingdao.
            best_leg1 = _pick_feeder_leg1_train(leg1_trains, orig)
            ret_leg1_trains = await _query_12306_public_trains(hub_st[1], effective_orig_st[1], ret_date)
            best_ret_leg1 = _pick_return_train(ret_leg1_trains, hub) if ret_leg1_trains else best_leg1

            hub_geo = await _amap_resolve_place_hierarchy(f"{best_leg1['to_station']}站")
            last_mile = await _amap_road_and_bus_leg(
                hub_geo.get("location", ""),
                dest_geo.get("location", ""),
                hub,
                dest,
            )
            if not last_mile or last_mile["road_km"] > 115.0:
                continue
            lm_km = last_mile["road_km"] if last_mile else 35.0
            lm_bus_min = last_mile["coach_min"] if last_mile else 50
            lm_bus_cny = last_mile["coach_cost"] if last_mile else 20.0
            lm_taxi_min = last_mile["drive_min"] if last_mile else 38
            lm_taxi_cny = last_mile["taxi_cost"] if last_mile else 85.0

            tot_out_min = int(best_leg1["duration_minutes"]) + 20 + lm_bus_min
            tot_ret_min = int(best_ret_leg1["duration_minutes"]) + 20 + lm_bus_min
            out_price = round(float(best_leg1["price_cny"]) + lm_bus_cny, 1)
            ret_price = round(float(best_ret_leg1["price_cny"]) + lm_bus_cny, 1)
            out_arr = _format_minutes_after(best_leg1["arrive_time"], 20 + lm_bus_min)
            ret_dep = _format_minutes_after(best_ret_leg1["depart_time"], -(25 + lm_bus_min))

            note = (
                f"{orig_prefix_note}{dest}无直达火车，推荐【12306高铁 + 高德城际接驳】经 {best_leg1['to_station']}站 中转："
                f"① 第一程乘 {best_leg1['train_no']}（{best_leg1['from_station']} {best_leg1['depart_time']}→{best_leg1['to_station']} {best_leg1['arrive_time']}，{best_leg1['mode']} {best_leg1['price_cny']}元）；"
                f"② 出站至{dest}高德实测约 {lm_km} km，可乘城乡客运大巴/景区专线（约 {lm_bus_min} 分钟，约 {lm_bus_cny:.0f} 元）或打车/顺风车直达（约 {lm_taxi_min} 分钟，高德预估打车约 {lm_taxi_cny:.0f} 元）"
            )
            return TicketQueryOutput(
                origin=orig,
                destination=dest,
                same_city=False,
                route_type="hub_transfer",
                recommended=TicketOption(
                    train_no=f"{best_leg1['train_no']}+接驳大巴",
                    return_train_no=f"接驳大巴+{best_ret_leg1['train_no']}",
                    mode="高铁+城际大巴/打车接驳",
                    depart_station=best_leg1["from_station"],
                    arrive_station=f"{dest}（经{best_leg1['to_station']}站换乘）",
                    depart_time=best_leg1["depart_time"],
                    arrive_time=out_arr,
                    return_depart_time=ret_dep,
                    return_arrive_time=best_ret_leg1["arrive_time"],
                    duration_minutes=tot_out_min,
                    return_duration_minutes=tot_ret_min,
                    one_way_price_cny=out_price,
                    return_price_cny=ret_price,
                    round_trip_price_cny=round(out_price + ret_price, 1),
                    transfer_note=note,
                ),
                alternatives=[note],
            )

    # 2C. If 12306 unreachable or ultra-remote town with Amap road route available
    if direct_road:
        dur_m = direct_road["coach_min"]
        cny = direct_road["coach_cost"]
        note = (
            f"暂无直达铁路，高德公路导航全程 {direct_road['road_km']} km："
            f"长途客运大巴约 {dur_m} 分钟（参考票价 {cny:.0f} 元），自驾/包车约 {direct_road['drive_min']} 分钟"
        )
        return TicketQueryOutput(
            origin=orig,
            destination=dest,
            same_city=False,
            route_type="intercity_road",
            recommended=TicketOption(
                train_no="长途客运/自驾",
                return_train_no="长途客运/自驾",
                mode="长途客运大巴/自驾",
                depart_station=f"{orig}客运枢纽",
                arrive_station=f"{dest}客运站",
                depart_time="08:00",
                arrive_time=_format_minutes_after("08:00", dur_m),
                return_depart_time="15:00",
                return_arrive_time=_format_minutes_after("15:00", dur_m),
                duration_minutes=dur_m,
                return_duration_minutes=dur_m,
                one_way_price_cny=cny,
                return_price_cny=cny,
                round_trip_price_cny=round(cny * 2, 1),
                transfer_note=note,
            ),
            alternatives=[note],
        )

    raise RuntimeError(f"Live 12306 & Amap could not resolve route {orig} -> {dest}")


async def _offline_fallback_schedule(req: TicketQueryRequest) -> TicketQueryOutput:
    """Offline fallback used ONLY when both 12306 and Amap live APIs are unreachable."""
    orig = normalize_city_name(req.origin)
    dest = normalize_city_name(req.destination)
    if not orig or orig == dest:
        return TicketQueryOutput(origin=orig or dest, destination=dest, same_city=True, recommended=None)

    catalog = load_fallback_catalog()
    routes = catalog.get("intercity_routes", {})
    key = f"{orig}-{dest}"
    rev_key = f"{dest}-{orig}"

    if key in routes or rev_key in routes:
        r = routes.get(key) or routes[rev_key]
        is_rev = key not in routes
        dur = int(r["duration_minutes"])
        price = float(r["price_cny"])
        return TicketQueryOutput(
            origin=orig,
            destination=dest,
            same_city=False,
            route_type="offline_estimate",
            recommended=TicketOption(
                train_no=r["return_no"] if is_rev else r["train_no"],
                return_train_no=r["train_no"] if is_rev else r["return_no"],
                depart_station=r["arrive_station"] if is_rev else r["depart_station"],
                arrive_station=r["depart_station"] if is_rev else r["arrive_station"],
                depart_time="08:00",
                arrive_time=_format_minutes_after("08:00", dur),
                return_depart_time="18:30",
                return_arrive_time=_format_minutes_after("18:30", dur),
                duration_minutes=dur,
                return_duration_minutes=dur,
                one_way_price_cny=price,
                return_price_cny=price,
                round_trip_price_cny=round(price * 2, 1),
                transfer_note="离线时刻表参考（联网后可查询12306实时车次）",
            ),
        )

    c1 = get_city_catalog(orig)
    c2 = get_city_catalog(dest)
    rail_km = haversine_km(c1["center"], c2["center"]) * 1.25 if (c1 and c2 and c1.get("center") and c2.get("center")) else 500.0
    dur = max(60, int((rail_km / 230.0) * 60 + 20))
    one_way = round(max(65.0, rail_km * 0.45), 0)
    return TicketQueryOutput(
        origin=orig,
        destination=dest,
        same_city=False,
        route_type="offline_estimate",
        recommended=TicketOption(
            train_no="离线估算",
            return_train_no="离线估算",
            mode="城际铁路/大巴离线估算",
            depart_station=f"{orig}站",
            arrive_station=f"{dest}站",
            depart_time="08:00",
            arrive_time=_format_minutes_after("08:00", dur),
            return_depart_time="17:30",
            return_arrive_time=_format_minutes_after("17:30", dur),
            duration_minutes=dur,
            return_duration_minutes=dur,
            one_way_price_cny=one_way,
            return_price_cny=one_way,
            round_trip_price_cny=round(one_way * 2, 1),
            transfer_note="当前处于离线降级模式，建议联网获取12306与高德实时换乘路线",
        ),
    )


async def query_tickets_tool(req: TicketQueryRequest) -> ToolEnvelope[TicketQueryOutput]:
    return await execute_resilient_tool(
        tool_name="intercity_ticket_query",
        cache_namespace="mcp_ticket_v6",
        cache_params=req.model_dump(),
        ttl_seconds=settings.cache_ttl_ticket_seconds,
        output_model=TicketQueryOutput,
        primary_provider_name="12306_and_amap_multimodal",
        primary_call=lambda: _query_live_12306_and_amap(req),
        fallback_provider_name="offline_rail_catalog",
        fallback_call=lambda: _offline_fallback_schedule(req),
    )
