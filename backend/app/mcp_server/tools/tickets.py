from __future__ import annotations

from app.core.config import settings
from app.mcp_server.catalog import get_city_catalog, haversine_km, load_fallback_catalog, normalize_city_name
from app.mcp_server.resilience import execute_resilient_tool
from app.mcp_server.schemas import TicketOption, TicketQueryOutput, TicketQueryRequest, ToolEnvelope


def _format_minutes_after(start_hhmm: str, add_min: int) -> str:
    h, m = map(int, start_hhmm.split(":"))
    total = (h * 60 + m + add_min) % (24 * 60)
    return f"{total // 60:02d}:{total % 60:02d}"


async def _query_intercity_schedule(req: TicketQueryRequest) -> TicketQueryOutput:
    orig = normalize_city_name(req.origin)
    dest = normalize_city_name(req.destination)
    if not orig or orig == dest:
        return TicketQueryOutput(origin=orig or dest, destination=dest, same_city=True, recommended=None)

    catalog = load_fallback_catalog()
    routes = catalog.get("intercity_routes", {})
    key = f"{orig}-{dest}"
    rev_key = f"{dest}-{orig}"

    if key in routes:
        r = routes[key]
        dur = int(r["duration_minutes"])
        price = float(r["price_cny"])
        return TicketQueryOutput(
            origin=orig,
            destination=dest,
            same_city=False,
            recommended=TicketOption(
                train_no=r["train_no"],
                return_train_no=r["return_no"],
                depart_station=r["depart_station"],
                arrive_station=r["arrive_station"],
                depart_time="08:00",
                arrive_time=_format_minutes_after("08:00", dur),
                return_depart_time="18:30",
                return_arrive_time=_format_minutes_after("18:30", dur),
                duration_minutes=dur,
                one_way_price_cny=price,
                round_trip_price_cny=round(price * 2, 1),
            ),
        )

    if rev_key in routes:
        r = routes[rev_key]
        dur = int(r["duration_minutes"])
        price = float(r["price_cny"])
        return TicketQueryOutput(
            origin=orig,
            destination=dest,
            same_city=False,
            recommended=TicketOption(
                train_no=r["return_no"],
                return_train_no=r["train_no"],
                depart_station=r["arrive_station"],
                arrive_station=r["depart_station"],
                depart_time="08:10",
                arrive_time=_format_minutes_after("08:10", dur),
                return_depart_time="18:40",
                return_arrive_time=_format_minutes_after("18:40", dur),
                duration_minutes=dur,
                one_way_price_cny=price,
                round_trip_price_cny=round(price * 2, 1),
            ),
        )

    c1 = get_city_catalog(orig)
    c2 = get_city_catalog(dest)
    if c1 and c2 and c1.get("center") and c2.get("center"):
        rail_km = haversine_km(c1["center"], c2["center"]) * 1.22
    else:
        rail_km = 280.0

    dur = max(45, int((rail_km / 255.0) * 60 + 15))
    one_way = round(max(45.0, rail_km * 0.46), 0)
    return TicketQueryOutput(
        origin=orig,
        destination=dest,
        same_city=False,
        recommended=TicketOption(
            train_no="G1206",
            return_train_no="G1239",
            depart_station=f"{orig}站/高铁站",
            arrive_station=f"{dest}站/高铁站",
            depart_time="08:00",
            arrive_time=_format_minutes_after("08:00", dur),
            return_depart_time="18:20",
            return_arrive_time=_format_minutes_after("18:20", dur),
            duration_minutes=dur,
            one_way_price_cny=one_way,
            round_trip_price_cny=round(one_way * 2, 1),
        ),
    )


async def query_tickets_tool(req: TicketQueryRequest) -> ToolEnvelope[TicketQueryOutput]:
    return await execute_resilient_tool(
        tool_name="intercity_ticket_query",
        cache_namespace="mcp_ticket",
        cache_params=req.model_dump(),
        ttl_seconds=settings.cache_ttl_ticket_seconds,
        output_model=TicketQueryOutput,
        primary_provider_name="cn_rail_schedule_service",
        primary_call=None,
        fallback_provider_name="cn_rail_schedule_catalog",
        fallback_call=lambda: _query_intercity_schedule(req),
    )
