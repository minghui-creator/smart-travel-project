from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Awaitable, Callable, Type, TypeVar

from pydantic import BaseModel

from app.core.cache import cache_manager
from app.core.config import settings
from app.mcp_server.schemas import ToolEnvelope

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class AsyncRateLimiter:
    """Sliding-interval QPS limiter protecting upstream quotas (e.g. Amap 3 QPS personal key limit)."""

    def __init__(self, qps: int) -> None:
        # Add 15% safety margin so network jitter never trips Amap's 1s server-side QPS window
        self._min_interval = 1.15 / max(1, qps)
        self._lock = asyncio.Lock()
        self._last_call = 0.0

    async def acquire(self) -> None:
        async with self._lock:
            now = time.perf_counter()
            wait_for = self._min_interval - (now - self._last_call)
            if wait_for > 0:
                await asyncio.sleep(wait_for)
            self._last_call = time.perf_counter()


amap_rate_limiter = AsyncRateLimiter(settings.amap_qps_limit)


async def execute_resilient_tool(
    tool_name: str,
    cache_namespace: str,
    cache_params: dict[str, Any],
    ttl_seconds: int,
    output_model: Type[T],
    primary_provider_name: str,
    primary_call: Callable[[], Awaitable[T]] | None,
    fallback_provider_name: str,
    fallback_call: Callable[[], Awaitable[T]],
) -> ToolEnvelope[T]:
    """Execute MCP tool with Redis caching, timeout + exponential backoff retry,
    stale Redis fallback, and curated local dataset degradation.
    """
    t0 = time.perf_counter()
    cache_key = cache_manager.build_key(cache_namespace, cache_params)

    cached_raw = await cache_manager.get_json(cache_key)
    if cached_raw is not None:
        try:
            data = output_model.model_validate(cached_raw["data"])
            return ToolEnvelope[T](
                ok=True,
                tool_name=tool_name,
                provider=cached_raw.get("provider", primary_provider_name),
                cached=True,
                degraded=bool(cached_raw.get("degraded", False)),
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                data=data,
            )
        except Exception:
            pass

    last_error = ""
    if primary_call is not None:
        max_attempts = settings.mcp_max_retries + 1
        for attempt in range(1, max_attempts + 1):
            try:
                result = await asyncio.wait_for(
                    primary_call(),
                    timeout=max(settings.mcp_tool_timeout_seconds, 22.0),
                )
                await cache_manager.set_json(
                    cache_key,
                    {"provider": primary_provider_name, "degraded": False, "data": result.model_dump()},
                    ttl_seconds=ttl_seconds,
                )
                return ToolEnvelope[T](
                    ok=True,
                    tool_name=tool_name,
                    provider=primary_provider_name,
                    cached=False,
                    degraded=False,
                    latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                    data=result,
                )
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "Tool %s attempt %d/%d failed: %s",
                    tool_name,
                    attempt,
                    max_attempts,
                    last_error,
                )
                if attempt < max_attempts:
                    await asyncio.sleep(0.35 * (2 ** (attempt - 1)))

        stale_raw = await cache_manager.get_stale_json(cache_key)
        if stale_raw is not None:
            try:
                stale_data = output_model.model_validate(stale_raw["data"])
                return ToolEnvelope[T](
                    ok=True,
                    tool_name=tool_name,
                    provider=f"stale_cache:{stale_raw.get('provider', primary_provider_name)}",
                    cached=True,
                    degraded=True,
                    warning=f"Upstream failed ({last_error}); served from stale cache.",
                    latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                    data=stale_data,
                )
            except Exception:
                pass

    fb_result = await fallback_call()
    degraded_flag = primary_call is not None
    await cache_manager.set_json(
        cache_key,
        {"provider": fallback_provider_name, "degraded": degraded_flag, "data": fb_result.model_dump()},
        ttl_seconds=45 if degraded_flag else min(ttl_seconds, 1800),
    )
    return ToolEnvelope[T](
        ok=True,
        tool_name=tool_name,
        provider=fallback_provider_name,
        cached=False,
        degraded=degraded_flag,
        warning=f"Degraded to fallback ({last_error})" if last_error else "",
        latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        data=fb_result,
    )
