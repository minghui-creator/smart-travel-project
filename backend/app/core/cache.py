import asyncio
import hashlib
import json
import logging
import time
from typing import Any, Awaitable, Callable, TypeVar

from redis.asyncio import Redis

from app.core.config import settings

logger = logging.getLogger(__name__)
T = TypeVar("T")


class SmartCacheManager:
    """Redis cache manager with single-flight deduplication, stale shadow cache,
    idempotency key lookup, and automatic in-memory fallback.
    """

    def __init__(self) -> None:
        self._redis: Redis | None = None
        self._redis_available: bool = False
        self._checked: bool = False
        self._mem_store: dict[str, tuple[float, str]] = {}
        self._inflight: dict[str, asyncio.Future[Any]] = {}
        self._stats = {"hits": 0, "misses": 0, "stale_fallbacks": 0, "idempotent_hits": 0}

    async def initialize(self) -> None:
        if self._checked:
            return
        self._checked = True
        if settings.storage_mode == "local":
            return
        try:
            client = Redis.from_url(
                settings.redis_url,
                decode_responses=True,
                socket_connect_timeout=1.5,
                socket_timeout=2.0,
            )
            await client.ping()
            self._redis = client
            self._redis_available = True
            logger.info("Connected to Redis cache at %s", settings.redis_url)
        except Exception as exc:
            if settings.storage_mode == "postgres":
                raise RuntimeError(f"Redis connection required in postgres mode: {exc}") from exc
            logger.warning("Redis unavailable (%s); falling back to local memory cache.", exc)
            self._redis = None
            self._redis_available = False

    @property
    def backend_name(self) -> str:
        return "redis" if self._redis_available else "local_memory"

    @property
    def stats(self) -> dict[str, Any]:
        return {**self._stats, "backend": self.backend_name}

    @staticmethod
    def build_key(namespace: str, payload: dict[str, Any] | str) -> str:
        if isinstance(payload, str):
            raw = payload.strip()
        else:
            raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
        return f"travel:{namespace}:{digest}"

    async def get_json(self, key: str) -> Any | None:
        await self.initialize()
        if self._redis_available and self._redis is not None:
            try:
                raw = await self._redis.get(key)
                if raw is not None:
                    self._stats["hits"] += 1
                    return json.loads(raw)
            except Exception as exc:
                logger.warning("Redis GET error for %s: %s", key, exc)
        else:
            entry = self._mem_store.get(key)
            if entry is not None:
                expires_at, raw = entry
                if expires_at > time.time():
                    self._stats["hits"] += 1
                    return json.loads(raw)
                self._mem_store.pop(key, None)

        self._stats["misses"] += 1
        return None

    async def set_json(self, key: str, value: Any, ttl_seconds: int, keep_stale: bool = True) -> None:
        await self.initialize()
        serialized = json.dumps(value, ensure_ascii=False, default=str)
        stale_key = f"stale:{key}"
        stale_ttl = max(ttl_seconds * 7, 86400 * 3)

        if self._redis_available and self._redis is not None:
            try:
                await self._redis.set(key, serialized, ex=ttl_seconds)
                if keep_stale:
                    await self._redis.set(stale_key, serialized, ex=stale_ttl)
                return
            except Exception as exc:
                logger.warning("Redis SET error for %s: %s", key, exc)

        now = time.time()
        self._mem_store[key] = (now + ttl_seconds, serialized)
        if keep_stale:
            self._mem_store[stale_key] = (now + stale_ttl, serialized)

    async def get_stale_json(self, key: str) -> Any | None:
        val = await self.get_json(f"stale:{key}")
        if val is not None:
            self._stats["stale_fallbacks"] += 1
            self._stats["hits"] = max(0, self._stats["hits"] - 1)
        return val

    async def get_or_compute(
        self,
        key: str,
        ttl_seconds: int,
        producer: Callable[[], Awaitable[T]],
    ) -> tuple[T, bool]:
        cached = await self.get_json(key)
        if cached is not None:
            return cached, True

        if key in self._inflight:
            result = await self._inflight[key]
            return result, True

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        self._inflight[key] = fut
        try:
            result = await producer()
            await self.set_json(key, result, ttl_seconds=ttl_seconds)
            fut.set_result(result)
            return result, False
        except Exception as exc:
            fut.set_exception(exc)
            raise
        finally:
            self._inflight.pop(key, None)

    async def check_idempotency(self, idem_key: str) -> dict[str, Any] | None:
        if not idem_key:
            return None
        full_key = self.build_key("idempotency", idem_key)
        found = await self.get_json(full_key)
        if found is not None:
            self._stats["idempotent_hits"] += 1
        return found

    async def save_idempotency(self, idem_key: str, payload: dict[str, Any]) -> None:
        if not idem_key:
            return
        full_key = self.build_key("idempotency", idem_key)
        await self.set_json(
            full_key,
            payload,
            ttl_seconds=settings.idempotency_ttl_seconds,
            keep_stale=False,
        )

    async def close(self) -> None:
        if self._redis is not None:
            await self._redis.aclose()
            self._redis = None
            self._redis_available = False


cache_manager = SmartCacheManager()
