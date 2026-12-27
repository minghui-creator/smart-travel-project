from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from app.core.config import settings
from app.schemas.domain import NodeTraceSpan

logger = logging.getLogger(__name__)


class ObservabilityTracer:
    """Node-level trace, latency, and token cost collector with optional Langfuse export."""

    def __init__(self) -> None:
        self._langfuse_available = False
        self._client: Any = None
        if settings.langfuse_enabled and settings.langfuse_public_key and settings.langfuse_secret_key:
            try:
                from langfuse import Langfuse

                self._client = Langfuse(
                    public_key=settings.langfuse_public_key,
                    secret_key=settings.langfuse_secret_key,
                    host=settings.langfuse_host,
                )
                self._langfuse_available = True
                logger.info("Langfuse tracing enabled (%s)", settings.langfuse_host)
            except Exception as exc:
                logger.warning("Langfuse initialization skipped: %s", exc)

    @property
    def langfuse_active(self) -> bool:
        return self._langfuse_available

    def get_langchain_callbacks(self, thread_id: str, node_name: str) -> list[Any]:
        if not self._langfuse_available:
            return []
        try:
            from langfuse.callback import CallbackHandler

            handler = CallbackHandler(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=settings.langfuse_host,
                session_id=thread_id,
                trace_name=f"travel_agent:{node_name}",
                tags=["smart-travel-agent", node_name],
            )
            return [handler]
        except Exception as exc:
            logger.debug("Langfuse CallbackHandler unavailable: %s", exc)
            return []

    def record_node_span(
        self,
        thread_id: str,
        node: str,
        latency_ms: float,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cost_usd: float = 0.0,
        cache_hits: int = 0,
        status: str = "ok",
        detail: str = "",
    ) -> NodeTraceSpan:
        now_iso = datetime.now(timezone.utc).isoformat()
        span = NodeTraceSpan(
            node=node,
            status=status,  # type: ignore[arg-type]
            latency_ms=round(latency_ms, 2),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=round(cost_usd, 6),
            cache_hits=cache_hits,
            detail=detail,
            timestamp=now_iso,
        )
        if self._langfuse_available and self._client is not None:
            try:
                trace = self._client.trace(
                    name="smart-travel-agent",
                    session_id=thread_id,
                    metadata={"node": node, "cache_hits": cache_hits, "cost_usd": cost_usd},
                )
                trace.span(
                    name=node,
                    metadata={
                        "latency_ms": span.latency_ms,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "cost_usd": cost_usd,
                        "status": status,
                        "detail": detail,
                    },
                )
            except Exception as exc:
                logger.debug("Langfuse trace emit error: %s", exc)
        return span


tracer = ObservabilityTracer()
