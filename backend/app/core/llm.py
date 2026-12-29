from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator, Type, TypeVar

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from app.core.config import settings, should_trust_proxy_env

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


@dataclass
class LLMUsageMetrics:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    first_token_ms: float | None = None
    model: str = ""


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    cjk_chars = len(re.findall(r"[\u4e00-\u9fff]", text))
    other_chars = len(text) - cjk_chars
    return max(1, int(cjk_chars * 0.7 + other_chars * 0.28))


def calculate_cost_usd(prompt_tokens: int, completion_tokens: int) -> float:
    return round(
        (prompt_tokens / 1_000_000.0) * settings.llm_input_price_per_1m
        + (completion_tokens / 1_000_000.0) * settings.llm_output_price_per_1m,
        6,
    )


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Strip optional <think> blocks or markdown fences and parse JSON object."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


async def collect_stream_with_wall_timeout(
    client: ChatOpenAI,
    messages: list[Any],
    config: dict[str, Any] | None = None,
    wall_timeout_s: float = 75.0,
) -> tuple[str, dict[str, Any]]:
    """Collect streaming chunks with hard wall-clock timeout and TPM 429 window backoff.

    Cloud SSE gateways emit `: ping` keep-alive comments that reset socket ReadTimeout;
    `asyncio.wait_for` enforces a true wall-clock bound, and 429 backoff waits out 1-min TPM windows.
    """
    backoff_delays = (8.0, 18.0, 32.0, 48.0)
    last_exc: Exception | None = None

    for attempt in range(len(backoff_delays) + 1):
        try:
            async def _consume() -> tuple[str, dict[str, Any]]:
                chunks: list[str] = []
                usage_meta: dict[str, Any] = {}
                async for chunk in client.astream(messages, config=config):
                    if isinstance(chunk.content, str) and chunk.content:
                        chunks.append(chunk.content)
                    chunk_usage = getattr(chunk, "usage_metadata", None)
                    if chunk_usage:
                        usage_meta = dict(chunk_usage)
                return "".join(chunks), usage_meta

            return await asyncio.wait_for(_consume(), timeout=wall_timeout_s)
        except Exception as exc:
            last_exc = exc
            msg = str(exc).lower()
            is_retryable = (
                isinstance(exc, asyncio.TimeoutError)
                or "429" in msg
                or "rate limit" in msg
                or "too busy" in msg
                or "timeout" in msg
            )
            if is_retryable and attempt < len(backoff_delays):
                wait_s = backoff_delays[attempt]
                logger.warning(
                    "LLM stream attempt %d/%d hit %s; backing off %.1fs...",
                    attempt + 1,
                    len(backoff_delays) + 1,
                    type(exc).__name__,
                    wait_s,
                )
                await asyncio.sleep(wait_s)
                continue
            raise

    raise RuntimeError(f"LLM call failed after retries: {last_exc}")


class LLMGateway:
    """OpenAI-compatible async LLM gateway supporting structured JSON & SSE token streaming."""

    def __init__(self) -> None:
        self._direct_http_client: httpx.AsyncClient | None = None
        self._direct_http_loop: asyncio.AbstractEventLoop | None = None

    def _get_http_async_client(self) -> httpx.AsyncClient | None:
        if should_trust_proxy_env(settings.llm_base_url):
            return None
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if (
            self._direct_http_client is None
            or self._direct_http_client.is_closed
            or self._direct_http_loop is not loop
        ):
            self._direct_http_client = httpx.AsyncClient(
                timeout=settings.llm_timeout_seconds,
                trust_env=False,
            )
            self._direct_http_loop = loop
        return self._direct_http_client

    def _build_client(
        self,
        fast: bool = False,
        streaming: bool = False,
        max_tokens: int | None = None,
    ) -> ChatOpenAI:
        model_name = settings.llm_fast_model if fast else settings.llm_model
        effective_max_tokens = max_tokens if max_tokens is not None else (1200 if fast else 3200)
        extra_body = {"enable_thinking": False} if "qwen3" in model_name.lower() else None
        return ChatOpenAI(
            api_key=settings.llm_api_key or "sk-placeholder",
            base_url=settings.llm_base_url,
            model=model_name,
            temperature=settings.llm_temperature,
            max_tokens=effective_max_tokens,
            timeout=settings.llm_timeout_seconds,
            streaming=streaming,
            stream_usage=True,
            max_retries=1,
            extra_body=extra_body,
            http_async_client=self._get_http_async_client(),
        )

    @property
    def is_configured(self) -> bool:
        return settings.has_llm_key

    async def generate_structured(
        self,
        schema: Type[T],
        system_prompt: str,
        user_prompt: str,
        fast: bool = False,
        callbacks: list[Any] | None = None,
    ) -> tuple[T, LLMUsageMetrics]:
        if not self.is_configured:
            raise RuntimeError("LLM_API_KEY is not configured")

        t0 = time.perf_counter()
        client = self._build_client(fast=fast, streaming=True)
        # Compact minified JSON schema cuts prompt token footprint by ~40%
        schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False, separators=(",", ":"))
        full_system = (
            f"{system_prompt}\n\n"
            "请仅输出合法的 JSON 对象，不要包含额外说明文字，结构需符合以下 JSON Schema：\n"
            f"{schema_json}"
        )
        messages = [SystemMessage(content=full_system), HumanMessage(content=user_prompt)]
        config = {"callbacks": callbacks} if callbacks else None

        content, usage_meta = await collect_stream_with_wall_timeout(
            client,
            messages,
            config=config,
            wall_timeout_s=settings.llm_timeout_seconds,
        )

        p_tokens = int(usage_meta.get("input_tokens") or estimate_tokens(full_system + user_prompt))
        c_tokens = int(usage_meta.get("output_tokens") or estimate_tokens(content))
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        parsed_dict = extract_json_object(content)
        validated = schema.model_validate(parsed_dict)
        metrics = LLMUsageMetrics(
            prompt_tokens=p_tokens,
            completion_tokens=c_tokens,
            cost_usd=calculate_cost_usd(p_tokens, c_tokens),
            latency_ms=latency_ms,
            model=settings.llm_fast_model if fast else settings.llm_model,
        )
        return validated, metrics

    async def stream_markdown(
        self,
        system_prompt: str,
        user_prompt: str,
        fast: bool = False,
        max_tokens: int = 1600,
        callbacks: list[Any] | None = None,
    ) -> tuple[AsyncIterator[str], LLMUsageMetrics]:
        model_name = settings.llm_fast_model if fast else settings.llm_model
        metrics = LLMUsageMetrics(model=model_name)
        metrics.prompt_tokens = estimate_tokens(system_prompt + user_prompt)

        async def _gen() -> AsyncIterator[str]:
            t0 = time.perf_counter()
            client = self._build_client(fast=fast, streaming=True, max_tokens=max_tokens)
            messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
            config = {"callbacks": callbacks} if callbacks else None
            collected: list[str] = []
            usage_meta: dict[str, Any] = {}
            for attempt in range(3):
                try:
                    async for chunk in client.astream(messages, config=config):
                        delta = chunk.content if isinstance(chunk.content, str) else ""
                        if delta:
                            if metrics.first_token_ms is None:
                                metrics.first_token_ms = round((time.perf_counter() - t0) * 1000, 2)
                            collected.append(delta)
                            yield delta
                        chunk_usage = getattr(chunk, "usage_metadata", None)
                        if chunk_usage:
                            usage_meta = dict(chunk_usage)
                    break
                except Exception as exc:
                    if not collected and attempt < 2 and ("429" in str(exc) or "too busy" in str(exc).lower()):
                        await asyncio.sleep(8.0 * (attempt + 1))
                        continue
                    raise
            full_out = "".join(collected)
            if usage_meta.get("input_tokens"):
                metrics.prompt_tokens = int(usage_meta["input_tokens"])
            metrics.completion_tokens = int(usage_meta.get("output_tokens") or estimate_tokens(full_out))
            metrics.cost_usd = calculate_cost_usd(metrics.prompt_tokens, metrics.completion_tokens)
            metrics.latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        return _gen(), metrics


llm_gateway = LLMGateway()
