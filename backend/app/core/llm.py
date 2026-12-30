from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator, Type, TypeVar

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ValidationError

from app.core.config import settings, should_trust_proxy_env

os.environ.setdefault("LANGCHAIN_OPENAI_TCP_KEEPALIVE", "0")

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


def supports_thinking_switch(model_name: str) -> bool:
    """Return True for hybrid-reasoning models that accept SiliconFlow/OpenAI `enable_thinking`."""
    lowered = model_name.lower()
    return any(k in lowered for k in ("deepseek-v4", "deepseek-v3.2", "qwen3", "kimi-k2", "glm-5", "glm-4.7"))


def _sanitize_json_candidate(s: str) -> str:
    """Repair common LLM JSON glitches: raw control newlines inside string literals and trailing commas."""
    out: list[str] = []
    in_str = False
    esc = False
    for ch in s:
        if in_str:
            if esc:
                out.append(ch)
                esc = False
            elif ch == "\\":
                out.append(ch)
                esc = True
            elif ch == '"':
                out.append(ch)
                in_str = False
            elif ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            elif ch == "\t":
                out.append("\\t")
            else:
                out.append(ch)
        else:
            if ch == '"':
                in_str = True
            out.append(ch)
    fixed = "".join(out)
    fixed = re.sub(r",\s*([}\]])", r"\1", fixed)
    return fixed


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Strip optional <think> blocks or markdown fences and parse JSON object."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^<think>.*", "", cleaned, flags=re.DOTALL).strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return json.loads(_sanitize_json_candidate(cleaned))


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
        enable_thinking: bool = False,
        json_mode: bool = False,
    ) -> ChatOpenAI:
        model_name = settings.llm_fast_model if fast else settings.llm_model
        default_cap = 1800 if fast else 4800
        effective_max_tokens = max_tokens if max_tokens is not None else default_cap
        if enable_thinking:
            effective_max_tokens = max(effective_max_tokens, 2400)
        extra_body = (
            {"enable_thinking": bool(enable_thinking)}
            if supports_thinking_switch(model_name)
            else None
        )
        model_kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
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
            model_kwargs=model_kwargs,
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
        max_tokens: int | None = None,
        enable_thinking: bool = False,
        callbacks: list[Any] | None = None,
    ) -> tuple[T, LLMUsageMetrics]:
        if not self.is_configured:
            raise RuntimeError("LLM_API_KEY is not configured")

        t0 = time.perf_counter()
        # Compact minified JSON schema cuts prompt token footprint by ~40%
        schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False, separators=(",", ":"))
        full_system = (
            f"{system_prompt}\n\n"
            "请仅输出合法、紧凑的 JSON 对象（不要输出多余缩进空格，字符串内部换行请用 \\n 转义，不要包含 JSON 以外的文字），"
            "结构需符合以下 JSON Schema：\n"
            f"{schema_json}"
        )
        config = {"callbacks": callbacks} if callbacks else None

        total_p_tokens = 0
        total_c_tokens = 0
        use_json_mode = not enable_thinking
        last_err: Exception | None = None

        for attempt in range(3):
            try:
                attempt_max_tokens = (max_tokens or 4800) if attempt == 0 else max(8192, (max_tokens or 4800))
                client = self._build_client(
                    fast=fast,
                    streaming=True,
                    max_tokens=attempt_max_tokens,
                    enable_thinking=enable_thinking,
                    json_mode=use_json_mode,
                )
                retry_hint = (
                    "\n\n【格式修正提示】上一次输出过长被截断或存在 JSON 语法错误，请务必保持字段文字精炼（报告控制在300字以内，绝不重复段落），输出紧凑合法的 JSON。"
                    if attempt > 0
                    else ""
                )
                messages = [
                    SystemMessage(content=full_system),
                    HumanMessage(content=user_prompt + retry_hint),
                ]
                content, usage_meta = await collect_stream_with_wall_timeout(
                    client,
                    messages,
                    config=config,
                    wall_timeout_s=settings.llm_timeout_seconds,
                )
                total_p_tokens += int(usage_meta.get("input_tokens") or estimate_tokens(full_system + user_prompt))
                total_c_tokens += int(usage_meta.get("output_tokens") or estimate_tokens(content))

                parsed_dict = extract_json_object(content)
                validated = schema.model_validate(parsed_dict)
                latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                metrics = LLMUsageMetrics(
                    prompt_tokens=total_p_tokens,
                    completion_tokens=total_c_tokens,
                    cost_usd=calculate_cost_usd(total_p_tokens, total_c_tokens),
                    latency_ms=latency_ms,
                    model=settings.llm_fast_model if fast else settings.llm_model,
                )
                return validated, metrics
            except (json.JSONDecodeError, ValidationError) as parse_exc:
                last_err = parse_exc
                logger.warning(
                    "Structured JSON parse/validation failed on attempt %d/3 (%s); retrying...",
                    attempt + 1,
                    parse_exc,
                )
                await asyncio.sleep(1.0)
            except Exception as api_exc:
                err_name = type(api_exc).__name__
                err_str = str(api_exc).lower()
                if "lengthfinishreason" in err_name.lower() or "length limit" in err_str:
                    last_err = api_exc
                    use_json_mode = False
                    logger.warning(
                        "Hit max_tokens LengthFinishReasonError on attempt %d/3; retrying concisely with 8192 cap...",
                        attempt + 1,
                    )
                    await asyncio.sleep(1.0)
                    continue
                if use_json_mode and "response_format" in err_str:
                    use_json_mode = False
                    last_err = api_exc
                    continue
                raise

        raise RuntimeError(f"Failed to generate valid structured JSON after 3 attempts: {last_err}")

    async def stream_markdown(
        self,
        system_prompt: str,
        user_prompt: str,
        fast: bool = False,
        max_tokens: int = 1600,
        enable_thinking: bool = False,
        callbacks: list[Any] | None = None,
    ) -> tuple[AsyncIterator[str], LLMUsageMetrics]:
        model_name = settings.llm_fast_model if fast else settings.llm_model
        metrics = LLMUsageMetrics(model=model_name)
        metrics.prompt_tokens = estimate_tokens(system_prompt + user_prompt)

        async def _gen() -> AsyncIterator[str]:
            t0 = time.perf_counter()
            client = self._build_client(
                fast=fast,
                streaming=True,
                max_tokens=max_tokens,
                enable_thinking=enable_thinking,
            )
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
