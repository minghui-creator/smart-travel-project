from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator, Type, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from app.core.config import settings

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


class LLMGateway:
    """OpenAI-compatible async LLM gateway supporting structured JSON & SSE token streaming."""

    def _build_client(self, fast: bool = False, streaming: bool = False) -> ChatOpenAI:
        model_name = settings.llm_fast_model if fast else settings.llm_model
        # Disable implicit chain-of-thought on Qwen3 hybrid-thinking models for low-latency JSON & streaming
        extra_body = {"enable_thinking": False} if "qwen3" in model_name.lower() else None
        return ChatOpenAI(
            api_key=settings.llm_api_key or "sk-placeholder",
            base_url=settings.llm_base_url,
            model=model_name,
            temperature=settings.llm_temperature,
            timeout=settings.llm_timeout_seconds,
            streaming=streaming,
            max_retries=2,
            extra_body=extra_body,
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
        client = self._build_client(fast=fast, streaming=False)
        schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False, indent=2)
        full_system = (
            f"{system_prompt}\n\n"
            "请仅输出合法的 JSON 对象，不要包含额外说明文字，结构需符合以下 JSON Schema：\n"
            f"```json\n{schema_json}\n```"
        )
        messages = [SystemMessage(content=full_system), HumanMessage(content=user_prompt)]
        config = {"callbacks": callbacks} if callbacks else None
        resp = await client.ainvoke(messages, config=config)
        content = resp.content if isinstance(resp.content, str) else str(resp.content)

        usage_meta = getattr(resp, "usage_metadata", None) or {}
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
        callbacks: list[Any] | None = None,
    ) -> tuple[AsyncIterator[str], LLMUsageMetrics]:
        metrics = LLMUsageMetrics(model=settings.llm_model)
        metrics.prompt_tokens = estimate_tokens(system_prompt + user_prompt)

        async def _gen() -> AsyncIterator[str]:
            t0 = time.perf_counter()
            client = self._build_client(fast=False, streaming=True)
            messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
            config = {"callbacks": callbacks} if callbacks else None
            collected: list[str] = []
            async for chunk in client.astream(messages, config=config):
                delta = chunk.content if isinstance(chunk.content, str) else ""
                if delta:
                    if metrics.first_token_ms is None:
                        metrics.first_token_ms = round((time.perf_counter() - t0) * 1000, 2)
                    collected.append(delta)
                    yield delta
            full_out = "".join(collected)
            metrics.completion_tokens = estimate_tokens(full_out)
            metrics.cost_usd = calculate_cost_usd(metrics.prompt_tokens, metrics.completion_tokens)
            metrics.latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        return _gen(), metrics


llm_gateway = LLMGateway()
