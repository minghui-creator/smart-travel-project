from __future__ import annotations

import logging
import math
from typing import Sequence

import httpx

from app.core.config import settings, should_trust_proxy_env
from app.rag.bm25_index import tokenize_chinese
from app.rag.schemas import RetrievalCandidate

logger = logging.getLogger(__name__)


class BGERerankerService:
    """Cross-Encoder reranker backed by BAAI/bge-reranker-v2-m3 (API, local, or hybrid fallback)."""

    def __init__(self) -> None:
        self._local_cross_encoder = None
        self._active_backend = "uninitialized"

    @property
    def backend_name(self) -> str:
        if self._active_backend != "uninitialized":
            return self._active_backend
        mode = settings.reranker_provider
        if mode == "api" or (mode == "auto" and bool(settings.effective_reranker_api_key)):
            return f"api:{settings.reranker_model}"
        if mode == "local":
            return f"local:{settings.reranker_model}"
        return "hybrid_rrf_entity_reranker"

    async def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievalCandidate],
        top_n: int = 6,
    ) -> list[RetrievalCandidate]:
        items = list(candidates)
        if not items:
            return []

        mode = settings.reranker_provider
        api_key = settings.effective_reranker_api_key

        if mode == "api" or (mode == "auto" and bool(api_key)):
            try:
                scored = await self._rerank_via_api(query, items, top_n=top_n, api_key=api_key)
                self._active_backend = f"api:{settings.reranker_model}"
                return scored
            except Exception as exc:
                if mode == "api":
                    logger.error("Reranker API error: %s", exc)
                else:
                    logger.warning("Reranker API unavailable (%s); falling back to hybrid scorer.", exc)

        if mode == "local":
            try:
                scored = self._rerank_via_local(query, items, top_n=top_n)
                self._active_backend = f"local:{settings.reranker_model}"
                return scored
            except Exception as exc:
                logger.warning("Local CrossEncoder unavailable (%s); falling back to hybrid scorer.", exc)

        self._active_backend = "hybrid_rrf_entity_reranker"
        return self._rerank_offline(query, items, top_n=top_n)

    async def _rerank_via_api(
        self,
        query: str,
        items: list[RetrievalCandidate],
        top_n: int,
        api_key: str,
    ) -> list[RetrievalCandidate]:
        url = f"{settings.reranker_base_url.rstrip('/')}/rerank"
        docs = [
            f"[{c.chunk.city} | {c.chunk.title} - {c.chunk.section}]\n{c.chunk.content}"
            for c in items
        ]
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        payload = {
            "model": settings.reranker_model,
            "query": query,
            "documents": docs,
            "top_n": min(top_n, len(items)),
            "return_documents": False,
        }
        async with httpx.AsyncClient(
            timeout=15.0,
            trust_env=should_trust_proxy_env(url),
        ) as client:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            body = resp.json()

        results = body.get("results", [])
        reranked: list[RetrievalCandidate] = []
        for entry in results:
            idx = int(entry["index"])
            raw_score = float(entry.get("relevance_score", entry.get("score", 0.0)))
            cand = items[idx].model_copy(deep=True)
            cand.rerank_score = round(raw_score, 4)
            reranked.append(cand)

        reranked.sort(key=lambda c: c.rerank_score, reverse=True)
        return reranked[:top_n]

    def _rerank_via_local(
        self,
        query: str,
        items: list[RetrievalCandidate],
        top_n: int,
    ) -> list[RetrievalCandidate]:
        if self._local_cross_encoder is None:
            from sentence_transformers import CrossEncoder

            self._local_cross_encoder = CrossEncoder(settings.reranker_model)

        pairs = [(query, f"{c.chunk.city} {c.chunk.section}: {c.chunk.content}") for c in items]
        raw_scores = self._local_cross_encoder.predict(pairs)
        reranked: list[RetrievalCandidate] = []
        for item, raw in zip(items, raw_scores):
            prob = 1.0 / (1.0 + math.exp(-float(raw)))
            cand = item.model_copy(deep=True)
            cand.rerank_score = round(prob, 4)
            reranked.append(cand)

        reranked.sort(key=lambda c: c.rerank_score, reverse=True)
        return reranked[:top_n]

    @staticmethod
    def _rerank_offline(
        query: str,
        items: list[RetrievalCandidate],
        top_n: int,
    ) -> list[RetrievalCandidate]:
        q_tokens = set(tokenize_chinese(query))
        reranked: list[RetrievalCandidate] = []
        for item in items:
            doc_text = f"{item.chunk.city} {item.chunk.title} {item.chunk.section} {item.chunk.content}"
            d_tokens = set(tokenize_chinese(doc_text))
            overlap = len(q_tokens & d_tokens) / max(1, len(q_tokens))
            composite = min(
                0.99,
                0.45 * min(1.0, item.rrf_score * 30.0)
                + 0.35 * overlap
                + 0.20 * max(0.0, item.vector_score),
            )
            cand = item.model_copy(deep=True)
            cand.rerank_score = round(composite, 4)
            reranked.append(cand)

        reranked.sort(key=lambda c: c.rerank_score, reverse=True)
        return reranked[:top_n]


reranker_service = BGERerankerService()
