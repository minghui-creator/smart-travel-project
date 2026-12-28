from __future__ import annotations

import hashlib
import logging
import math
import re
from typing import Sequence

import httpx
import jieba
import numpy as np

from app.core.config import settings, should_trust_proxy_env

logger = logging.getLogger(__name__)


def _feature_hash_embedding(text: str, dim: int = 1024) -> list[float]:
    """L2-normalized feature-hashed vector fallback when running offline without API keys."""
    vec = np.zeros(dim, dtype=np.float32)
    cleaned = re.sub(r"\s+", " ", text.strip().lower())
    if not cleaned:
        vec[0] = 1.0
        return vec.tolist()

    tokens = [t for t in jieba.lcut(cleaned) if len(t.strip()) > 0]
    cjk_only = "".join(re.findall(r"[\u4e00-\u9fff0-9a-z]+", cleaned))
    bigrams = [cjk_only[i : i + 2] for i in range(max(0, len(cjk_only) - 1))]

    for weight, items in ((1.6, tokens), (0.8, bigrams)):
        for item in items:
            digest = hashlib.md5(item.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight

    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec = vec / norm
    else:
        vec[0] = 1.0
    return [round(float(x), 6) for x in vec.tolist()]


class EmbeddingService:
    """Embedding client supporting OpenAI-compatible API (BAAI/bge-m3), local model, and offline fallback."""

    def __init__(self) -> None:
        self._local_model = None
        self._active_backend = "uninitialized"

    @property
    def backend_name(self) -> str:
        if self._active_backend != "uninitialized":
            return self._active_backend
        mode = settings.embedding_provider
        if mode == "api" or (mode == "auto" and bool(settings.effective_embedding_api_key)):
            return f"api:{settings.embedding_model}"
        if mode == "local":
            return f"local:{settings.embedding_model}"
        return "offline_feature_hash_1024d"

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []

        mode = settings.embedding_provider
        api_key = settings.effective_embedding_api_key

        if mode == "api" or (mode == "auto" and bool(api_key)):
            try:
                vectors = await self._embed_via_api(list(texts), api_key)
                self._active_backend = f"api:{settings.embedding_model}"
                return vectors
            except Exception as exc:
                if mode == "api":
                    logger.error("Embedding API call failed: %s", exc)
                else:
                    logger.warning("Embedding API unavailable (%s); falling back to feature-hash.", exc)

        if mode == "local":
            try:
                vectors = self._embed_via_local(list(texts))
                self._active_backend = f"local:{settings.embedding_model}"
                return vectors
            except Exception as exc:
                logger.warning("Local embedding model failed (%s); falling back to feature-hash.", exc)

        self._active_backend = "offline_feature_hash_1024d"
        return [_feature_hash_embedding(t, dim=settings.embedding_dim) for t in texts]

    async def embed_query(self, query: str) -> list[float]:
        res = await self.embed_texts([query])
        return res[0]

    async def _embed_via_api(self, texts: list[str], api_key: str) -> list[list[float]]:
        url = f"{settings.embedding_base_url.rstrip('/')}/embeddings"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        results: list[list[float]] = []
        batch_size = 16
        async with httpx.AsyncClient(
            timeout=20.0,
            trust_env=should_trust_proxy_env(url),
        ) as client:
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                resp = await client.post(
                    url,
                    headers=headers,
                    json={"model": settings.embedding_model, "input": batch},
                )
                resp.raise_for_status()
                data = sorted(resp.json()["data"], key=lambda item: item["index"])
                for item in data:
                    results.append(self._fit_dim(item["embedding"], settings.embedding_dim))
        return results

    def _embed_via_local(self, texts: list[str]) -> list[list[float]]:
        if self._local_model is None:
            from sentence_transformers import SentenceTransformer

            self._local_model = SentenceTransformer(settings.embedding_model)
        arr = self._local_model.encode(texts, normalize_embeddings=True)
        return [self._fit_dim(vec.tolist(), settings.embedding_dim) for vec in arr]

    @staticmethod
    def _fit_dim(vec: list[float], target_dim: int) -> list[float]:
        if len(vec) == target_dim:
            return vec
        if len(vec) > target_dim:
            trimmed = vec[:target_dim]
            norm = math.sqrt(sum(x * x for x in trimmed)) or 1.0
            return [x / norm for x in trimmed]
        return vec + [0.0] * (target_dim - len(vec))


embedding_service = EmbeddingService()
