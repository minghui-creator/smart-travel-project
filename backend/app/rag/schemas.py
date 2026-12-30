from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class KBChunk(BaseModel):
    chunk_id: str
    doc_id: str
    city: str
    title: str
    section: str = ""
    content: str
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class QueryRewriteOutput(BaseModel):
    rewritten_queries: list[str] = Field(
        min_length=1,
        max_length=10,
        description="针对开放时间/门票、片区顺路串联、住宿餐饮预算改写出的多路检索子查询",
    )
    extracted_keywords: list[str] = Field(default_factory=list)


class RetrievalCandidate(BaseModel):
    chunk: KBChunk
    vector_rank: int | None = None
    vector_score: float = 0.0
    bm25_rank: int | None = None
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    matched_queries: list[str] = Field(default_factory=list)


class RAGSearchResponse(BaseModel):
    original_query: str
    city_filter: str = ""
    rewritten_queries: list[str] = Field(default_factory=list)
    vector_backend: str = "pgvector"
    reranker_backend: str = "bge-reranker-v2-m3"
    cached: bool = False
    latency_ms: float = 0.0
    results: list[RetrievalCandidate] = Field(default_factory=list)
