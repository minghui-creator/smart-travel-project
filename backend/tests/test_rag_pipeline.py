from __future__ import annotations

import pytest

from app.core.cache import cache_manager
from app.rag.pipeline import rag_pipeline
from app.rag.store import vector_store


@pytest.mark.asyncio
async def test_agentic_rag_query_rewrite_dual_recall_rrf_and_rerank() -> None:
    chunk_count = await rag_pipeline.ensure_seeded()
    assert chunk_count >= 30

    resp1 = await rag_pipeline.search(
        query="灵隐寺飞来峰门票多少钱？浙江省博物馆周一闭馆吗？",
        city="杭州",
        top_n_rerank=4,
    )
    assert len(resp1.rewritten_queries) >= 2
    assert len(resp1.results) >= 2

    top_hit = resp1.results[0]
    assert top_hit.rerank_score > 0.5
    joined_text = "\n".join(r.chunk.content for r in resp1.results)
    assert "灵隐寺" in joined_text and "周一闭馆" in joined_text

    # Second identical search hits Redis / memory cache
    resp2 = await rag_pipeline.search(
        query="灵隐寺飞来峰门票多少钱？浙江省博物馆周一闭馆吗？",
        city="杭州",
        top_n_rerank=4,
    )
    assert resp2.cached is True

    evidences = rag_pipeline.to_evidence_items(resp1)
    assert len(evidences) == len(resp1.results)
    assert evidences[0].evidence_id == "DOC-01"
    assert evidences[0].source_type == "rag_kb"

    await vector_store.close()
    await cache_manager.close()
