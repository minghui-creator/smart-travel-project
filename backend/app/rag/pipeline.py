from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from pathlib import Path

from app.core.cache import cache_manager
from app.core.config import DATA_DIR
from app.rag.bm25_index import bm25_retriever
from app.rag.embeddings import embedding_service
from app.rag.query_rewriter import query_rewriter
from app.rag.reranker import reranker_service
from app.rag.schemas import KBChunk, RAGSearchResponse, RetrievalCandidate
from app.rag.store import vector_store
from app.schemas.domain import EvidenceItem, TripOutline, UserConstraints

logger = logging.getLogger(__name__)


def parse_markdown_guide(file_path: Path) -> list[KBChunk]:
    """Split a Markdown travel guide with frontmatter into section-level chunks."""
    raw = file_path.read_text(encoding="utf-8")
    city = "通用"
    title = file_path.stem
    tags: list[str] = []
    body = raw

    fm_match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", raw, flags=re.DOTALL)
    if fm_match:
        fm_text, body = fm_match.group(1), fm_match.group(2)
        for line in fm_text.splitlines():
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            k, v = k.strip(), v.strip()
            if k == "city":
                city = v.strip("\"'")
            elif k == "title":
                title = v.strip("\"'")
            elif k == "tags":
                try:
                    tags = json.loads(v)
                except Exception:
                    tags = [x.strip("\"' ") for x in v.strip("[]").split(",") if x.strip()]

    doc_id = file_path.stem
    sections = re.split(r"\n(?=##\s+)", body.strip())
    chunks: list[KBChunk] = []
    for idx, sec in enumerate(sections):
        sec = sec.strip()
        if not sec:
            continue
        lines = sec.splitlines()
        if lines[0].startswith("## "):
            sec_title = lines[0][3:].strip()
            sec_content = "\n".join(lines[1:]).strip()
        else:
            sec_title = "概览"
            sec_content = sec
        if not sec_content:
            continue

        digest = hashlib.md5(f"{doc_id}:{idx}:{sec_title}".encode("utf-8")).hexdigest()[:10]
        chunk_id = f"{doc_id}_{idx + 1:02d}_{digest}"
        chunks.append(
            KBChunk(
                chunk_id=chunk_id,
                doc_id=doc_id,
                city=city,
                title=title,
                section=sec_title,
                content=sec_content,
                tags=tags,
                metadata={"source_file": file_path.name, "section_index": idx + 1},
            )
        )
    return chunks


class AgenticRAGPipeline:
    """Query Rewrite -> pgvector Dense + BM25 Sparse -> RRF Fusion -> bge-reranker-v2-m3 -> Citations."""

    def __init__(self) -> None:
        self._ready = False

    async def ensure_seeded(self, force_reindex: bool = False) -> int:
        if self._ready and not force_reindex:
            return bm25_retriever.size

        await vector_store.initialize()
        existing_count = await vector_store.count()
        guides_dir = DATA_DIR / "guides"
        md_files = sorted(guides_dir.glob("*.md"))

        if force_reindex or existing_count == 0:
            all_chunks: list[KBChunk] = []
            for fp in md_files:
                all_chunks.extend(parse_markdown_guide(fp))
            if all_chunks:
                embed_inputs = [
                    f"城市:{c.city} 标题:{c.title} 章节:{c.section}\n{c.content}"
                    for c in all_chunks
                ]
                embeddings = await embedding_service.embed_texts(embed_inputs)
                await vector_store.upsert_chunks(all_chunks, embeddings)
                logger.info("Indexed %d knowledge base chunks from %d travel guides.", len(all_chunks), len(md_files))

        stored_chunks = await vector_store.load_all_chunks()
        bm25_retriever.build(stored_chunks)
        self._ready = True
        return len(stored_chunks)

    async def ingest_markdown_document(
        self,
        city: str,
        title: str,
        markdown_content: str,
        tags: list[str] | None = None,
    ) -> int:
        await self.ensure_seeded()
        slug = hashlib.md5(f"{city}:{title}".encode("utf-8")).hexdigest()[:8]
        guides_dir = DATA_DIR / "guides"
        guides_dir.mkdir(parents=True, exist_ok=True)
        file_path = guides_dir / f"custom_{slug}.md"
        tag_json = json.dumps(tags or [city, "用户上传"], ensure_ascii=False)
        formatted = f"---\ncity: {city}\ntitle: {title}\ntags: {tag_json}\n---\n\n{markdown_content.strip()}\n"
        file_path.write_text(formatted, encoding="utf-8")

        chunks = parse_markdown_guide(file_path)
        if not chunks:
            return 0
        embed_inputs = [f"城市:{c.city} 标题:{c.title} 章节:{c.section}\n{c.content}" for c in chunks]
        embeddings = await embedding_service.embed_texts(embed_inputs)
        await vector_store.upsert_chunks(chunks, embeddings)
        stored_chunks = await vector_store.load_all_chunks()
        bm25_retriever.build(stored_chunks)
        return len(chunks)

    async def search(
        self,
        query: str,
        city: str = "",
        constraints: UserConstraints | None = None,
        outline: TripOutline | None = None,
        top_k_recall: int = 8,
        top_n_rerank: int = 5,
        rrf_k: int = 60,
    ) -> RAGSearchResponse:
        t0 = time.perf_counter()
        await self.ensure_seeded()

        cache_key = cache_manager.build_key(
            "rag_search_v2",
            {"q": query, "city": city, "top_n": top_n_rerank},
        )
        cached = await cache_manager.get_json(cache_key)
        if cached:
            resp = RAGSearchResponse.model_validate(cached)
            resp.cached = True
            resp.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            return resp

        rewritten_queries = await query_rewriter.rewrite(query, constraints=constraints, outline=outline)
        query_embeddings = await embedding_service.embed_texts(rewritten_queries)

        fused: dict[str, RetrievalCandidate] = {}
        for sub_q, q_emb in zip(rewritten_queries, query_embeddings):
            dense_hits = await vector_store.vector_search(q_emb, top_k=top_k_recall, city=city)
            sparse_hits = bm25_retriever.search(sub_q, top_k=top_k_recall, city=city)

            for rank_idx, (chunk, v_score) in enumerate(dense_hits, start=1):
                cand = fused.get(chunk.chunk_id)
                if cand is None:
                    cand = RetrievalCandidate(chunk=chunk)
                    fused[chunk.chunk_id] = cand
                if cand.vector_rank is None or rank_idx < cand.vector_rank:
                    cand.vector_rank = rank_idx
                cand.vector_score = max(cand.vector_score, round(v_score, 4))
                cand.rrf_score += 1.0 / (rrf_k + rank_idx)
                if sub_q not in cand.matched_queries:
                    cand.matched_queries.append(sub_q)

            for rank_idx, (chunk, b_score) in enumerate(sparse_hits, start=1):
                cand = fused.get(chunk.chunk_id)
                if cand is None:
                    cand = RetrievalCandidate(chunk=chunk)
                    fused[chunk.chunk_id] = cand
                if cand.bm25_rank is None or rank_idx < cand.bm25_rank:
                    cand.bm25_rank = rank_idx
                cand.bm25_score = max(cand.bm25_score, round(b_score, 4))
                cand.rrf_score += 1.0 / (rrf_k + rank_idx)
                if sub_q not in cand.matched_queries:
                    cand.matched_queries.append(sub_q)

        pre_rerank = sorted(fused.values(), key=lambda c: c.rrf_score, reverse=True)[: top_k_recall * 2]
        if not pre_rerank:
            response = RAGSearchResponse(
                original_query=query,
                city_filter=city,
                rewritten_queries=rewritten_queries,
                vector_backend=vector_store.backend_name,
                reranker_backend=reranker_service.backend_name,
                cached=False,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                results=[],
            )
            await cache_manager.set_json(cache_key, response.model_dump(), ttl_seconds=1800)
            return response

        rerank_query = f"{city} {query}".strip()
        final_hits = await reranker_service.rerank(rerank_query, pre_rerank, top_n=top_n_rerank)

        for item in final_hits:
            item.rrf_score = round(item.rrf_score, 5)

        response = RAGSearchResponse(
            original_query=query,
            city_filter=city,
            rewritten_queries=rewritten_queries,
            vector_backend=vector_store.backend_name,
            reranker_backend=reranker_service.backend_name,
            cached=False,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            results=final_hits,
        )
        await cache_manager.set_json(cache_key, response.model_dump(), ttl_seconds=1800)
        return response

    @staticmethod
    def to_evidence_items(rag_response: RAGSearchResponse, start_index: int = 1) -> list[EvidenceItem]:
        evidences: list[EvidenceItem] = []
        for offset, hit in enumerate(rag_response.results):
            ev_id = f"DOC-{start_index + offset:02d}"
            cleaned_snip = re.sub(r"^\s*[-*\d.]+\s*", "", hit.chunk.content, flags=re.MULTILINE)
            cleaned_snip = re.sub(r"\s+", " ", cleaned_snip).strip()[:380]
            evidences.append(
                EvidenceItem(
                    evidence_id=ev_id,
                    source_type="rag_kb",
                    source_name=f"本地攻略库《{hit.chunk.title}》",
                    title=f"{hit.chunk.city} · {hit.chunk.section}",
                    snippet=cleaned_snip,
                    structured_data={
                        "chunk_id": hit.chunk.chunk_id,
                        "city": hit.chunk.city,
                        "section": hit.chunk.section,
                        "vector_rank": hit.vector_rank,
                        "bm25_rank": hit.bm25_rank,
                        "rrf_score": hit.rrf_score,
                        "rerank_score": hit.rerank_score,
                    },
                    score=hit.rerank_score,
                    cached=rag_response.cached,
                    degraded=False,
                    url_or_ref=f"kb://{hit.chunk.doc_id}#{hit.chunk.section}",
                )
            )
        return evidences


rag_pipeline = AgenticRAGPipeline()
