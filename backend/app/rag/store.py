from __future__ import annotations

import json
import logging
from typing import Sequence

import numpy as np
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.core.config import RUNTIME_DIR, settings
from app.rag.schemas import KBChunk

logger = logging.getLogger(__name__)


class HybridVectorStore:
    """PostgreSQL + pgvector (HNSW index) dense vector store with local NumPy fallback."""

    def __init__(self) -> None:
        self._pool: AsyncConnectionPool | None = None
        self._use_postgres: bool = False
        self._initialized: bool = False
        self._local_file = RUNTIME_DIR / "kb_vectors.json"
        self._local_chunks: dict[str, KBChunk] = {}
        self._local_embeddings: dict[str, list[float]] = {}

    @property
    def backend_name(self) -> str:
        return "postgresql+pgvector" if self._use_postgres else "local_numpy_vector"

    async def initialize(self) -> None:
        if self._initialized:
            return
        self._initialized = True

        if settings.storage_mode != "local":
            try:
                pool = AsyncConnectionPool(
                    conninfo=settings.postgres_dsn,
                    min_size=1,
                    max_size=8,
                    open=False,
                    kwargs={"autocommit": True},
                )
                await pool.open(wait=True, timeout=2.5)
                async with pool.connection() as conn:
                    await conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                    await conn.execute(
                        f"""
                        CREATE TABLE IF NOT EXISTS kb_chunks (
                            chunk_id TEXT PRIMARY KEY,
                            doc_id TEXT NOT NULL,
                            city TEXT NOT NULL,
                            title TEXT NOT NULL,
                            section TEXT NOT NULL DEFAULT '',
                            content TEXT NOT NULL,
                            tags JSONB NOT NULL DEFAULT '[]'::jsonb,
                            metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                            embedding vector({settings.embedding_dim}),
                            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                        );
                        CREATE INDEX IF NOT EXISTS idx_kb_chunks_city ON kb_chunks (city);
                        CREATE INDEX IF NOT EXISTS idx_kb_chunks_embedding_hnsw
                            ON kb_chunks USING hnsw (embedding vector_cosine_ops)
                            WITH (m = 16, ef_construction = 64);
                        """
                    )
                self._pool = pool
                self._use_postgres = True
                logger.info("Initialized PostgreSQL + pgvector store.")
                return
            except Exception as exc:
                if settings.storage_mode == "postgres":
                    raise RuntimeError(f"PostgreSQL+pgvector required in postgres mode: {exc}") from exc
                logger.warning("PostgreSQL unavailable (%s); falling back to local vector store.", exc)

        self._load_local()

    def _load_local(self) -> None:
        if not self._local_file.exists():
            return
        try:
            payload = json.loads(self._local_file.read_text(encoding="utf-8"))
            for item in payload.get("items", []):
                chunk = KBChunk.model_validate(item["chunk"])
                self._local_chunks[chunk.chunk_id] = chunk
                self._local_embeddings[chunk.chunk_id] = item["embedding"]
        except Exception as exc:
            logger.warning("Could not load local vector cache: %s", exc)

    def _save_local(self) -> None:
        items = [
            {"chunk": chunk.model_dump(), "embedding": self._local_embeddings[cid]}
            for cid, chunk in self._local_chunks.items()
            if cid in self._local_embeddings
        ]
        self._local_file.write_text(json.dumps({"items": items}, ensure_ascii=False), encoding="utf-8")

    async def count(self) -> int:
        await self.initialize()
        if self._use_postgres and self._pool is not None:
            async with self._pool.connection() as conn:
                async with conn.cursor() as cur:
                    await cur.execute("SELECT COUNT(*) FROM kb_chunks;")
                    row = await cur.fetchone()
                    return int(row[0]) if row else 0
        return len(self._local_chunks)

    async def upsert_chunks(self, chunks: Sequence[KBChunk], embeddings: Sequence[list[float]]) -> int:
        await self.initialize()
        if not chunks:
            return 0

        if self._use_postgres and self._pool is not None:
            async with self._pool.connection() as conn:
                async with conn.cursor() as cur:
                    for chunk, emb in zip(chunks, embeddings):
                        vec_literal = "[" + ",".join(f"{x:.6f}" for x in emb) + "]"
                        await cur.execute(
                            """
                            INSERT INTO kb_chunks (chunk_id, doc_id, city, title, section, content, tags, metadata, embedding, updated_at)
                            VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::vector, NOW())
                            ON CONFLICT (chunk_id) DO UPDATE SET
                                city = EXCLUDED.city,
                                title = EXCLUDED.title,
                                section = EXCLUDED.section,
                                content = EXCLUDED.content,
                                tags = EXCLUDED.tags,
                                metadata = EXCLUDED.metadata,
                                embedding = EXCLUDED.embedding,
                                updated_at = NOW();
                            """,
                            (
                                chunk.chunk_id,
                                chunk.doc_id,
                                chunk.city,
                                chunk.title,
                                chunk.section,
                                chunk.content,
                                json.dumps(chunk.tags, ensure_ascii=False),
                                json.dumps(chunk.metadata, ensure_ascii=False),
                                vec_literal,
                            ),
                        )
            return len(chunks)

        for chunk, emb in zip(chunks, embeddings):
            self._local_chunks[chunk.chunk_id] = chunk
            self._local_embeddings[chunk.chunk_id] = emb
        self._save_local()
        return len(chunks)

    async def load_all_chunks(self) -> list[KBChunk]:
        await self.initialize()
        if self._use_postgres and self._pool is not None:
            async with self._pool.connection() as conn:
                async with conn.cursor(row_factory=dict_row) as cur:
                    await cur.execute(
                        "SELECT chunk_id, doc_id, city, title, section, content, tags, metadata FROM kb_chunks ORDER BY chunk_id;"
                    )
                    rows = await cur.fetchall()
                    return [KBChunk.model_validate(r) for r in rows]
        return list(self._local_chunks.values())

    async def vector_search(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        city: str = "",
    ) -> list[tuple[KBChunk, float]]:
        await self.initialize()
        if self._use_postgres and self._pool is not None:
            vec_literal = "[" + ",".join(f"{x:.6f}" for x in query_embedding) + "]"
            async with self._pool.connection() as conn:
                async with conn.cursor(row_factory=dict_row) as cur:
                    if city:
                        await cur.execute(
                            """
                            SELECT chunk_id, doc_id, city, title, section, content, tags, metadata,
                                   1 - (embedding <=> %s::vector) AS score
                            FROM kb_chunks
                            WHERE city = %s
                            ORDER BY embedding <=> %s::vector
                            LIMIT %s;
                            """,
                            (vec_literal, city, vec_literal, top_k),
                        )
                    else:
                        await cur.execute(
                            """
                            SELECT chunk_id, doc_id, city, title, section, content, tags, metadata,
                                   1 - (embedding <=> %s::vector) AS score
                            FROM kb_chunks
                            ORDER BY embedding <=> %s::vector
                            LIMIT %s;
                            """,
                            (vec_literal, vec_literal, top_k),
                        )
                    rows = await cur.fetchall()
                    return [
                        (
                            KBChunk(
                                chunk_id=r["chunk_id"],
                                doc_id=r["doc_id"],
                                city=r["city"],
                                title=r["title"],
                                section=r["section"],
                                content=r["content"],
                                tags=r["tags"] or [],
                                metadata=r["metadata"] or {},
                            ),
                            float(r["score"] or 0.0),
                        )
                        for r in rows
                    ]

        candidates = [c for c in self._local_chunks.values() if (not city or c.city == city)]
        if not candidates and city:
            candidates = list(self._local_chunks.values())
        if not candidates:
            return []

        q_vec = np.asarray(query_embedding, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec)) or 1.0
        q_vec = q_vec / q_norm

        scored: list[tuple[KBChunk, float]] = []
        for chunk in candidates:
            emb = np.asarray(self._local_embeddings[chunk.chunk_id], dtype=np.float32)
            denom = float(np.linalg.norm(emb)) or 1.0
            sim = float(np.dot(q_vec, emb / denom))
            scored.append((chunk, sim))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None
            self._use_postgres = False
            self._initialized = False


vector_store = HybridVectorStore()
