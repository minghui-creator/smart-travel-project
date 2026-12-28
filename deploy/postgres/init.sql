-- Enable pgvector extension for Agentic RAG dense vector retrieval
CREATE EXTENSION IF NOT EXISTS vector;

-- Local travel guide / travelogue knowledge base chunks
CREATE TABLE IF NOT EXISTS kb_chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    city TEXT NOT NULL,
    title TEXT NOT NULL,
    section TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    tags JSONB NOT NULL DEFAULT '[]'::jsonb,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding vector(1024),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_kb_chunks_city ON kb_chunks (city);
CREATE INDEX IF NOT EXISTS idx_kb_chunks_tags ON kb_chunks USING GIN (tags);
CREATE INDEX IF NOT EXISTS idx_kb_chunks_embedding_hnsw
    ON kb_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Session summary metadata & trace archive for task list & replay UI
CREATE TABLE IF NOT EXISTS trip_sessions (
    thread_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    raw_query TEXT NOT NULL,
    destination TEXT NOT NULL DEFAULT '',
    days INTEGER NOT NULL DEFAULT 2,
    budget_cny NUMERIC(10, 2),
    status TEXT NOT NULL DEFAULT 'running',
    latest_checkpoint_id TEXT,
    constraint_passed BOOLEAN,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    total_cost_usd NUMERIC(10, 6) NOT NULL DEFAULT 0,
    first_token_ms NUMERIC(10, 2),
    total_latency_ms NUMERIC(10, 2),
    state_snapshot JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_trip_sessions_updated_at ON trip_sessions (updated_at DESC);
