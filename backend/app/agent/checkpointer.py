from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone
from typing import Any

import aiosqlite
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.core.config import RUNTIME_DIR, settings

logger = logging.getLogger(__name__)


class CheckpointerManager:
    """LangGraph state checkpointer manager (AsyncPostgresSaver in prod, AsyncSqliteSaver locally)."""

    def __init__(self) -> None:
        self._pg_pool: AsyncConnectionPool | None = None
        self._sqlite_conn: aiosqlite.Connection | None = None
        self._saver: BaseCheckpointSaver | None = None
        self._backend: str = "uninitialized"
        self._meta_sqlite_path = RUNTIME_DIR / "sessions_meta.sqlite"

    @property
    def backend_name(self) -> str:
        return self._backend

    @property
    def saver(self) -> BaseCheckpointSaver:
        if self._saver is None:
            raise RuntimeError("CheckpointerManager has not been initialized yet.")
        return self._saver

    async def initialize(self) -> BaseCheckpointSaver:
        if self._saver is not None:
            return self._saver

        if settings.storage_mode != "local":
            try:
                pool = AsyncConnectionPool(
                    conninfo=settings.postgres_dsn,
                    min_size=1,
                    max_size=10,
                    open=False,
                    kwargs={"autocommit": True, "row_factory": dict_row},
                )
                await pool.open(wait=True, timeout=2.5)
                saver = AsyncPostgresSaver(pool)
                await saver.setup()
                async with pool.connection() as conn:
                    await conn.execute(
                        """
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
                        """
                    )
                self._pg_pool = pool
                self._saver = saver
                self._backend = "postgresql_checkpointer"
                logger.info("Initialized LangGraph AsyncPostgresSaver.")
                return saver
            except Exception as exc:
                if settings.storage_mode == "postgres":
                    raise RuntimeError(f"Postgres Checkpointer required in postgres mode: {exc}") from exc
                logger.warning("Postgres Checkpointer unavailable (%s); falling back to AsyncSqliteSaver.", exc)

        sqlite_file = RUNTIME_DIR / "langgraph_checkpoints.sqlite"
        conn = await aiosqlite.connect(str(sqlite_file))
        saver = AsyncSqliteSaver(conn)
        await saver.setup()
        self._sqlite_conn = conn
        self._saver = saver
        self._backend = "sqlite_persistent_checkpointer"
        self._init_local_meta_db()
        logger.info("Initialized LangGraph AsyncSqliteSaver at %s", sqlite_file)
        return saver

    def _init_local_meta_db(self) -> None:
        with sqlite3.connect(self._meta_sqlite_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trip_sessions (
                    thread_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    raw_query TEXT NOT NULL,
                    destination TEXT NOT NULL DEFAULT '',
                    days INTEGER NOT NULL DEFAULT 2,
                    budget_cny REAL,
                    status TEXT NOT NULL DEFAULT 'running',
                    latest_checkpoint_id TEXT,
                    constraint_passed INTEGER,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    total_cost_usd REAL NOT NULL DEFAULT 0,
                    first_token_ms REAL,
                    total_latency_ms REAL,
                    state_snapshot TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            conn.commit()

    async def save_session_summary(
        self,
        thread_id: str,
        title: str,
        raw_query: str,
        destination: str,
        days: int,
        budget_cny: float | None,
        status: str,
        latest_checkpoint_id: str | None = None,
        constraint_passed: bool | None = None,
        total_tokens: int = 0,
        total_cost_usd: float = 0.0,
        first_token_ms: float | None = None,
        total_latency_ms: float | None = None,
        state_snapshot: dict[str, Any] | None = None,
    ) -> None:
        snapshot_json = json.dumps(state_snapshot or {}, ensure_ascii=False, default=str)
        now_iso = datetime.now(timezone.utc).isoformat()

        if self._backend == "postgresql_checkpointer" and self._pg_pool is not None:
            async with self._pg_pool.connection() as conn:
                await conn.execute(
                    """
                    INSERT INTO trip_sessions (
                        thread_id, title, raw_query, destination, days, budget_cny, status,
                        latest_checkpoint_id, constraint_passed, total_tokens, total_cost_usd,
                        first_token_ms, total_latency_ms, state_snapshot, updated_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, NOW())
                    ON CONFLICT (thread_id) DO UPDATE SET
                        title = EXCLUDED.title,
                        destination = EXCLUDED.destination,
                        days = EXCLUDED.days,
                        budget_cny = EXCLUDED.budget_cny,
                        status = EXCLUDED.status,
                        latest_checkpoint_id = COALESCE(EXCLUDED.latest_checkpoint_id, trip_sessions.latest_checkpoint_id),
                        constraint_passed = EXCLUDED.constraint_passed,
                        total_tokens = EXCLUDED.total_tokens,
                        total_cost_usd = EXCLUDED.total_cost_usd,
                        first_token_ms = COALESCE(EXCLUDED.first_token_ms, trip_sessions.first_token_ms),
                        total_latency_ms = COALESCE(EXCLUDED.total_latency_ms, trip_sessions.total_latency_ms),
                        state_snapshot = EXCLUDED.state_snapshot,
                        updated_at = NOW();
                    """,
                    (
                        thread_id,
                        title,
                        raw_query,
                        destination,
                        days,
                        budget_cny,
                        status,
                        latest_checkpoint_id,
                        constraint_passed,
                        total_tokens,
                        total_cost_usd,
                        first_token_ms,
                        total_latency_ms,
                        snapshot_json,
                    ),
                )
            return

        self._init_local_meta_db()
        passed_int = None if constraint_passed is None else (1 if constraint_passed else 0)
        with sqlite3.connect(self._meta_sqlite_path) as conn:
            conn.execute(
                """
                INSERT INTO trip_sessions (
                    thread_id, title, raw_query, destination, days, budget_cny, status,
                    latest_checkpoint_id, constraint_passed, total_tokens, total_cost_usd,
                    first_token_ms, total_latency_ms, state_snapshot, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(thread_id) DO UPDATE SET
                    title = excluded.title,
                    destination = excluded.destination,
                    days = excluded.days,
                    budget_cny = excluded.budget_cny,
                    status = excluded.status,
                    latest_checkpoint_id = COALESCE(excluded.latest_checkpoint_id, trip_sessions.latest_checkpoint_id),
                    constraint_passed = excluded.constraint_passed,
                    total_tokens = excluded.total_tokens,
                    total_cost_usd = excluded.total_cost_usd,
                    first_token_ms = COALESCE(excluded.first_token_ms, trip_sessions.first_token_ms),
                    total_latency_ms = COALESCE(excluded.total_latency_ms, trip_sessions.total_latency_ms),
                    state_snapshot = excluded.state_snapshot,
                    updated_at = excluded.updated_at;
                """,
                (
                    thread_id,
                    title,
                    raw_query,
                    destination,
                    days,
                    budget_cny,
                    status,
                    latest_checkpoint_id,
                    passed_int,
                    total_tokens,
                    total_cost_usd,
                    first_token_ms,
                    total_latency_ms,
                    snapshot_json,
                    now_iso,
                    now_iso,
                ),
            )
            conn.commit()

    async def list_sessions(self, limit: int = 30) -> list[dict[str, Any]]:
        await self.initialize()
        if self._backend == "postgresql_checkpointer" and self._pg_pool is not None:
            async with self._pg_pool.connection() as conn:
                cur = await conn.execute(
                    """
                    SELECT thread_id, title, raw_query, destination, days, budget_cny, status,
                           latest_checkpoint_id, constraint_passed, total_tokens, total_cost_usd,
                           first_token_ms, total_latency_ms, created_at, updated_at
                    FROM trip_sessions
                    ORDER BY updated_at DESC
                    LIMIT %s;
                    """,
                    (limit,),
                )
                rows = await cur.fetchall()
                return [dict(r) for r in rows]

        self._init_local_meta_db()
        with sqlite3.connect(self._meta_sqlite_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT thread_id, title, raw_query, destination, days, budget_cny, status,
                       latest_checkpoint_id, constraint_passed, total_tokens, total_cost_usd,
                       first_token_ms, total_latency_ms, created_at, updated_at
                FROM trip_sessions
                ORDER BY updated_at DESC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                if d["constraint_passed"] is not None:
                    d["constraint_passed"] = bool(d["constraint_passed"])
                out.append(d)
            return out

    async def delete_session(self, thread_id: str) -> bool:
        await self.initialize()
        if self._backend == "postgresql_checkpointer" and self._pg_pool is not None:
            async with self._pg_pool.connection() as conn:
                cur = await conn.execute("DELETE FROM trip_sessions WHERE thread_id = %s;", (thread_id,))
                deleted = (cur.rowcount or 0) > 0
                for tbl in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                    try:
                        await conn.execute(f"DELETE FROM {tbl} WHERE thread_id = %s;", (thread_id,))
                    except Exception:
                        pass
                return deleted

        self._init_local_meta_db()
        with sqlite3.connect(self._meta_sqlite_path) as conn:
            cur = conn.execute("DELETE FROM trip_sessions WHERE thread_id = ?;", (thread_id,))
            deleted = (cur.rowcount or 0) > 0
            conn.commit()
        if self._sqlite_conn is not None:
            for tbl in ("writes", "checkpoints"):
                try:
                    await self._sqlite_conn.execute(f"DELETE FROM {tbl} WHERE thread_id = ?;", (thread_id,))
                except Exception:
                    pass
            await self._sqlite_conn.commit()
        return deleted

    async def clear_all_sessions(self) -> int:
        await self.initialize()
        if self._backend == "postgresql_checkpointer" and self._pg_pool is not None:
            async with self._pg_pool.connection() as conn:
                cur = await conn.execute("DELETE FROM trip_sessions;")
                count = cur.rowcount or 0
                for tbl in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                    try:
                        await conn.execute(f"DELETE FROM {tbl};")
                    except Exception:
                        pass
                return count

        self._init_local_meta_db()
        with sqlite3.connect(self._meta_sqlite_path) as conn:
            cur = conn.execute("DELETE FROM trip_sessions;")
            count = cur.rowcount or 0
            conn.commit()
        if self._sqlite_conn is not None:
            for tbl in ("writes", "checkpoints"):
                try:
                    await self._sqlite_conn.execute(f"DELETE FROM {tbl};")
                except Exception:
                    pass
            await self._sqlite_conn.commit()
        return count

    async def close(self) -> None:
        if self._pg_pool is not None:
            await self._pg_pool.close()
            self._pg_pool = None
        if self._sqlite_conn is not None:
            await self._sqlite_conn.close()
            self._sqlite_conn = None
        self._saver = None
        self._backend = "uninitialized"


checkpointer_manager = CheckpointerManager()
