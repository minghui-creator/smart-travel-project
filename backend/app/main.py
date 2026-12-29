from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.agent.checkpointer import checkpointer_manager
from app.agent.graph import agent_runtime
from app.api.routes import router as api_router
from app.core.cache import cache_manager
from app.core.config import settings
from app.rag.pipeline import rag_pipeline
from app.rag.store import vector_store

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    logger.info("Starting %s ...", settings.app_name)
    await cache_manager.initialize()
    await agent_runtime.get_graph()
    chunks = await rag_pipeline.ensure_seeded()
    logger.info(
        "Ready | VectorStore=%s (%d chunks) | Checkpointer=%s | Cache=%s",
        vector_store.backend_name,
        chunks,
        checkpointer_manager.backend_name,
        cache_manager.backend_name,
    )
    yield
    await cache_manager.close()
    await vector_store.close()
    await checkpointer_manager.close()


app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="智能出行规划 Agent：LangGraph 五节点编排 + FastMCP + 双路 RAG 重排 + 代码约束校验",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)
