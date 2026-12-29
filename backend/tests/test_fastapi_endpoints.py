from __future__ import annotations

import uuid

import pytest
from httpx import ASGITransport, AsyncClient

from app.agent.checkpointer import checkpointer_manager
from app.core.cache import cache_manager
from app.main import app
from app.rag.store import vector_store


@pytest.mark.asyncio
async def test_fastapi_health_rag_mcp_and_sse_trip_flow() -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        h_resp = await client.get("/api/v1/health")
        assert h_resp.status_code == 200
        h_json = h_resp.json()
        assert h_json["status"] == "ok"
        assert h_json["components"]["agentic_rag"]["kb_chunks"] >= 30

        kb_resp = await client.post(
            "/api/v1/kb/search",
            json={"query": "南京博物院周一闭馆吗", "city": "南京", "top_n": 3},
        )
        assert kb_resp.status_code == 200
        assert len(kb_resp.json()["results"]) >= 1

        mcp_resp = await client.post(
            "/api/v1/mcp/invoke",
            json={"tool_name": "intercity_ticket_query", "arguments": {"origin": "上海", "destination": "杭州"}},
        )
        assert mcp_resp.status_code == 200
        assert mcp_resp.json()["ok"] is True

        run_id = uuid.uuid4().hex[:10]
        thread_id = f"api_test_{run_id}"
        idem_key = f"pytest-idem-{run_id}"

        sse_resp = await client.post(
            "/api/v1/trips/stream",
            headers={"Idempotency-Key": idem_key},
            json={"query": "周末杭州两天、别太赶、预算 1000", "thread_id": thread_id, "auto_approve": True},
        )
        assert sse_resp.status_code == 200
        body_text = sse_resp.text
        assert "event: session.created" in body_text
        assert "event: validation.report" in body_text
        assert "event: report.delta" in body_text
        assert "event: done" in body_text

        sse_idem = await client.post(
            "/api/v1/trips/stream",
            headers={"Idempotency-Key": idem_key},
            json={"query": "周末杭州两天、别太赶、预算 1000", "auto_approve": True},
        )
        assert "event: session.idempotent_hit" in sse_idem.text

        ckpt_resp = await client.get(f"/api/v1/trips/{thread_id}/checkpoints")
        assert ckpt_resp.status_code == 200
        assert len(ckpt_resp.json()["checkpoints"]) >= 3

        del_resp = await client.delete(f"/api/v1/trips/{thread_id}")
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted"] is True

    await checkpointer_manager.close()
    await vector_store.close()
    await cache_manager.close()
