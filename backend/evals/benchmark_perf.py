from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from typing import Any

import socket
import uvicorn
from httpx import AsyncClient
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.agent.checkpointer import checkpointer_manager
from app.core.cache import cache_manager
from app.core.config import settings
from app.core.llm import collect_stream_with_wall_timeout, estimate_tokens, llm_gateway
from app.main import app
from app.mcp_server.client import mcp_client
from app.rag.pipeline import rag_pipeline
from app.rag.store import vector_store
from evals.run_eval import DOCS_BENCHMARK_DIR, RAW_RESULTS_DIR, _percentile, load_golden_set


async def _flush_test_cache() -> None:
    cache_manager._mem_store.clear()
    if cache_manager._redis_available and cache_manager._redis is not None:
        keys = await cache_manager._redis.keys("travel:*")
        if keys:
            await cache_manager._redis.delete(*keys)


async def measure_serial_vs_parallel_io(cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare wall-clock I/O latency across Serial uncached calls, Parallel cold cache, and Parallel warm Redis cache."""
    serial_times_ms: list[float] = []
    parallel_cold_ms: list[float] = []
    parallel_warm_ms: list[float] = []

    for case in cases:
        city = case["expected_city"]
        q = case["query"]

        await _flush_test_cache()
        t0 = time.perf_counter()
        poi_1 = await mcp_client.search_pois(city=city, keywords="热门景点", limit=6)
        _ = await mcp_client.search_pois(city=city, keywords="博物馆 园林 古迹", limit=6)
        _ = await mcp_client.get_weather(city=city, days=int(case["expected_days"]))
        _ = await mcp_client.query_tickets(origin="上海", destination=city)
        _ = await rag_pipeline.search(query=q, city=city, top_n_rerank=5)
        items = poi_1.data.items
        if len(items) >= 2:
            _ = await mcp_client.plan_route(
                city=city,
                origin_name=items[0].name,
                destination_name=items[1].name,
                origin_location=items[0].location,
                destination_location=items[1].location,
            )
        serial_times_ms.append(round((time.perf_counter() - t0) * 1000, 2))

        await _flush_test_cache()
        t1 = time.perf_counter()
        p_res = await asyncio.gather(
            mcp_client.search_pois(city=city, keywords="热门景点", limit=6),
            mcp_client.search_pois(city=city, keywords="博物馆 园林 古迹", limit=6),
            mcp_client.get_weather(city=city, days=int(case["expected_days"])),
            mcp_client.query_tickets(origin="上海", destination=city),
            rag_pipeline.search(query=q, city=city, top_n_rerank=5),
        )
        p_items = p_res[0].data.items
        if len(p_items) >= 2:
            await mcp_client.plan_route(
                city=city,
                origin_name=p_items[0].name,
                destination_name=p_items[1].name,
                origin_location=p_items[0].location,
                destination_location=p_items[1].location,
            )
        parallel_cold_ms.append(round((time.perf_counter() - t1) * 1000, 2))

        t2 = time.perf_counter()
        await asyncio.gather(
            mcp_client.search_pois(city=city, keywords="热门景点", limit=6),
            mcp_client.search_pois(city=city, keywords="博物馆 园林 古迹", limit=6),
            mcp_client.get_weather(city=city, days=int(case["expected_days"])),
            mcp_client.query_tickets(origin="上海", destination=city),
            rag_pipeline.search(query=q, city=city, top_n_rerank=5),
        )
        if len(p_items) >= 2:
            await mcp_client.plan_route(
                city=city,
                origin_name=p_items[0].name,
                destination_name=p_items[1].name,
                origin_location=p_items[0].location,
                destination_location=p_items[1].location,
            )
        parallel_warm_ms.append(round((time.perf_counter() - t2) * 1000, 2))

    return {
        "serial_p50_ms": _percentile(serial_times_ms, 0.50),
        "serial_p95_ms": _percentile(serial_times_ms, 0.95),
        "parallel_cold_p50_ms": _percentile(parallel_cold_ms, 0.50),
        "parallel_cold_p95_ms": _percentile(parallel_cold_ms, 0.95),
        "parallel_warm_p50_ms": _percentile(parallel_warm_ms, 0.50),
        "parallel_warm_p95_ms": _percentile(parallel_warm_ms, 0.95),
    }


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


async def measure_sse_ttft_and_token_comparison(
    cases: list[dict[str, Any]],
    concurrency: int = 2,
) -> dict[str, Any]:
    """Measure real TCP chunked SSE first-frame & report TTFT via a live Uvicorn server,
    and compare 5-node Agent tokens against 6-tool unpruned Multi-Turn ReAct tokens.
    """
    port = _find_free_port()
    uv_cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(uv_cfg)
    server_task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.05)

    sse_first_event_ms_list: list[float] = []
    report_ttft_ms_list: list[float] = []
    agent_tokens_list: list[int] = []
    multiturn_unpruned_tokens_list: list[int] = []

    client_llm = llm_gateway._build_client(fast=False, streaming=True, max_tokens=1600)
    sem = asyncio.Semaphore(max(1, concurrency))
    out_lock = asyncio.Lock()

    try:
        async with AsyncClient(
            base_url=f"http://127.0.0.1:{port}",
            timeout=240.0,
            trust_env=False,
        ) as http_client:
            async def _bench_one(idx: int, case: dict[str, Any]) -> None:
                async with sem:
                    tid = f"perf_{case['id']}_{int(time.time() * 1000)}"
                    t_req = time.perf_counter()
                    first_sse_ms: float | None = None
                    report_node_start_t: float | None = None
                    report_first_delta_ms: float | None = None

                    async with http_client.stream(
                        "POST",
                        "/api/v1/trips/stream",
                        json={"query": case["query"], "thread_id": tid, "auto_approve": True},
                    ) as resp:
                        current_event = ""
                        async for line in resp.aiter_lines():
                            now = time.perf_counter()
                            if first_sse_ms is None and line.strip():
                                first_sse_ms = round((now - t_req) * 1000, 2)
                            if line.startswith("event:"):
                                current_event = line[6:].strip()
                            elif line.startswith("data:"):
                                if current_event == "node.start":
                                    try:
                                        payload = json.loads(line[5:].strip())
                                        if payload.get("node") == "generate_report":
                                            report_node_start_t = now
                                    except Exception:
                                        pass
                                elif current_event == "report.delta" and report_first_delta_ms is None:
                                    base_t = report_node_start_t or t_req
                                    report_first_delta_ms = round((now - base_t) * 1000, 2)

                    detail_resp = await http_client.get(f"/api/v1/trips/{tid}")
                    st = detail_resp.json().get("state") or {}
                    traces = st.get("node_traces") or []
                    agent_tok = sum(
                        int(s.get("prompt_tokens", 0)) + int(s.get("completion_tokens", 0))
                        for s in traces
                    )

                    city = case["expected_city"]
                    poi_d1_env = await mcp_client.search_pois(city=city, keywords="热门景点", limit=8)
                    poi_d2_env = await mcp_client.search_pois(city=city, keywords="历史人文 博物馆 园林", limit=8)
                    raw_weather = (await mcp_client.get_weather(city=city, days=int(case["expected_days"]))).model_dump_json()
                    raw_ticket = (await mcp_client.query_tickets(origin="上海", destination=city)).model_dump_json()
                    p_items = poi_d1_env.data.items
                    if len(p_items) >= 2:
                        raw_route = (
                            await mcp_client.plan_route(
                                city=city,
                                origin_name=p_items[0].name,
                                destination_name=p_items[1].name,
                                origin_location=p_items[0].location,
                                destination_location=p_items[1].location,
                            )
                        ).model_dump_json()
                    else:
                        raw_route = "{}"
                    raw_rag = (await rag_pipeline.search(query=case["query"], city=city, top_n_rerank=5)).model_dump_json()

                    history = [
                        SystemMessage(content="你是旅行规划 ReAct Agent，请逐步阅读每轮工具返回的原始 JSON 数据，推理下一步并最终输出带引用的完整行程报告。"),
                        HumanMessage(content=f"用户需求：{case['query']}"),
                    ]
                    unpruned_total = 0
                    for step_label, raw_blob in (
                        ("Day1_POI检索原始JSON", poi_d1_env.model_dump_json()),
                        ("Day2_POI检索原始JSON", poi_d2_env.model_dump_json()),
                        ("天气预报原始JSON", raw_weather),
                        ("城际票务原始JSON", raw_ticket),
                        ("公共交通路径原始JSON", raw_route),
                        ("攻略知识库检索原始JSON", raw_rag),
                    ):
                        history.append(HumanMessage(content=f"[Tool Observation - {step_label}]:\n{raw_blob}"))
                        step_txt, usage = await collect_stream_with_wall_timeout(
                            client_llm,
                            history + [HumanMessage(content="请简要归纳当前已获取的信息（100字以内）。")],
                            wall_timeout_s=120.0,
                        )
                        p_t = int(usage.get("input_tokens") or sum(estimate_tokens(str(m.content)) for m in history))
                        c_t = int(usage.get("output_tokens") or estimate_tokens(step_txt))
                        unpruned_total += p_t + c_t
                        history.append(AIMessage(content=step_txt))

                    f_txt, f_usage = await collect_stream_with_wall_timeout(
                        client_llm,
                        history + [HumanMessage(content="请基于以上全部上下文生成完整的 Markdown 行程报告。")],
                        wall_timeout_s=120.0,
                    )
                    unpruned_total += int(f_usage.get("input_tokens") or sum(estimate_tokens(str(m.content)) for m in history))
                    unpruned_total += int(f_usage.get("output_tokens") or estimate_tokens(f_txt))

                    async with out_lock:
                        if first_sse_ms is not None:
                            sse_first_event_ms_list.append(first_sse_ms)
                        if report_first_delta_ms is not None:
                            report_ttft_ms_list.append(report_first_delta_ms)
                        agent_tokens_list.append(agent_tok)
                        multiturn_unpruned_tokens_list.append(unpruned_total)
                        print(
                            f"  [Perf {idx:02d}/{len(cases):02d}] {case['id']} | "
                            f"SSE 1stFrame={first_sse_ms}ms | Report SSE TTFT={report_first_delta_ms}ms | "
                            f"Agent Tokens={agent_tok} vs MultiTurn ReAct Tokens={unpruned_total}",
                            flush=True,
                        )

            await asyncio.gather(*[_bench_one(idx, c) for idx, c in enumerate(cases, start=1)])
    finally:
        server.should_exit = True
        await server_task

    avg_agent_tok = round(statistics.mean(agent_tokens_list), 1)
    avg_react_tok = round(statistics.mean(multiturn_unpruned_tokens_list), 1)
    token_saving_pct = round((1.0 - avg_agent_tok / max(1.0, avg_react_tok)) * 100, 2)

    return {
        "sse_first_frame_p50_ms": _percentile(sse_first_event_ms_list, 0.50),
        "report_ttft_p50_ms": _percentile(report_ttft_ms_list, 0.50),
        "report_ttft_p95_ms": _percentile(report_ttft_ms_list, 0.95),
        "avg_agent_tokens": avg_agent_tok,
        "avg_unpruned_react_tokens": avg_react_tok,
        "token_reduction_percent": token_saving_pct,
    }


async def run_perf_benchmark(limit: int = 10, concurrency: int = 3) -> dict[str, Any]:
    if not settings.has_llm_key:
        print(
            "\n[ERROR] 性能与 Token 压测需先在 `.env` 配置 LLM_API_KEY：\n"
            "    uv run python -m evals.benchmark_perf --limit 10\n",
            file=sys.stderr,
        )
        sys.exit(2)

    await cache_manager.initialize()
    await checkpointer_manager.initialize()
    await rag_pipeline.ensure_seeded()
    active_vector_store = vector_store.backend_name
    active_cache_backend = cache_manager.backend_name
    cases = load_golden_set(limit=limit)

    print(
        f"=== Running Latency, SSE TTFT & Token Benchmark (N={len(cases)}, "
        f"vector={active_vector_store}, cache={active_cache_backend}) ===",
        flush=True,
    )
    io_stats = await measure_serial_vs_parallel_io(cases)
    llm_stats = await measure_sse_ttft_and_token_comparison(cases, concurrency=concurrency)

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "sample_count": len(cases),
        "llm_model": settings.llm_model,
        "llm_fast_model": settings.llm_fast_model,
        "amap_live_api": settings.has_amap_key,
        "vector_store": active_vector_store,
        "cache_backend": active_cache_backend,
        "retrieval_io_latency": io_stats,
        "sse_and_token_efficiency": llm_stats,
    }

    RAW_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    out_json = RAW_RESULTS_DIR / "perf_benchmark.json"
    out_md = DOCS_BENCHMARK_DIR / "perf_benchmark_report.md"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# 检索并发缓存耗时、SSE 首字延迟与 Token 消耗实测报告",
        "",
        f"- **测试时间 (UTC)**：`{summary['timestamp_utc']}` ｜ **样本数**：`N = {summary['sample_count']}`",
        f"- **模型配置**：主模型 `{summary['llm_model']}` / 快模型 `{summary['llm_fast_model']}`",
        f"- **基础设施**：高德实况 `{summary['amap_live_api']}` ｜ 向量库 `{summary['vector_store']}` ｜ 缓存 `{summary['cache_backend']}`",
        "",
        "## 一、串行检索 vs `asyncio.gather` 并行与缓存命中耗时",
        "| 调用模式 | P50 耗时 | P95 耗时 |",
        "| :--- | :---: | :---: |",
        f"| 串行无缓存调用（工具 + RAG 顺序执行） | {io_stats['serial_p50_ms']:.0f} ms | {io_stats['serial_p95_ms']:.0f} ms |",
        f"| `asyncio.gather` 并行调用（冷缓存） | {io_stats['parallel_cold_p50_ms']:.0f} ms | {io_stats['parallel_cold_p95_ms']:.0f} ms |",
        f"| `asyncio.gather` 并行调用（Redis 热缓存命中） | {io_stats['parallel_warm_p50_ms']:.0f} ms | {io_stats['parallel_warm_p95_ms']:.0f} ms |",
        "",
        "## 二、报告流式 SSE 首字延迟 (TTFT) 与 Token 消耗对比",
        f"- **SSE 首帧事件到达延迟 (P50)**：`{llm_stats['sse_first_frame_p50_ms']:.0f} ms`",
        f"- **报告节点流式首字延迟 (TTFT)**：P50 `{llm_stats['report_ttft_p50_ms']/1000:.2f} s` / P95 `{llm_stats['report_ttft_p95_ms']/1000:.2f} s`",
        f"- **多轮累积原始 JSON 上下文 ReAct 平均消耗**：`{llm_stats['avg_unpruned_react_tokens']:.0f}` tokens/次",
        f"- **五节点快慢模型分层 + 证据摘要裁剪平均消耗**：`{llm_stats['avg_agent_tokens']:.0f}` tokens/次",
        f"- **平均 Token 降幅**：**`{llm_stats['token_reduction_percent']}%`**",
        "",
    ]
    out_md.write_text("\n".join(md), encoding="utf-8")

    await checkpointer_manager.close()
    await vector_store.close()
    await cache_manager.close()

    print(f"\n[DONE] 性能压测报告已输出至:\n  - {out_md}\n  - {out_json}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SSE TTFT, parallel IO, and token efficiency benchmark")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=3)
    args = parser.parse_args()
    try:
        asyncio.run(run_perf_benchmark(limit=args.limit, concurrency=args.concurrency))
    except Exception as exc:
        msg = str(exc)
        if "402" in msg or "balance is insufficient" in msg.lower():
            print(
                "\n[HTTP 402 账户余额不足] 当前 LLM_API_KEY 对应账户可用额度不足，请补充额度后重新运行压测。",
                file=sys.stderr,
            )
            sys.exit(3)
        raise


if __name__ == "__main__":
    main()
