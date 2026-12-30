from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.agent.checkpointer import checkpointer_manager
from app.agent.graph import build_travel_agent_graph
from app.core.cache import cache_manager
from app.core.config import PROJECT_ROOT, settings
from app.rag.embeddings import embedding_service
from app.rag.pipeline import rag_pipeline
from app.rag.reranker import reranker_service
from app.rag.store import vector_store
from app.schemas.domain import EvidenceItem, StructuredItinerary
from evals.baselines import (
    BaselineRunResult,
    run_direct_llm_baseline,
    run_rag_no_validator_baseline,
)
from evals.independent_judge import (
    audit_hard_constraints_independently,
    evaluate_independently_with_llm_and_amap,
)

EVAL_DIR = Path(__file__).resolve().parent
RAW_RESULTS_DIR = EVAL_DIR / "results"
CHECKPOINT_PATH = RAW_RESULTS_DIR / "eval_checkpoint.jsonl"
DOCS_BENCHMARK_DIR = PROJECT_ROOT / "docs" / "benchmarks"
GOLDEN_SET_PATH = EVAL_DIR / "golden_set_50.jsonl"


def load_golden_set(limit: int | None = None) -> list[dict[str, Any]]:
    cases = [
        json.loads(line)
        for line in GOLDEN_SET_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return cases[:limit] if limit else cases


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * p))))
    return round(s[idx], 2)


def _aggregate_system_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {}
    latencies = [float(r["latency_ms"]) for r in records]
    tokens = [int(r["total_tokens"]) for r in records]
    return {
        "n": len(records),
        "hard_constraint_pass_rate": round(sum(1 for r in records if r["all_hard_passed"]) / len(records), 4),
        "atomic_constraint_satisfaction_rate": round(statistics.mean(r["atomic_csr"] for r in records), 4),
        "citation_accuracy_rate": round(statistics.mean(r["citation_accuracy_rate"] for r in records), 4),
        "fabricated_poi_rate": round(statistics.mean(r["fabricated_poi_rate"] for r in records), 4),
        "judge_correctness_score": round(statistics.mean(r["judge_correctness_score"] for r in records), 4),
        "avg_total_tokens": round(statistics.mean(tokens), 1),
        "total_cost_usd": round(sum(float(r["cost_usd"]) for r in records), 5),
        "p50_latency_ms": _percentile(latencies, 0.50),
        "p95_latency_ms": _percentile(latencies, 0.95),
    }


async def _evaluate_single_output(
    case: dict[str, Any],
    system_name: str,
    itinerary: StructuredItinerary,
    report_md: str,
    evidences: dict[str, EvidenceItem],
    latency_ms: float,
    prompt_tokens: int,
    completion_tokens: int,
    cost_usd: float,
    judge_model: str | None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    hc = audit_hard_constraints_independently(case, itinerary)
    judge = await evaluate_independently_with_llm_and_amap(
        case=case,
        itinerary=itinerary,
        report_markdown=report_md,
        evidences=evidences,
        judge_model=judge_model,
    )
    return {
        "id": case["id"],
        "system": system_name,
        "query": case["query"],
        "tags": case.get("tags", []),
        "all_hard_passed": hc["all_hard_passed"],
        "atomic_csr": hc["atomic_csr"],
        "audited_total_cost_cny": hc["audited_total_cost_cny"],
        "budget_limit_cny": case["max_budget"],
        "hard_failures": hc["failures"],
        "citation_accuracy_rate": judge["citation_accuracy_rate"],
        "fabricated_poi_rate": judge["fabricated_poi_rate"],
        "fabricated_pois": judge["fabricated_pois"],
        "judge_correctness_score": judge["judge_correctness_score"],
        "judge_critique": judge["judge_critique"],
        "latency_ms": latency_ms,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "cost_usd": cost_usd,
        **(extra_meta or {}),
    }


def _load_checkpoint_map(expected_systems: list[str], llm_model: str, judge_model: str) -> dict[str, dict[str, dict[str, Any]]]:
    if not CHECKPOINT_PATH.exists():
        return {}
    completed: dict[str, dict[str, dict[str, Any]]] = {}
    for line in CHECKPOINT_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if row.get("llm_model") != llm_model or row.get("judge_model") != judge_model:
                continue
            recs = row.get("records") or {}
            if all(sys_name in recs for sys_name in expected_systems):
                completed[row["case_id"]] = recs
        except Exception:
            continue
    return completed


async def _run_single_case(
    idx: int,
    total_cases: int,
    case: dict[str, Any],
    active_baselines: list[str],
    graph: Any,
    judge_model: str | None,
    ckpt_lock: asyncio.Lock,
) -> dict[str, dict[str, Any]]:
    baseline_outputs: dict[str, BaselineRunResult] = {}
    for b_mode in active_baselines:
        runner = run_direct_llm_baseline if b_mode == "direct_llm" else run_rag_no_validator_baseline
        baseline_outputs[b_mode] = await runner(case["query"])

    t0 = time.perf_counter()
    state_out = await graph.ainvoke(
        {
            "thread_id": f"eval_{case['id']}_{int(time.time() * 1000)}",
            "raw_query": case["query"],
            "auto_approve": True,
            "clarification_round": 0,
            "is_clarified": False,
            "outline_approved": False,
            "skip_plan_interrupt": False,
            "retry_count": 0,
            "node_traces": [],
            "validation_history": [],
        }
    )
    agent_ms = round((time.perf_counter() - t0) * 1000, 2)
    agent_itin = StructuredItinerary.model_validate(state_out["draft_itinerary"])
    agent_evs = {
        k: EvidenceItem.model_validate(v)
        for k, v in (state_out.get("evidences") or {}).items()
    }
    traces = state_out.get("node_traces") or []
    p_tok = sum(int(s.get("prompt_tokens", 0)) for s in traces)
    c_tok = sum(int(s.get("completion_tokens", 0)) for s in traces)
    c_usd = round(sum(float(s.get("cost_usd", 0.0)) for s in traces), 6)
    retrieve_validate_ms = round(
        sum(
            float(s.get("latency_ms", 0.0))
            for s in traces
            if s.get("node") in ("parallel_retrieve", "cross_validate")
        ),
        2,
    )
    degraded_nodes = [str(s.get("node")) for s in traces if s.get("status") == "degraded"]

    # Evaluate systems sequentially on the independent Judge to avoid per-minute TPM burst queuing timeouts
    sys_order = [*active_baselines, "full_agent"]
    evaluated_list: list[dict[str, Any]] = []
    for b_mode in active_baselines:
        b_res = baseline_outputs[b_mode]
        evaluated_list.append(
            await _evaluate_single_output(
                case=case,
                system_name=b_mode,
                itinerary=b_res.itinerary,
                report_md=b_res.report_markdown,
                evidences=b_res.evidences,
                latency_ms=b_res.latency_ms,
                prompt_tokens=b_res.prompt_tokens,
                completion_tokens=b_res.completion_tokens,
                cost_usd=b_res.cost_usd,
                judge_model=judge_model,
            )
        )
    evaluated_list.append(
        await _evaluate_single_output(
            case=case,
            system_name="full_agent",
            itinerary=agent_itin,
            report_md=state_out.get("final_report_markdown", ""),
            evidences=agent_evs,
            latency_ms=agent_ms,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            cost_usd=c_usd,
            judge_model=judge_model,
            extra_meta={
                "retries_used": state_out.get("retry_count", 0),
                "retrieve_validate_stage_ms": retrieve_validate_ms,
                "degraded_nodes": degraded_nodes,
            },
        )
    )
    case_records = {sys_name: rec for sys_name, rec in zip(sys_order, evaluated_list)}

    async with ckpt_lock:
        RAW_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        ckpt_row = {
            "case_id": case["id"],
            "llm_model": settings.llm_model,
            "judge_model": judge_model or settings.llm_model,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "records": case_records,
        }
        with CHECKPOINT_PATH.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(ckpt_row, ensure_ascii=False) + "\n")

        print(f"\n--- [{idx:02d}/{total_cases:02d}] {case['id']}: {case['query']} ---")
        for sys_name in sys_order:
            rec = case_records[sys_name]
            deg_note = f" | degraded={rec['degraded_nodes']}" if rec.get("degraded_nodes") else ""
            print(
                f"  [{sys_name:<16}] HardPass={rec['all_hard_passed']} | CSR={rec['atomic_csr']*100:5.1f}% | "
                f"Cite={rec['citation_accuracy_rate']*100:5.1f}% | FabPOI={rec['fabricated_poi_rate']*100:4.1f}% | "
                f"Judge={rec['judge_correctness_score']*100:5.1f}% | Tokens={rec['total_tokens']} | {rec['latency_ms']:.0f}ms{deg_note}",
                flush=True,
            )

    return case_records


async def run_real_evaluation(
    limit: int | None = None,
    baselines: list[str] | None = None,
    judge_model: str | None = None,
    require_prod_infra: bool = False,
    concurrency: int = 1,
    resume: bool = True,
    reset_checkpoint: bool = False,
) -> dict[str, Any]:
    if not settings.has_llm_key:
        print(
            "\n[ERROR] 未检测到 LLM_API_KEY。请先在项目根目录 `.env` 中配置 LLM_API_KEY 后再运行评测：\n"
            "    uv run python -m evals.run_eval\n",
            file=sys.stderr,
        )
        sys.exit(2)

    if reset_checkpoint and CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()

    await cache_manager.initialize()
    await checkpointer_manager.initialize()
    await rag_pipeline.ensure_seeded()

    if require_prod_infra:
        if vector_store.backend_name != "postgresql+pgvector" or cache_manager.backend_name != "redis":
            raise RuntimeError(
                f"--require-prod-infra 已开启，但当前存储后端为 vector_store={vector_store.backend_name}, "
                f"cache={cache_manager.backend_name}。请先启动 PostgreSQL(pgvector) 与 Redis。"
            )

    active_baselines = baselines if baselines is not None else ["direct_llm", "rag_no_validator"]
    expected_systems = [*active_baselines, "full_agent"]
    effective_judge = judge_model or settings.eval_judge_model
    cases = load_golden_set(limit=limit)
    graph = build_travel_agent_graph(checkpointer=None)

    cached_cases = (
        _load_checkpoint_map(expected_systems, settings.llm_model, effective_judge)
        if resume
        else {}
    )

    print(
        f"=== Running Golden Set Evaluation (N={len(cases)}, concurrency={concurrency}, resumed={len(cached_cases)}) ===\n"
        f"LLM Model     : {settings.llm_model} (fast: {settings.llm_fast_model})\n"
        f"Judge Model   : {effective_judge}\n"
        f"Amap Live API : {settings.has_amap_key}\n"
        f"Vector Store  : {vector_store.backend_name} ({embedding_service.backend_name})\n"
        f"Reranker      : {reranker_service.backend_name}\n"
        f"Cache Backend : {cache_manager.backend_name}\n"
        f"Baselines     : {active_baselines}\n",
        flush=True,
    )

    sem = asyncio.Semaphore(max(1, concurrency))
    ckpt_lock = asyncio.Lock()
    ordered_case_results: list[dict[str, dict[str, Any]] | None] = [None] * len(cases)

    async def _worker(pos: int, case: dict[str, Any]) -> None:
        cid = case["id"]
        if cid in cached_cases:
            ordered_case_results[pos] = cached_cases[cid]
            print(f"  [RESUMED {pos+1:02d}/{len(cases):02d}] {cid} loaded from checkpoint.", flush=True)
            return
        async with sem:
            ordered_case_results[pos] = await _run_single_case(
                idx=pos + 1,
                total_cases=len(cases),
                case=case,
                active_baselines=active_baselines,
                graph=graph,
                judge_model=judge_model,
                ckpt_lock=ckpt_lock,
            )

    await asyncio.gather(*[_worker(i, c) for i, c in enumerate(cases)])

    results_by_system: dict[str, list[dict[str, Any]]] = {s: [] for s in expected_systems}
    for case_rec in ordered_case_results:
        assert case_rec is not None
        for s in expected_systems:
            results_by_system[s].append(case_rec[s])

    aggregates = {sys_name: _aggregate_system_records(recs) for sys_name, recs in results_by_system.items()}
    rv_stage_times = [float(r["retrieve_validate_stage_ms"]) for r in results_by_system["full_agent"]]
    aggregates["full_agent"]["retrieve_validate_p50_ms"] = _percentile(rv_stage_times, 0.50)
    aggregates["full_agent"]["retrieve_validate_p95_ms"] = _percentile(rv_stage_times, 0.95)

    provenance = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "sample_count": len(cases),
        "llm_model": settings.llm_model,
        "llm_fast_model": settings.llm_fast_model,
        "judge_model": effective_judge,
        "llm_base_url": settings.llm_base_url,
        "amap_live_api": settings.has_amap_key,
        "vector_store_backend": vector_store.backend_name,
        "embedding_backend": embedding_service.backend_name,
        "reranker_backend": reranker_service.backend_name,
        "cache_backend": cache_manager.backend_name,
        "checkpointer_backend": checkpointer_manager.backend_name,
    }

    payload = {
        "provenance": provenance,
        "summary": aggregates,
        "details": results_by_system,
    }

    RAW_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    ts_slug = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw_json_path = RAW_RESULTS_DIR / f"eval_{ts_slug}.json"
    published_md_path = DOCS_BENCHMARK_DIR / "golden_set_eval_report.md"

    raw_json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    report_text = _render_markdown_report(provenance, aggregates)
    published_md_path.write_text(report_text, encoding="utf-8")

    await checkpointer_manager.close()
    await vector_store.close()
    await cache_manager.close()

    print(f"\n[DONE] 评测报告已输出至:\n  - {published_md_path}\n  - {raw_json_path}")
    return payload


def _render_markdown_report(
    prov: dict[str, Any],
    agg: dict[str, dict[str, Any]],
) -> str:
    systems = [k for k in ("direct_llm", "rag_no_validator", "full_agent") if k in agg and agg[k]]
    headers_map = {
        "direct_llm": "单轮纯 LLM (`direct_llm`)",
        "rag_no_validator": "单轮工具+RAG 无代码校验 (`rag_no_validator`)",
        "full_agent": "五节点 LangGraph + 双路重排 + 代码校验 (`full_agent`)",
    }

    lines = [
        "# Golden Set 多基线消融评测报告",
        "",
        "## 一、测试环境信息",
        f"- **测试时间 (UTC)**：`{prov['timestamp_utc']}`",
        f"- **样本数量**：`N = {prov['sample_count']}`（`backend/evals/golden_set_50.jsonl`）",
        f"- **主模型 / 快模型**：`{prov['llm_model']}` / `{prov['llm_fast_model']}`",
        f"- **独立裁判模型 (LLM-as-Judge)**：`{prov['judge_model']}` (`temperature=0.0`)",
        f"- **高德实况接口在线**：`{prov['amap_live_api']}`",
        f"- **存储与重排后端**：`{prov['vector_store_backend']}` / `{prov['embedding_backend']}` / `{prov['reranker_backend']}` / `{prov['cache_backend']}`",
        "",
        "## 二、消融对比汇总",
        "",
        "| 指标维度 | " + " | ".join(headers_map[s] for s in systems) + " |",
        "| :--- | " + " | ".join(":---:" for _ in systems) + " |",
        "| 整单硬约束通过率 | " + " | ".join(f"{agg[s]['hard_constraint_pass_rate']*100:.1f}%" for s in systems) + " |",
        "| 原子约束满足率 (CSR) | " + " | ".join(f"{agg[s]['atomic_constraint_satisfaction_rate']*100:.1f}%" for s in systems) + " |",
        "| 引用忠实准确率 | " + " | ".join(f"{agg[s]['citation_accuracy_rate']*100:.1f}%" for s in systems) + " |",
        "| 未核实/不存在 POI 比例 | " + " | ".join(f"{agg[s]['fabricated_poi_rate']*100:.2f}%" for s in systems) + " |",
        "| LLM-as-Judge 综合得分 | " + " | ".join(f"{agg[s]['judge_correctness_score']*100:.1f}%" for s in systems) + " |",
        "| 单次平均总 Token | " + " | ".join(f"{agg[s]['avg_total_tokens']:.0f}" for s in systems) + " |",
        "| 端到端耗时 (P50 / P95) | " + " | ".join(f"{agg[s]['p50_latency_ms']/1000:.2f}s / {agg[s]['p95_latency_ms']/1000:.2f}s" for s in systems) + " |",
    ]
    if "full_agent" in agg and "retrieve_validate_p95_ms" in agg["full_agent"]:
        fa = agg["full_agent"]
        lines.append("")
        lines.append(
            f"- **检索+行程合成+校验阶段耗时 (`parallel_retrieve + cross_validate`)**："
            f"P50 `{fa['retrieve_validate_p50_ms']/1000:.2f}s` / P95 `{fa['retrieve_validate_p95_ms']/1000:.2f}s`"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-baseline LLM evaluation on Golden Set")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate first N cases (default: all 50)")
    parser.add_argument(
        "--baselines",
        nargs="*",
        default=["direct_llm", "rag_no_validator"],
        choices=["direct_llm", "rag_no_validator"],
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default=os.environ.get("EVAL_JUDGE_MODEL", settings.eval_judge_model),
        help="Independent Judge LLM model name (default: Pro/moonshotai/Kimi-K2.6)",
    )
    parser.add_argument("--require-prod-infra", action="store_true")
    parser.add_argument("--concurrency", type=int, default=1, help="Number of cases to run in parallel")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing eval_checkpoint.jsonl")
    parser.add_argument("--reset-checkpoint", action="store_true", help="Delete eval_checkpoint.jsonl before running")
    args = parser.parse_args()
    try:
        asyncio.run(
            run_real_evaluation(
                limit=args.limit,
                baselines=args.baselines,
                judge_model=args.judge_model or None,
                require_prod_infra=args.require_prod_infra,
                concurrency=args.concurrency,
                resume=not args.no_resume,
                reset_checkpoint=args.reset_checkpoint,
            )
        )
    except Exception as exc:
        msg = str(exc)
        if "402" in msg or "balance is insufficient" in msg.lower():
            print(
                "\n[HTTP 402 账户余额不足] 当前 LLM_API_KEY 对应账户可用额度不足。\n"
                "请在硅基流动控制台完成实名认证领取赠送额度（或充值少量余额 / 更换有额度的 API Key）后重新执行评测。",
                file=sys.stderr,
            )
            sys.exit(3)
        raise


if __name__ == "__main__":
    main()
