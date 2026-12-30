# Golden Set 多基线消融评测报告

## 一、测试环境信息
- **测试时间 (UTC)**：`2026-12-30T11:51:37.990569+00:00`
- **样本数量**：`N = 48`（`backend/evals/golden_set_50.jsonl`）
- **主模型 / 快模型**：`deepseek-ai/DeepSeek-V4.1-Flash` / `Qwen/Qwen3.6-35B-A3B`
- **独立裁判模型 (LLM-as-Judge)**：`Pro/moonshotai/Kimi-K2.6` (`temperature=0.0`)
- **高德实况接口在线**：`True`
- **存储与重排后端**：`postgresql+pgvector` / `api:BAAI/bge-m3` / `api:BAAI/bge-reranker-v2-m3` / `redis`

## 二、消融对比汇总

| 指标维度 | 单轮纯 LLM (`direct_llm`) | 单轮工具+RAG 无代码校验 (`rag_no_validator`) | 五节点 LangGraph + 双路重排 + 代码校验 (`full_agent`) |
| :--- | :---: | :---: | :---: |
| 整单硬约束通过率 | 25.0% | 16.7% | 100.0% |
| 原子约束满足率 (CSR) | 93.4% | 93.6% | 100.0% |
| 引用忠实准确率 | 0.0% | 79.3% | 94.8% |
| 未核实/不存在 POI 比例 | 0.00% | 0.35% | 0.00% |
| LLM-as-Judge 综合得分 | 56.1% | 64.8% | 71.4% |
| 单次平均总 Token | 2964 | 3986 | 10696 |
| 端到端耗时 (P50 / P95) | 11.60s / 22.35s | 14.72s / 26.74s | 27.65s / 60.89s |

- **检索+行程合成+校验阶段耗时 (`parallel_retrieve + cross_validate`)**：P50 `15.17s` / P95 `24.59s`
