# Golden Set 多基线消融评测报告

## 一、测试环境信息
- **测试时间 (UTC)**：`2026-12-30T03:25:40.373434+00:00`
- **样本数量**：`N = 50`（`backend/evals/golden_set_50.jsonl`）
- **主模型 / 快模型**：`deepseek-ai/DeepSeek-V4.1-Flash` / `Qwen/Qwen3.6-35B-A3B`
- **独立裁判模型 (LLM-as-Judge)**：`Pro/moonshotai/Kimi-K2.6` (`temperature=0.0`)
- **高德实况接口在线**：`True`
- **存储与重排后端**：`postgresql+pgvector` / `api:BAAI/bge-m3` / `api:BAAI/bge-reranker-v2-m3` / `redis`

## 二、消融对比汇总

| 指标维度 | 单轮纯 LLM (`direct_llm`) | 单轮工具+RAG 无代码校验 (`rag_no_validator`) | 五节点 LangGraph + 双路重排 + 代码校验 (`full_agent`) |
| :--- | :---: | :---: | :---: |
| 整单硬约束通过率 | 20.0% | 26.0% | 84.0% |
| 原子约束满足率 (CSR) | 92.7% | 93.9% | 98.6% |
| 引用忠实准确率 | 0.0% | 71.5% | 78.0% |
| 未核实/不存在 POI 比例 | 0.00% | 0.00% | 0.00% |
| LLM-as-Judge 综合得分 | 66.1% | 67.3% | 55.1% |
| 单次平均总 Token | 3150 | 4043 | 12418 |
| 端到端耗时 (P50 / P95) | 9.03s / 20.89s | 8.41s / 16.76s | 40.89s / 143.10s |

- **检索+行程合成+校验阶段耗时 (`parallel_retrieve + cross_validate`)**：P50 `9.96s` / P95 `25.42s`
