# Golden Set 多基线消融评测报告

## 一、测试环境信息
- **测试时间 (UTC)**：`2026-12-28T13:41:04.288170+00:00`
- **样本数量**：`N = 50`（`backend/evals/golden_set_50.jsonl`）
- **主模型 / 快模型**：`Qwen/Qwen2.5-14B-Instruct` / `Qwen/Qwen2.5-7B-Instruct`
- **独立裁判模型 (LLM-as-Judge)**：`deepseek-ai/DeepSeek-V3` (`temperature=0.0`)
- **高德实况接口在线**：`True`
- **存储与重排后端**：`postgresql+pgvector` / `api:BAAI/bge-m3` / `api:BAAI/bge-reranker-v2-m3` / `redis`

## 二、消融对比汇总

| 指标维度 | 单轮纯 LLM (`direct_llm`) | 单轮工具+RAG 无代码校验 (`rag_no_validator`) | 五节点 LangGraph + 双路重排 + 代码校验 (`full_agent`) |
| :--- | :---: | :---: | :---: |
| 整单硬约束通过率 | 24.0% | 26.0% | 88.0% |
| 原子约束满足率 (CSR) | 93.0% | 90.4% | 98.7% |
| 引用忠实准确率 | 0.0% | 46.0% | 96.0% |
| 未核实/不存在 POI 比例 | 0.00% | 0.33% | 0.00% |
| LLM-as-Judge 综合得分 | 88.7% | 85.0% | 86.6% |
| 单次平均总 Token | 2728 | 4368 | 10575 |
| 端到端耗时 (P50 / P95) | 34.69s / 58.52s | 42.08s / 65.99s | 91.19s / 167.17s |

- **检索+行程合成+校验阶段耗时 (`parallel_retrieve + cross_validate`)**：P50 `34.39s` / P95 `68.82s`
