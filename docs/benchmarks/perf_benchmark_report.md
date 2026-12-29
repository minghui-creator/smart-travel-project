# 检索并发缓存耗时、SSE 首字延迟与 Token 消耗实测报告

- **测试时间 (UTC)**：`2026-12-28T14:30:02.791203+00:00` ｜ **样本数**：`N = 10`
- **模型配置**：主模型 `Qwen/Qwen2.5-14B-Instruct` / 快模型 `Qwen/Qwen2.5-7B-Instruct`
- **基础设施**：高德实况 `True` ｜ 向量库 `postgresql+pgvector` ｜ 缓存 `redis`

## 一、串行检索 vs `asyncio.gather` 并行与缓存命中耗时
| 调用模式 | P50 耗时 | P95 耗时 |
| :--- | :---: | :---: |
| 串行无缓存调用（工具 + RAG 顺序执行） | 5738 ms | 6978 ms |
| `asyncio.gather` 并行调用（冷缓存） | 4152 ms | 6526 ms |
| `asyncio.gather` 并行调用（Redis 热缓存命中） | 19 ms | 22 ms |

## 二、报告流式 SSE 首字延迟 (TTFT) 与 Token 消耗对比
- **SSE 首帧事件到达延迟 (P50)**：`3 ms`
- **报告节点流式首字延迟 (TTFT)**：P50 `0.23 s` / P95 `0.33 s`
- **多轮累积原始 JSON 上下文 ReAct 平均消耗**：`26374` tokens/次
- **五节点快慢模型分层 + 证据摘要裁剪平均消耗**：`10127` tokens/次
- **平均 Token 降幅**：**`61.6%`**
