# 开发踩坑与调优记录 (Devlog)

本文档记录项目在 Windows 本地容器联调、真实 API 接入以及 50 条 Golden Set 评测过程中遇到并解决的实际工程问题。

---

## 1. 国内 API 被 Windows 系统代理劫持绕行与硅基流动长输入 `50609` 限流

- **现象**：
  1. 本机开启系统代理（用于访问 GitHub）时，调用硅基流动（`api.siliconflow.cn`）与高德接口偶发 `httpcore._async.http_proxy` `ReadTimeout`，日志频繁出现 `openai._base_client Retrying request`；
  2. 初始选用 `Qwen/Qwen3-32B` 跑单次超过 3k input tokens 的行程合成节点时，共享推理池直接返回 `HTTP 429 (code: 50609, System is too busy now)`，且未显式设置 `max_tokens` 时 L0 账户容易按默认最大输出窗口预扣 TPM 配额。
- **解决**：
  - 在 `app/core/config.py` 增加 `should_trust_proxy_env()`，对 `.cn`、`amap.com` 与本地回环地址统一向 `httpx.AsyncClient` 传入 `trust_env=False` 直连，消除代理绕行抖动；
  - 将 `generate_structured` 与独立裁判调用统一改为 `astream` 流式分块收集（开启 `stream_usage=True` 保留精确 Token 账单）并加上硬墙钟超时与 429 滑动窗口退避；
  - 实测吞吐对比后，将主合成模型定为 `Qwen/Qwen2.5-14B-Instruct`（4k 长输入直连首包 ~300ms、无 `50609` 拦截），将意图提取、Query 改写与报告导览流式节点定为 `Qwen/Qwen2.5-7B-Instruct`，并显式收紧各档 `max_tokens`。

---

## 2. 异构裁判（`DeepSeek-V3`）抓出的引用角标错位与复合景区简称对齐问题

- **现象**：首轮用 `deepseek-ai/DeepSeek-V3` 对 `GS-01`（杭州两日慢游）做独立引用蕴含评测时，尽管内部校验器通过，但外部裁判给出的引用忠实准确率仅为 `66.7%`，评语提示“灵隐寺门票和开放时间信息有误，部分引用不准确”。
- **原因**：
  1. **引用绑定粒度过粗**：`report.py` 初版把站点关联的 `POI-xx`（景点票价/开放时间）和 `ROUTE-xx`（前序公交耗时）角标统一拼在景点标题行末尾，导致裁判核验该行门票断言与 `ROUTE-xx` 公交证据时判定为 `UNSUPPORTED`；
  2. **高德简称与本地票价库复合名未对齐**：高德实况接口返回“灵隐飞来峰景区”，而本地票价补充库中记录为“灵隐寺与飞来峰景区（75 元，06:30-18:00）”，简单子串匹配失败后门票回退为 `0 元`，与 RAG 攻略片段中的 75 元产生事实冲突。
- **解决**：
  - 在 `app/agent/nodes/report.py` 按证据源类型拆分角标挂载位置：`ROUTE-xx` 仅挂载到“交通接驳”行，`POI-xx` 与实体匹配的 `DOC-xx` 挂载到“景点票价与开放时间”行，同时只对正文导览流式润色、确定性拼接末尾预算核验表与引用列表；
  - 在 `app/mcp_server/tools/amap_poi.py` 增加 `_extract_core_aliases()` 切分复合景区子实体对齐票价与闭馆日。修复后在 50 条全量评测中，独立裁判测得的引用忠实准确率由基线的 `46.0%` 提升至 `96.0%`。

---

## 3. 压测中 `httpx.ASGITransport` 内存缓冲导致 SSE 首字延迟失真（`0.00s`）

- **现象**：首次运行 `evals/benchmark_perf.py` 测量 `/api/v1/trips/stream` 的流式首字延迟时，输出的 `SSE 首帧延迟` 高达 `83s`，而 `报告节点 TTFT` 却显示为 `0.00s`。
- **原因**：`httpx.ASGITransport` 在进程内调用 ASGI 应用时会等待整个响应流结束后再一次性构造响应体，导致 `resp.aiter_lines()` 在最后一刻瞬间读出所有事件，无法反映真实网络分块传输。
- **解决**：在 `benchmark_perf.py` 中改为动态分配空闲本地端口拉起真实 `uvicorn.Server`，通过真实 TCP HTTP/1.1 连接逐行读取 SSE 事件流，实测得到 `SSE` 首帧到达延迟 P50 为 `3 ms`，报告节点流式首字延迟（TTFT）P50 为 `0.23 s`、P95 为 `0.33 s`。

---

## 4. LangGraph `interrupt()` 挂起时机、Windows `psycopg3` 事件循环与高德并发限流

- **`interrupt()` 挂起时尚未执行节点 `return`**：`clarify` 节点执行到 `interrupt()` 时直接抛出内部 `GraphInterrupt` 保存快照，`state["user_constraints"]` 尚未写入，导致前端左侧任务列表曾显示“待定 2日出行规划”。改为在 `trip_service.py` 处于挂起态时优先读取 `interrupt.value["extracted_so_far"]`，并对 `interrupt()` 前的结构化抽取结果写 Redis 缓存，避免用户点确认重入节点时重复扣减 Token。
- **Windows 下 `psycopg3` 异步模式报错**：Python 在 Windows 默认使用 `ProactorEventLoop`，导致连接 Docker PostgreSQL（`AsyncPostgresSaver` 与 `pgvector`）报 `Psycopg cannot use the 'ProactorEventLoop'`；在 `app/__init__.py` 统一设置 `WindowsSelectorEventLoopPolicy()` 解决。
- **高德个人 Web 服务 Key 3 QPS 限流**：`parallel_retrieve` 使用 `asyncio.gather` 并发查多日 POI、天气与公交路线时会触发 `CUQPS_HAS_EXCEEDED_THE_LIMIT`（实测压测日志中亦捕获到 `attempt 1/3 failed` 并自动恢复）；通过 `resilience.py` 中的滑动间隔限流器 + Single-Flight 单飞锁 + Redis 缓存平滑吸收并发峰值。

---

## 5. 50 条 Golden Set 剩余 12%（6/50）未通过样本归因

在 `N = 50` 全量评测（`docs/benchmarks/golden_set_eval_report.md`）中，`full_agent` 整单硬约束通过率为 `88.0%`（44/50），对未通过的 6 条样本逐条复盘归因如下：
1. **高德子点位粒度闭馆元数据缺失（4 条：`GS-08`、`GS-12`、`GS-18`、`GS-27`）**：高德实况接口返回了带括号或子殿名的条目（如 `故宫博物院-景仁宫`、`苏州博物馆(本馆)`、`上海豫园`），部分条目未被启发式闭馆规则打上 `closed_weekdays=[0]`，导致内部校验器放行但被外部独立日历真值审计器拦截；后续可将外部闭馆规则表下沉至工具清洗层并在校验器中直接反查原始证据。
2. **7B 轻量模型在口语化输入上偶发漏提目的地（2 条：`GS-21`、`GS-36`）**：`clarify` 节点的 7B 模型在个别方言/口语表述（如“巴适慢生活”）上返回了空 `destination` 字段并覆盖了规则提取结果；后续合并抽取结果时应保留规则识别出的非空城市字段兜底。
