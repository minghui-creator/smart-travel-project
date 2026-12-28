# 系统架构与工程设计说明

## 1. 编排拓扑：为什么采用“五节点状态图 + 代码校验闭环”

开放域出行规划同时包含**模糊意图交互**（用户只给“周末去哪、大概花多少”）和**多维硬约束组合**（日历星期几闭馆、跨城车票占预算比例、景点间真实公交耗时）。若使用自由循环的 ReAct Agent，常见两个工程问题：
1. **串行 Tool Call 轮次不可控**：逐个查询 POI、天气、路线与攻略通常需要 6~10 轮模型往返，不仅首字延迟高，而且每轮重复携带历史工具原始 JSON 导致输入 Token 膨胀。
2. **算术与日历校验不可靠**：让大模型在同一次生成中既写游记又自检“5 类开销累加是否超预算”、“出行第二天恰好是周一时某博物馆是否闭馆”，漏检率较高。

因此本系统基于 LangGraph `StateGraph` 拆分为职责单一的 5 个节点（见 `backend/app/agent/graph.py`）：

1. **`clarify`（需求澄清，含第 1 处 `interrupt()`）**
   - 使用轻量模型结合确定性规则提取出发地、目的地、天数、基准日期（如自动区分“周六日”与“周日周一”）、预算与节奏。
   - 若缺少影响预算或排期的关键要素（如未说明出发地导致无法判断高铁票是否计入总预算），调用 `interrupt()` 挂起并持久化状态，待前端补全后通过 `Command(resume=...)` 恢复。
2. **`plan`（分日大纲与预算预切分，含第 2 处 `interrupt()`）**
   - 生成每天的聚合游览片区、候选景点与五项预算分配初稿，再次 `interrupt()` 交由前端展示。用户可直接在界面增删候选景点、修改主题或调整总预算上限。
3. **`parallel_retrieve`（MCP 工具与 Agentic RAG 并发检索 + 证据合成）**
   - 通过 `asyncio.gather` 并发调用 FastMCP 工具（高德 POI、多日天气、跨城高铁时刻票价）与本地攻略库双路检索，再并发请求相邻候选景点的公交接驳耗时。
   - 所有外部返回统一封装为带编号的 `EvidenceItem`（`POI-xx`、`ROUTE-xx`、`WEATHER-01`、`TICKET-01`、`DOC-xx`），再由主模型仅基于证据池合成结构化行程 `StructuredItinerary`。
4. **`cross_validate`（确定性代码约束校验与条件路由）**
   - 纯 Python 校验器（`backend/app/validators/`）依次核算：
     - **预算**：`城际往返 + 住宿 + 门票 + 市内交通 + 餐饮 <= 预算上限`；
     - **时间轴与闭馆日**：根据具体日期推算星期几拦截周一/周二闭馆场馆，核对营业时间窗、前序站点结束+公交耗时是否重叠、单日总活跃时长是否超出节奏上限（如 `relaxed <= 390 分钟`）；
     - **溯源一致性**：核对每个景点是否绑定有效证据 ID、实体名称是否匹配、票价偏差是否在允许范围内。
   - 若存在硬违规且 `retry_count < max_validation_retries`（默认最多自愈 2 次），将结构化错误原因写入 `repair_instructions`：局部景点闭馆或票价偏高路由回 `parallel_retrieve` 重选，城际大交通本身占比过高路由回 `plan` 重新切分（自动置 `skip_plan_interrupt=True` 避免重复打扰用户）。
5. **`generate_report`（流式报告输出）**
   - 基于通过校验的行程表与引用序号表流式输出 Markdown 报告，前端可将正文中的 `[1][2]` 角标联动定位到右侧原始证据卡片。

---

## 2. FastMCP 工具层与四级降级策略

工具层位于 `backend/app/mcp_server/`，既可作为独立 MCP Server 进程（支持 `stdio` / `sse` / `streamable-http`）启动，也可由后端通过 `fastmcp.Client` 标准 JSON-RPC 协议在进程内调用。

每次工具调用均经过 `execute_resilient_tool`（`resilience.py`）：
1. **Redis 精确缓存与单飞锁**：对规范化参数计算 `SHA-256` 摘要，命中直接返回；并发相同请求共享同一个 `Future` 防止击穿。
2. **滑动间隔限流与超时重试**：通过 `AsyncRateLimiter` 控制高德 API 并发速率，遇网络抖动执行指数退避重试。
3. **Stale 影子缓存兜底**：写入正常缓存时同步维护长 TTL 的 `stale:` 键，上游超时失败时优先回退至近期历史缓存。
4. **本地城市数据集降级**：在未配置外部 API Key 或极端断网场景下，回退至 `data/fallback_catalog.json` 与球面距离公交估算器，并在返回信封标记 `degraded=True`。

---

## 3. Agentic RAG 混合检索链路

本地攻略知识库位于 `backend/data/guides/`（按 `##` 章节切分为带城市与标签元数据的 `KBChunk`），检索流程见 `backend/app/rag/pipeline.py`：
1. **多视角 Query 改写**：将用户模糊需求拆解为“门票开放时间与闭馆红线”、“顺路片区时长”、“食宿预算避坑”三路互补子查询。
2. **双路召回**：
   - `PostgreSQL + pgvector`（HNSW 余弦索引）负责语义匹配（例如“带父母别太累”召回“平路漫步、塔内有扶梯”）；
   - `Jieba`（注入旅游专名与“周一闭馆”词典）+ `BM25Okapi` 负责字面精确匹配。
3. **RRF 融合与 Cross-Encoder 重排**：采用倒数排序融合 $\text{RRF}(d) = \sum \frac{1}{60 + \text{rank}(d)}$ 合并多路候选，再调用 `BAAI/bge-reranker-v2-m3` 计算 Query-Chunk 相关性得分截取 Top-5。

---

## 4. 存储层依赖倒置 (`STORAGE_MODE=auto`)

为兼顾生产容器部署与本地轻量调试：
- 当检测到 PostgreSQL（`5432`）与 Redis（`6379`）可达时，自动启用 `postgresql+pgvector`、`AsyncPostgresSaver` 与 `Redis`；
- 当本地未启动容器且 `STORAGE_MODE=auto` 时，自动切换为持久化 `AsyncSqliteSaver`、本地 NumPy 向量文件与内存 TTL 缓存；生产环境或正式评测可通过 `STORAGE_MODE=postgres` / `--require-prod-infra` 强制要求完整基础设施在线。
