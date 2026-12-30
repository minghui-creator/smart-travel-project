# Smart Travel Agent · 智能出行规划 Agent 平台

面向周末周边游与跨城出行场景的行程规划 Agent。针对单轮大模型直接生成攻略时常见的**忽略博物馆周一闭馆、总预算算术超支、路线跨区折返、虚构景点或票价**等问题，基于 **LangGraph 五节点状态图 + FastMCP 工具层 + 双路召回重排 Agentic RAG + Python 代码约束校验器** 构建可溯源、可人工介入修改的规划闭环。

---

## 核心模块

- **多阶段编排与人工协同（LangGraph）**：搭建 `clarify（澄清） → plan（大纲规划） → parallel_retrieve（并行检索） → cross_validate（交叉校验） → generate_report（流式报告）` 五节点状态图；通过 PostgreSQL Checkpointer（本地无容器时支持持久化 SQLite Checkpointer）保存执行快照，在**需求澄清**与**大纲确认**两处通过 `interrupt()` 支持人工补充信息、在线增删候选景点、调整预算、断点续跑及历史断点回放。
- **MCP 工具层（FastMCP）**：基于 `FastMCP` 封装高德地图 POI 检索、公共交通/驾车路径耗时规划、多日天气预报及城际高铁票务查询，客户端通过 `fastmcp.Client` 标准 JSON-RPC 协议调用；统一 `ToolEnvelope` Pydantic v2 Schema，内置 QPS 限流、超时退避重试、Redis 缓存与离线数据集降级。
- **Agentic RAG 检索链路**：基于 `PostgreSQL + pgvector`（HNSW 索引）构建多城市攻略知识库，实现 Query 多子句改写、Dense 向量与 Jieba BM25 双路召回、RRF 融合及 `BAAI/bge-reranker-v2-m3` 重排；所有工具返回与知识库切片统一映射为正文 `[1][2]` 引用角标，并用 Redis 做检索缓存与请求幂等保护。
- **确定性代码约束校验**：用纯 Python 校验器替代模型口头自检，逐项核验五项费用总和、日历星期闭馆冲突（如周一闭馆）、营业时间窗、相邻站点交通接驳时间轴、每日活跃时长上限及 POI 证据绑定关系；不满足时经条件边自动路由重搜或重规划（带最大重试上限）。
- **流式服务与独立评测**：`FastAPI + Pydantic v2 + SSE` 实时推送节点状态、中断表单与逐字报告流，配套 React + Tailwind 可视化工作台；内置 50 条模糊出行需求评测集（`backend/evals/golden_set_50.jsonl`），支持同模型多基线消融对比、外部规则硬约束审计与异构模型 `LLM-as-Judge` 引用忠实度评测。

---

## 架构流程

```mermaid
flowchart TB
    User["模糊出行输入<br/>例：周末杭州两天、别太赶、预算 1000"] --> API["FastAPI + SSE 接口<br/>Idempotency-Key 幂等"]

    subgraph Graph["LangGraph StateGraph (Postgres / SQLite Checkpointer)"]
        N1["1. clarify 需求澄清<br/>interrupt() 人工确认点 #1"] --> N2["2. plan 大纲与预算预切分<br/>interrupt() 人工确认点 #2 (在线编辑大纲)"]
        N2 --> N3["3. parallel_retrieve 并行检索与合成<br/>asyncio.gather 并发调度"]
        N3 --> N4["4. cross_validate 代码约束校验<br/>预算 / 闭馆日 / 开放时间 / 节奏 / 证据溯源"]
        N4 -- "校验通过 (pass)" --> N5["5. generate_report 报告流式输出<br/>SSE 逐字推送 + [n] 引用角标"]
        N4 -- "局部闭馆/超支/无依据 (re_retrieve)" --> N3
        N4 -- "城际交通占比过高 (re_plan)" --> N2
    end

    API --> N1
    N3 --> MCP["FastMCP 工具服务<br/>高德 POI / 路径规划 / 天气 / 高铁时刻<br/>限流 + 重试 + Redis 缓存 + 降级兜底"]
    N3 --> RAG["Agentic RAG<br/>Query 改写 → pgvector + BM25 → RRF → bge-reranker-v2-m3"]
```

详细设计见 [docs/architecture.md](docs/architecture.md)，联调问题排查与调优记录见 [docs/devlog.md](docs/devlog.md)。

---

## 目录结构

```text
smart-travel-project/
├── docker-compose.yml              # Postgres(pgvector) + Redis + FastMCP + Backend + Frontend 容器编排
├── .env.example                    # 环境变量配置示例
├── start_dev.ps1                   # Windows 本地开发一键启动脚本
├── deploy/                         # Postgres 初始化 SQL 与 Nginx SSE 反代配置
├── docs/
│   ├── architecture.md             # 状态机、混合检索与降级架构说明
│   ├── devlog.md                   # 开发联调踩坑与延迟调优记录
│   └── benchmarks/                 # 评测与性能压测输出报告目录
├── backend/
│   ├── app/
│   │   ├── core/                   # 配置、Redis 缓存与单飞锁、OpenAI 兼容 LLM 网关
│   │   ├── schemas/                # Pydantic v2 领域数据模型
│   │   ├── validators/             # 预算、时间轴/闭馆日、证据溯源三大确定性校验器
│   │   ├── mcp_server/             # FastMCP 工具服务、协议客户端与限流降级封装
│   │   ├── rag/                    # Query 改写、pgvector 存储、Jieba BM25、bge-reranker-v2-m3
│   │   ├── agent/                  # LangGraph 五节点定义、Checkpointer 与主图编译
│   │   ├── observability/          # 节点级耗时/Token 统计与可选 Langfuse 对接
│   │   └── api/                    # FastAPI REST + SSE 路由
│   ├── data/                       # 10 城本地 Markdown 攻略库与离线兜底城市数据
│   ├── evals/                      # 50 条 Golden Set、消融基线、独立裁判与性能压测脚本
│   └── tests/                      # 单元与端到端集成测试
└── frontend/                       # React + TypeScript + Vite + Tailwind 前端工作台
```

---

## 快速启动

### 1. 配置环境变量

```bash
cp .env.example .env
```

编辑 `.env` 填入：
- `LLM_API_KEY`：默认兼容硅基流动（`https://api.siliconflow.cn/v1`），单个 Key 可同时驱动三厂商异构模型组合：`deepseek-ai/DeepSeek-V4.1-Flash`（主规划模型）、`Qwen/Qwen3.6-35B-A3B`（MoE 激活 3B 提取/改写快模型）、`Pro/moonshotai/Kimi-K2.6`（独立评测裁判），以及 `BAAI/bge-m3` 与 `BAAI/bge-reranker-v2-m3`；
- `AMAP_API_KEY`：高德开放平台 **Web服务** Key（未配置时自动降级为内置 10 城离线数据集）。

### 2. 启动基础设施与服务

**方式 A：Docker Compose 全栈启动**
```bash
docker compose up --build -d
```

**方式 B：基础设施容器 + 本地前后端热重载开发**
```bash
# 启动带 pgvector 的 PostgreSQL 与 Redis
docker compose up -d postgres redis

# 终端 1：启动后端 (http://127.0.0.1:8000)
cd backend
uv sync --extra dev
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

# 终端 2：启动前端 (http://localhost:5173)
cd frontend
npm install
npm run dev
```
Windows 下也可直接运行根目录 `.\start_dev.ps1`，打开浏览器访问 `http://localhost:5173`。

---

## 测试与基准评测

```bash
cd backend

# 1. 运行单元与全链路集成测试
uv run pytest -v

# 2. 运行 50 条 Golden Set 多基线消融评测（需配置真实 LLM_API_KEY）
#    对比 direct_llm vs rag_no_validator vs full_agent，默认采用第三厂商 Pro/moonshotai/Kimi-K2.6 担任独立 LLM-as-Judge
uv run python -m evals.run_eval --require-prod-infra --reset-checkpoint --judge-model Pro/moonshotai/Kimi-K2.6

# 3. 运行串并行检索缓存耗时、SSE 首字延迟 (TTFT) 与 Token 消耗对比压测
uv run python -m evals.benchmark_perf --limit 10
```

运行完成后，汇总 Markdown 报告自动写入 [docs/benchmarks/golden_set_eval_report.md](docs/benchmarks/golden_set_eval_report.md) 与 [docs/benchmarks/perf_benchmark_report.md](docs/benchmarks/perf_benchmark_report.md)（逐样本原始 JSON 明细保存在本地 `backend/evals/results/`）。

### 实测基准摘要（`PostgreSQL+pgvector` + `Redis` + 高德/12306 实况接口）

- **Golden Set 多基线消融与两轮 Bad Case 驱动迭代**（主模型 `deepseek-ai/DeepSeek-V4.1-Flash`，快模型 `Qwen/Qwen3.6-35B-A3B`，第三厂商独立盲评裁判 `Pro/moonshotai/Kimi-K2.6`，覆盖 23 城含 13 个无本地攻略盲测城市，`N = 49`，第 50 条触发高德个人免费 Key 日配额上限）：
  - **整单硬约束通过率**：`direct_llm` `26.5%` (13/49) → `rag_no_validator` `16.3%` (8/49) → **`full_agent` 首轮 `84.0%` 迭代提升至二轮 `100.0%` (49/49)**（原子约束满足率 `93.5% → 100.0%`）；
  - **正文引用忠实准确率**：`direct_llm` `0.0%` → `rag_no_validator` `79.7%` → **`full_agent` 由首轮 `78.0%` 提升至 `94.9%`**（泛化盲测城市子集达 `97.4%`）；
  - **异构裁判 (`Kimi-K2.6`) 盲评综合分**：`direct_llm` `56.4%` → `rag_no_validator` `64.5%` → **`full_agent` `71.3%`**；前 48 条高德配额充足时编造 POI 比例为 `0.00%`（含第 49 条高德日配额耗尽边界样本整体为 `1.36%`）；
  - **端到端耗时 (P50 / P95)**：由首轮 `40.89s / 143.10s` 优化至 **`27.65s / 60.89s`**（核心检索+合成+校验阶段 P50 `15.17s` / P95 `24.59s`）。
- **检索并发、SSE 首字延迟与 Token 消耗**（`N = 10`，真实本地 `uvicorn` TCP 流式采样）：
  - **检索 I/O 耗时 (P50 / P95)**：串行无缓存 `4793 ms / 6961 ms` → `asyncio.gather` 并行冷缓存 **`3055 ms / 4251 ms`**（P95 降低 `38.9%`）→ **Redis 热缓存命中 `19 ms / 23 ms`**；
  - **流式首包与报告 TTFT**：SSE 首帧到达 P50 `7 ms`，报告节点流式首字延迟（TTFT）**P50 `0.32 s` / P95 `0.40 s`**；
  - **Token 消耗对比**：6 工具多轮原始 JSON ReAct 基线平均 `26,739` tokens/次 → 五节点快慢模型分层 + 证据摘要裁剪平均 **`10,697 ~ 12,659` tokens/次（降幅 `52.7% ~ 60.0%`）**。

---

## 当前已知局限与后续计划 (Known Limitations)

1. **景区实时预约余票**：高德基础 POI 接口不提供热门场馆（如故宫、南京博物院、苏州博物馆本馆）的实时分时余票状态，目前通过本地攻略库给出提前预约天数与放票时间提醒。
2. **城际交通数据来源**：车次/票价通过 12306 公开查询接口获取（非官方开放平台 API，存在限流与反爬风险），失败时自动降级本地时刻表与高德接驳估算；暂未接入民航实时票价。
3. **节假日住宿溢价**：预算分配默认参考城市日常周末舒适型酒店中位数，遇到五一、国庆等长假大幅溢价时，需用户在第二处 `interrupt()` 大纲编辑界面手动上调预算上限。
4. **运行环境边界**：在线更新 `.env` 的 `/api/v1/config/runtime` 接口仅限本地 `APP_ENV=development` 调试开启，生产部署请通过环境变量注入密钥并将 `APP_ENV` 设为 `production`。
5. **评测口径与稳定性**：50 条 Golden Set 参与过本轮迭代调优（非独立盲测集），线上未见问题的通过率会低于报告值；冷缓存并行检索 P95 受单次上游工具长尾/重试影响较大（`N=10` 样本量较小），热缓存更稳定；`full_agent` 端到端延迟明显高于单轮基线，本项目的取舍是以延迟换硬约束与可溯源。
