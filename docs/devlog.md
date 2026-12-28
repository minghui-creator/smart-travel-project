# 开发踩坑与调优记录 (Devlog)

本文档记录项目在本地联调与评测迭代过程中遇到的几个实际工程问题及处理方式。

---

## 1. 结构化输出节点 45 秒超时与 Qwen3 隐式 `<think>` 推理链问题

- **现象**：首次接入线上兼容接口跑 `plan` 与 `parallel_retrieve` 结构化 JSON 输出时，默认使用 `Qwen2.5-72B-Instruct` 连续触发 45s `ReadTimeout` 并进入 `openai._base_client` 重试；切换至 `Qwen3-32B` 后虽然不再排队超时，但单次 JSON 生成仍耗时 10s 以上且偶发输出截断。
- **原因**：
  1. 共享推理池中旧版 72B 模型冷启动排队明显；
  2. `Qwen3` 系列属于混合推理模型，默认开启隐式 `<think>...</think>` 思考链，在仅需按 Schema 提取字段或对齐证据的节点上先消耗了上千个思考 Token，既拉长了首包时间又推高了 Token 账单。
- **解决**：
  - 将复杂合成/润色节点定为 `Qwen/Qwen3-32B`，将低复杂度提取/Query 改写/大纲初稿定为 `Qwen/Qwen3-8B`；
  - 在 `app/core/llm.py` 中针对 `qwen3` 模型自动注入 `extra_body={"enable_thinking": False}` 关闭隐式思考链，并在 JSON 解析前增加 `<think>.*?</think>` 兜底清洗；
  - **长 JSON 代理连接静默超时修复**：实测消融基线单次输出两千余 Token 的完整 JSON 时，非流式请求（`ainvoke`）在模型解码期间 TCP 连接长时间无字节返回，经过本地代理（`httpcore._async.http_proxy`）时易触发 `ReadTimeout`。将 `generate_structured` 与独立裁判调用统一改为 `astream` 流式分块拼接（开启 `stream_usage=True` 保留精确 Token 统计），让底层连接持续有字节流动，彻底消除了长结构化输出超时。

---

## 2. LangGraph `interrupt()` 挂起时机导致侧边栏标题显示“待定”

- **现象**：前端输入 `周末杭州两天、别太赶、预算 1000` 后，`clarify` 节点正常弹出追问卡片，但左侧会话列表标题却显示为 `待定 2日出行规划`。
- **原因**：LangGraph 节点内部执行到 `interrupt(payload)` 时会直接抛出内部 `GraphInterrupt` 异常并持久化断点，**此时函数尚未执行到末尾的 `return {"user_constraints": ...}`**，因此 `state.values["user_constraints"]` 仍为空字典。同时，当后续通过 `Command(resume=...)` 恢复时，LangGraph 会**从该节点函数的第一行重新执行**，直到再次走到 `interrupt()` 处直接返回用户的恢复输入。
- **解决**：
  1. 在 `app/services/trip_service.py` 保存会话摘要时，若当前处于挂起中断态，优先从挂起任务 `interrupt.value["extracted_so_far"]` 中提取已识别出的目的地与预算；
  2. 在 `clarify` 和 `plan` 节点对 `interrupt()` 之前的 LLM 结构化抽取结果按输入摘要写入缓存（`cache_manager`），避免用户点确认恢复重入节点时重复调用一次大模型。

---

## 3. 溯源校验器去词缀导致的误报（“苏州博物馆本馆”被误判为编造景点）

- **现象**：首轮跑 50 条评测集时，杭州、南京样本全部通过，但苏州、上海等包含“XX博物馆本馆/东馆”的样本被 `grounding_validator.py` 标记为 `UNGROUNDED_POI`（未核实/疑似编造景点）。
- **原因**：初版 `_normalize_entity()` 为了兼容简称，用正则移除了 `"博物馆|博物院|风景区|公园"` 等词缀，导致 `"苏州博物馆本馆"` 被归一化为 `"苏州本馆"`；但后续比对时却拿归一化后的 `"苏州本馆"` 去和未归一化的证据原标题 `"苏州博物馆本馆"` 做子串匹配（`"苏州本馆" in "苏州博物馆本馆"` 为 `False`）。
- **解决**：在 `app/validators/grounding_validator.py` 中先做原名精确比对，再对**行程景点名**与**证据标题/语料文本**做双侧对称归一化比对，修复了中间词缀剥离导致的子串断裂误判。

---

## 4. Windows 下 `psycopg3` 异步连接池与 `ProactorEventLoop` 冲突

- **现象**：在 Windows 本地直接启动 `uvicorn` 连接 Docker 中的 PostgreSQL（`AsyncPostgresSaver` 与 `pgvector` 连接池）时，报错 `Psycopg cannot use the 'ProactorEventLoop' to run in async mode`。
- **原因**：Python 3.8+ 在 Windows 上默认使用 `WindowsProactorEventLoopPolicy`，而 `psycopg`（v3）异步模式底层依赖 `select`/socket 可读事件通知，不支持 Proactor 循环。
- **解决**：在 `app/__init__.py` 入口处增加平台判断 `if sys.platform == "win32": asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())`，确保本地 Windows 进程与 Linux 容器环境行为一致。

---

## 5. 高德个人 Key 并发限流、本机 Redis 端口占用与 Nginx SSE 缓冲

- **高德 QPS 限制**：高德开放平台个人 Web 服务 Key 配额为 3 QPS，而 `parallel_retrieve` 节点会用 `asyncio.gather` 同时发起多天 POI 搜索、天气和相邻景点路径规划，极易触发 `CUQPS_HAS_EXCEEDED_THE_LIMIT`。在 `app/mcp_server/resilience.py` 中增加了异步滑动间隔限流器 `AsyncRateLimiter` + Redis 缓存，平滑并发请求峰值。
- **本机 6379 端口冲突**：Windows 若已安装后台 `redis-server` 服务并绑定 `127.0.0.1:6379`，执行 `docker compose up` 时需注意宿主机端口占用情况（可直接复用本机 6379 实例或停止冲突服务后启动容器）。
- **SSE 流式卡顿**：通过 Nginx 反代 `/api/` 时，默认响应缓冲会积攒多段 `event: report.delta` 才刷出，导致前端打字机效果变成整段卡顿弹出；需在 `nginx.conf` 中显式配置 `proxy_buffering off; proxy_cache off;`。
