# Bank Intelligent Customer Service · 展示版

[![CI](https://github.com/renwuyou666888-png/bank-intelligent-customer-service-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/renwuyou666888-png/bank-intelligent-customer-service-agent/actions/workflows/ci.yml)

一个可本地运行的**演示级企业金融智能客服 Agent**：**规则护栏 + LLM Function Calling** 两层决策、混合检索 + 可选 Cross-Encoder Rerank、带引用与逐句输出校验的 SSE 流式回答、服务端会话与身份边界、MCP Server。

> **重要声明**
> 本项目是独立开发的合成演示项目，参考公开可见的企业金融业务场景，与任何银行**没有隶属、授权或合作关系**。
> 所有企业、客户、报价、贷款和文档均为虚构，不代表真实价格、产品条款、授信决定、投资建议或交易服务。

## 这个仓库里有什么

| 文件 | 说明 |
|---|---|
| **`核心代码展示.py`** | **在线浏览入口**：单文件核心代码导览（约 1300 行，语法校验通过），按 8 个章节集中展示规则护栏、Tool Calling 循环、混合检索与重排、引用/输出校验、SSE 逐句校验流式、身份与会话边界、工具层正确性，每段标注在完整工程中的真实文件位置 |
| **`展示版.zip`** | 完整可运行工程：`app/`、`web/`、`scripts/`、`tests/`（134 项）、`reports/`（评测报告 + 9 张界面截图）、`docs/`、`mcp_server.py`、`Dockerfile`、CI 工作流等（不含 `.env`、模型权重、向量索引等本地产物，按下方步骤一键生成） |

> 面试官建议先看 [`核心代码展示.py`](核心代码展示.py) 第 1 → 2 → 4 → 5 → 6 节；需要运行或看全量测试/评测报告请解压 `展示版.zip`。

## 核心技术与对应实现

| 能力 | 实现要点 | 代码位置（展示版.zip 内） |
|---|---|---|
| 规则护栏（Layer 1） | 提示词注入归一化检测（全角/空格）；"执行意图 + 业务动作"结构化高风险规则；规避监管/承诺收益/越权窥探/投诉诈骗；咨询句式豁免误伤 | `app/agent/router.py` |
| LLM Function Calling（Layer 2） | DeepSeek `deepseek-flash`（关闭思考模式）OpenAI 兼容 `tools`；4 个工具、≤3 轮、Pydantic 校验（`extra="forbid"`）、失败回传重试 1 次后追问；`user_id`/`trace_id` 服务端注入、不在 Schema 中；多轮追问；无 Key/超时自动回退规则路由 | `app/agent/tool_agent.py`、`app/core/providers/deepseek.py` |
| 混合检索 | BGE-small-zh（FastEmbed ONNX，512 维）+ Chroma + 自实现 BM25（jieba 术语整词）；Top-30 加权 RRF（**0.5 : 0.5**，调参集扫描选定） | `app/rag/retriever.py`、`app/rag/bm25.py` |
| Rerank + 拒答阈值 | `BAAI/bge-reranker-base` 重排 RRF Top-20 → Top-5（环境变量开关，默认关闭，缺失时 warning 跳过）；阈值用重排分数 / 向量距离（不用 RRF 分数），调参集选定、测试集报告 | `app/rag/reranker.py`、`app/rag/retriever.py` |
| 可信回答 | 逐句引用校验、数字/百分比证据溯源、未否定的承诺性表述拦截；模型拒答保留并建议转人工；不通过自动降级（抽取式/安全模板），日志 + Trace + 页面三处可见 | `app/agent/generator.py`、`app/agent/tool_agent.py` |
| 真 SSE 流式 | `text/event-stream`，事件 `meta/tool/delta/replace/error/done`；DeepSeek `stream=true`；**按句缓冲先校验再下发**，违规停止上游并发 `replace`；Trace 记录首字耗时；客户端断开停止上游 | `app/agent/streaming.py`、`app/agent/tool_agent.py`、`app/api/chat.py` |
| 身份与会话边界 | `/api/login` 服务端签发 token（运营/合规角色需演示口令）；请求体只有 `message + session_id`，伪造 `user_id/context` 无效；服务端 `SessionStore`；`trace_id` 32 位 hex + 归属校验 | `app/core/auth.py`、`app/core/session.py`、`app/api/auth.py`、`app/api/chat.py` |
| 工具层正确性 | 报价相对时间 TTL（永不过期）+ 期限过滤 + 反向货币对提示不换算；贷款按客户范围鉴权 + 金额脱敏；工单 SQLite `UNIQUE(trace_id)` 幂等（50 线程并发不丢不重） | `app/tools/fx.py`、`loan.py`、`handoff.py` |
| MCP Server | MCP Python SDK 2.x（`from mcp.server import MCPServer`）stdio 暴露 3 个只读工具，复用 `app/rag` 与 `app/tools`，`MCP_USER_ID` 鉴权 | `mcp_server.py` |
| 可观测性与工程化 | 每请求 Trace（改写/路由/每轮模型/tool 调用/检索/生成/首字耗时/tokens/降级原因）；134 项 pytest 不访问外网；ruff + GitHub Actions CI；Dockerfile + docker-compose | `app/agent/orchestrator.py`、`tests/`、`.github/workflows/ci.yml` |

## 架构

```mermaid
flowchart LR
    UI["Web UI / API<br/>Bearer token + session_id"] --> API["FastAPI<br/>/api/login · /api/chat · /api/chat/stream (SSE)"]
    API --> AUTH["Demo Auth<br/>server-issued token"]
    API --> SESS["SessionStore<br/>history + context"]
    API --> ORCH["Orchestrator"]
    ORCH --> ROUTER["Rule Router (Layer 1)<br/>注入 / 高风险 / 意图 / 实体"]
    ROUTER -->|prompt_injection / high_risk| GUARD["确定性拦截 · 不调用模型<br/>生成转人工工单"]
    ROUTER -->|knowledge_qa / tool_query| AGENT["Tool Agent (Layer 2)<br/>DeepSeek Function Calling ≤3 轮"]
    AGENT --> T1["search_knowledge"]
    AGENT --> T2["search_fx_quote"]
    AGENT --> T3["query_loan_application"]
    AGENT --> T4["create_handoff"]
    T1 --> RAG["HybridRetriever<br/>BGE 向量 + BM25 + RRF 0.5:0.5<br/>可选 bge-reranker-base · 拒答阈值"]
    AGENT --> OUT["输出校验<br/>引用编号 · 数字溯源 · 承诺性表述"]
    ORCH --> TRACE["Trace<br/>steps · tokens · first_token_ms"]
    AGENT -. 无 Key / 超时 / 报错 .-> ROUTER
    ROUTER --> EXTRACT["规则路由 / 抽取式兜底"]
    MCP["mcp_server.py · MCP SDK 2.x"] --> T1
    MCP --> T2
    MCP --> T3
```

## 评测结果

全部由 `展示版.zip` 中脚本实测生成，报告位于 `reports/`，汇总见 `docs/evaluation.md`。

| 评测 | 结果 |
|---|---|
| 规则路由（120 条用例，8 类意图） | **120 / 120（100%）**；高风险召回 100%，知识类无误拦 |
| 规则路由 vs 模型零样本（120 条） | 规则 100%（0.1 ms，0 token）/ 模型 99.2%（约 1.1 s，约 178 token/条） |
| 模型工具选择（50 条知识 + 工具查询） | **50 / 50（100%）** |
| 检索（黄金集 106 条 = 84 可答 + 22 无答案；测试集 34 可答） | 向量 Recall@5 94.1% / MRR 90.3%；BM25 100% / 94.9%；RRF 0.5:0.5 100% / 95.6% |
| Rerank（bge-reranker-base，测试集） | RRF 100% / MRR 95.6%（23 ms）→ 重排 **100% / MRR 100%**（约 6.5 s） |
| 拒答阈值（调参集选定 → 测试集报告） | 向量距离 0.3522：无答案拒答 88.9% / 误拒 17.6%；重排分数 0.6974：**无答案拒答 100% / 误拒 5.9%** |
| 端到端演示用例（10 条） | **10 / 10**（离线确定性；DeepSeek 在线路径同样验证 10 / 10） |
| 自动化测试 | `python -m pytest -q` → **134 passed**（不访问外网）；ruff 通过 |

数据规模：10 客户、5 演示用户、8 FX 产品、50 条 FX 报价、10 贷款产品、20 条贷款申请；42 篇知识文档 + 60 条 FAQ → 198 个 chunk。

## 运行 展示版

```powershell
# 1. 解压 展示版.zip 后进入目录
cd 展示版
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -e ".[dev,mcp]"

# 2. 生成合成数据、知识切片与本地索引（无需 API Key）
python scripts\seed_mock_data.py
python scripts\make_knowledge_docs.py
python scripts\build_knowledge.py
python scripts\download_model.py     # 约 95MB 的 BGE-small-zh 模型
python scripts\build_index.py

# 3. 启动（或直接双击 start_demo.bat）
uvicorn app.main:app --reload
```

打开 <http://127.0.0.1:8000/>，在登录弹窗选择 `USR-0001` 登录即可对话（`USR-0004` / `USR-0005` 需在 `.env` 配置演示口令）。

- **启用 DeepSeek**：复制 `.env.example` 为 `.env`，设置 `USE_LLM=true` 与 `DEEPSEEK_API_KEY`，运行 `python scripts\check_llm.py` 验证（不打印 Key）。
- **可选 Rerank**：`python scripts\download_reranker.py`（约 1.1GB，分片并行下载 + SHA256 校验），再设置 `RERANK_ENABLED=true`。
- **MCP**：`python mcp_server.py`（stdio），客户端配置示例与鉴权说明见 `docs/` 与 `README.zh-CN.md`。
- **Docker**：`docker compose up --build`（构建时自动生成数据与索引）。
- **评测复现**：`eval_router.py` / `eval_retrieval.py` / `eval_agent.py` / `run_demo_cases.py` / `build_eval_docs.py`（详见包内 `README.zh-CN.md`）。

## 已知局限

- 演示级系统：无统一身份认证/SSO、RBAC 管理后台、限流、审计留存与监控告警；演示口令来自环境变量。
- token 与会话为进程内内存实现（接口可替换为 Redis），重启后失效。
- 所有业务数据与知识文档均为合成数据；生成质量依赖外部 DeepSeek API，不可用时降级为抽取式回答。
- Rerank 模型约 1.1GB 且默认关闭；Docker 构建需联网下载约 95MB embedding 模型。
- 评测集由人工编写/确认，适合演示与回归，不代表生产评测标准。

## 许可证

代码使用 MIT 许可证。仓库中的所有数据和文档均为合成资料，仅用于演示。
