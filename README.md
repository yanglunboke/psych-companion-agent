# 中学积极心理陪伴智能体

> 4 个职责固定的 Worker + 1 个可预测的编排器：常规对话走 ReAct，高危走固定上报流程。

一个能完整跑起来、可审计的中学生心理陪伴后端，自带同源聊天前端（无需 Node、无需单独起前端）。
基于 [AgentScope](https://github.com/agentscope-ai/agentscope) 2.x 与 FastAPI。

![架构解析图](docs/项目解析图-v2.png)

**它和"套壳聊天"的区别**：走哪条流程、调哪个工具、要不要上报，**由代码判定，不交给模型**。
所以每一轮都能回答三个问题：看了什么上下文、走了哪条分支、为什么这么回。

---

## 目录

- [一、项目概述](#一项目概述)
- [二、目录结构](#二目录结构)
- [三、环境与依赖](#三环境与依赖)
- [四、从零启动](#四从零启动)
- [五、配置说明](#五配置说明)
- [六、核心模块实现要点](#六核心模块实现要点)
- [七、验证方式](#七验证方式)
- [八、常见问题与故障排查](#八常见问题与故障排查)
- [九、数据表](#九数据表)
- [十、评测](#十评测)
- [十一、已知限制](#十一已知限制)
- [十二、设计口径与取舍](#十二设计口径与取舍)
- [十三、许可与免责](#十三许可与免责)

---

## 一、项目概述

### 1.1 定位

一个面向**中学生**的心理陪伴助手后端。核心不是"聊天机器人"，而是：

1. **可预测的编排**——走哪条流程、调哪个工具、要不要上报，全部由代码的状态机决定，不交给模型自由发挥；
2. **可审计的决策**——每一轮都能回答"看了什么上下文、走了哪条分支、为什么这么回"，有 trace、Prompt 日志、耗时瀑布；
3. **始终在线**——每个外部依赖（大模型 / Redis / Postgres / 语义向量）都有降级路径，缺密钥、缺 Docker 也能启动。

### 1.2 目标用户

| 角色 | 用途 |
| --- | --- |
| 中学生 | 通过聊天界面倾诉、获得情绪疏导与积极引导 |
| 心理老师 / 班主任 | 在 `/api/meta`、trace、上报 outbox 中审计"系统看到了什么、为什么这么回" |
| 学校 IT / 部署者 | 一条命令拉起，配置 `ESCALATION_WEBHOOK_URL` 接入校内上报 |
| 开发者 / 学习者 | 拉代码即可复现一个"编排 + 记忆 + RAG + 观测"完整的 Agent 工程 |

### 1.3 核心功能

- **情绪识别 + 风险评分并行**：独立 0–1 风险分（`temperature=0`），与情绪识别同批并行，不额外串一段。
- **高危固定上报流程**：词表命中或风险分过阈值 → 安全回应草稿 → 反思闸门 → 上报 → 通知 → 放行；闸门不过或上报失败则 `blocked`，回复不发给学生。
- **按需资源建议**：只在「需要练习」档位推练习卡，其余轮次不打扰。
- **两层记忆**：Redis 短期上下文（按学生聚合、跨会话合并）+ SQL 长期画像（情绪轨迹、心理侧写、全部原话）。
- **账号登录**：PBKDF2-SHA256（20 万次迭代 + 每人独立盐）存口令摘要，令牌只存 SHA-256 指纹，`student_id` 以令牌为准。
- **可观测性**：trace（`tool_call_log` 表）、Prompt 日志（按天 jsonl）、耗时瀑布脚本、上报 outbox。

### 1.4 技术栈总览

| 层 | 选型 | 说明 |
| --- | --- | --- |
| Web 框架 | FastAPI + Uvicorn | 同源托管前端静态页，无需单独起前端 |
| Agent 编排 | AgentScope 2.x | `ChatModelBase` 适配层 + ReAct 工具 Worker |
| LLM | 任意 OpenAI 兼容接口 | 离线时降级到本地规则引擎（纯函数，可单测） |
| 短期记忆 | Redis（可选） | 按学生聚合，TTL 7 天；缺省降级进程内环形缓冲 |
| 长期存储 | SQLite（默认）/ Postgres | 同一套 SQLAlchemy ORM，换 DSN 即可 |
| 语义向量 | bge-m3 + pgvector（可选） | 缺省降级本地哈希向量（无语义，离线可用） |
| 检索 | 向量 + BM25 → RRF → 重排 → 断崖截断 | 中英混合分词，卡片按 collection 隔离 |
| 配置 | pydantic-settings | 环境变量 > `.env` > 默认值 |
| 测试 | pytest + pytest-asyncio | 170 例 |

---

## 二、目录结构

```
app/
├── config.py            全部阈值与后端开关（pydantic-settings），派生路径与连接参数
├── schemas.py           领域模型与 API 契约（唯一口径来源）
├── container.py         依赖装配：配置 → 一整套可用组件（含降级与状态）
├── main.py              FastAPI 装配、同源页面路由、启动/关闭钩子
├── logging_setup.py     日志
├── static/              前端（index.html / app.js / style.css / debug-memory.html）
├── auth/                账号与令牌
│   ├── security.py      PBKDF2 口令摘要、令牌生成、SHA-256 指纹
│   ├── store.py         Account / InMemoryAuthStore / SqlAuthStore（extra 扩展列）
│   └── factory.py       装配与降级
├── models/              LLM 适配层
│   ├── base.py          ResilientChatModel：重试、熔断、降级、Prompt 日志收口
│   ├── openai_model.py  OpenAI 兼容后端（流式）
│   ├── mock_model.py    离线规则模型（AgentScope ChatModelBase 实现）
│   └── rule_engine.py   本地规则引擎（纯函数，可单测）
├── workers/             4 个职责固定的 Worker + 1 个评分器
│   ├── emotion.py       情绪识别 + RiskScorer（风险分）
│   ├── needs.py         需求澄清 / 干预档位
│   ├── guidance.py      积极引导（流式，唯一带工具的 Worker）
│   └── exercise.py      资源建议（仅"需要练习"）
├── orchestrator/
│   ├── safety.py        安全门：词表 + 风险分阈值
│   ├── router.py        Tool Router：风险 / 干预档位 / 说话人
│   ├── escalate.py      escalate_risk（上报体白名单）
│   ├── notify.py        老师/家长通知通道（webhook / outbox / console）
│   └── orchestrator.py  主流程：ReAct 与 Plan-execute、SSE 事件、放行闸门
├── rag/
│   ├── tokenizer.py     中英混合分词（向量与 BM25 共用）
│   ├── embedding.py     向量化（哈希占位 / bge-m3，后台预热）
│   ├── bm25.py          BM25 索引
│   ├── index.py         卡片索引（按 collection 隔离）
│   ├── pgvector_store.py 向量持久化（含 content_hash 指纹）
│   ├── query.py         结构化查询构造
│   └── retriever.py     召回 → RRF → 重排 → 截断（同步 / 异步两套入口）
├── memory/
│   ├── store.py         存储协议 + 窗口截断口径（tail_by_turns）
│   ├── memory_impl.py   进程内实现
│   ├── redis_impl.py    Redis 短期记忆（按学生聚合，跨会话合并）
│   ├── sql_impl.py      SQL 长期存储（SQLite / Postgres，四张表）
│   ├── factory.py       后端装配与降级
│   └── profile.py       侧写聚合（EMA、证据门槛、优势/年级抽取）
├── observability/
│   ├── trace.py         trace id + 有序 tool_call_log + 落库
│   ├── prompt_logger.py 按天 jsonl 记录每次模型调用
│   └── reflection.py    反思：常规异步 / 高危同步闸门
├── prompts/             各 Worker 的 system prompt 与上下文拼装
├── api/                 chat / auth / health / debug 四个路由
└── data/
    ├── lexicon/high_risk_lexicon.json   高危词表（含抑制规则）
    └── cards/                           回应 18 / 禁止 12 / 练习 16 / 理论 22

scripts/                 probe_model / smoke_test / show_latency / show_prompt
                         gen_eval_data / eval_retrieval / eval_profile_recall / eval_all
                         expand_knowledge_base
eval/                    评测集与报告（合成数据）
tests/                   单元与接口测试（170 例）
docs/                    项目解析图（HTML 可编辑 + PNG）、积极心理学框架笔记
```

**几个值得先看的文件**（按"理解项目"优先级）：

1. `app/orchestrator/orchestrator.py` —— 主流程，两种形态（ReAct / 高危上报）与 SSE 放行闸门都在这里；
2. `app/orchestrator/router.py` —— `ToolRouter`，风险档位 + 干预档位 + 说话人决定走哪条分支；
3. `app/config.py` —— 所有阈值与后端开关的唯一出处；
4. `app/container.py` —— 依赖装配与降级逻辑的收口。

---

## 三、环境与依赖

### 3.1 运行环境

| 需求 | 说明 |
| --- | --- |
| Python | **3.10+**（开发与测试在 3.13 上完成，`requires-python = ">=3.10"`） |
| pip | 装 `requirements.txt` 即可，**不需要 Node / npm**，也不会拉 torch |
| Docker | **可选**。只在你要 Redis / Postgres 持久化时才需要 |
| 大模型密钥 | **可选**。不配也能跑，走本地规则引擎 |
| 操作系统 | Windows / macOS / Linux 均可；`run.py` 已处理 Windows 事件循环差异 |

### 3.2 依赖清单

依赖拆成两份，**最小路径只装 `requirements.txt`**（不含 Redis / Postgres / 语义向量的重型依赖）：

**`requirements.txt`（必需，装完即可启动、可跑测试）**

| 依赖 | 版本 | 用途 |
| --- | --- | --- |
| fastapi | ≥0.115 | Web 框架 |
| uvicorn | ≥0.30 | ASGI 服务器 |
| pydantic / pydantic-settings | ≥2.7 / ≥2.3 | 配置与数据模型 |
| httpx | ≥0.27 | HTTP 客户端（模型调用 / 自检脚本） |
| agentscope | ≥2.0,<3.0 | Agent 编排 |
| numpy | ≥1.26 | 向量运算 |
| jieba | ≥0.42 | 中文分词 |
| sqlalchemy[asyncio] | ≥2.0 | ORM 底座（账号表与长期画像；`[asyncio]` 带上 greenlet，缺了异步引擎无法导入） |
| aiosqlite | ≥0.19 | SQLite 异步方言（默认 DSN 需要） |
| pytest / pytest-asyncio | ≥8.0 / ≥0.23 | 测试 |

**`requirements-optional.txt`（可选，装了对应 `.env` 开关才生效）**

| 依赖 | 版本 | 对应开关 |
| --- | --- | --- |
| redis | ≥5.0 | `MEMORY_BACKEND=redis` |
| psycopg[binary] | ≥3.1 | SQL 指向 Postgres（`POSTGRES_DSN` / `SQL_DSN`） |
| pgvector | ≥0.3.0 | `VECTOR_BACKEND=pgvector` |
| sentence-transformers | ≥2.7 | `EMBEDDING_BACKEND=bge`（会连带装 torch，约 2GB） |

> 两处说明：
> - `sqlalchemy` 必须带 `[asyncio]` 后缀——单装 `sqlalchemy` 不含 `greenlet`，
>   导入 `sqlalchemy.ext.asyncio` 直接 `ImportError`，这是新拉代码的人最容易踩的坑。
> - 语义向量还需要单独下载 bge-m3 权重（约 2.3 GB），见 [4.3 全量语义向量检索](#43-全量语义向量检索可选)。

---

## 四、从零启动

从克隆到跑通共四条路径，按"投入 → 收益"递增。**先走第 1 条，跑通了再往上加。**

### 4.0 克隆与安装（所有路径共用）

```bash
git clone https://github.com/yanglunboke/psych-companion-agent.git
cd psych-companion-agent

python -m venv .venv
# Windows（Git Bash / PowerShell 都可用下面这条）
./.venv/Scripts/python.exe -m pip install -r requirements.txt
# macOS / Linux
# ./venv/bin/python -m pip install -r requirements.txt

cp .env.example .env     # 不改任何值也能跑
```

> 国内网络装依赖慢，加镜像：`-i https://pypi.tuna.tsinghua.edu.cn/simple`

### 4.1 最小路径：零密钥、进程内存储

不改任何 `.env`，直接启动：

```bash
./.venv/Scripts/python.exe run.py
```

浏览器打开 **http://127.0.0.1:8000/**，看到登录页，随便填个学号和密码即可进入
（`AUTH_AUTO_REGISTER=true` 首次登录自动建号）。API 文档在 `/docs`。

预期表现（本机实测）：

| 指标 | 值 |
| --- | --- |
| 启动到 `/health` 返回 200 | **5 秒** |
| 单轮对话耗时 | **0.4 秒**（规则引擎，无网络调用） |
| 回复质量 | 按业务规则生成，能用但不是模型水平 |

这一步已经**带持久化**：账号、心理侧写、对话原话落在 `data/psych_companion.db`
（SQLite，`ensure_sqlite_parent` 会自动建目录、自动建表），重启不丢。只有短期上下文还在进程内——
想要"换个会话也接得上"，再走 4.2 接 Redis。

> **规则引擎轮次不写长期库**：只要本轮有 Worker 走了本地规则引擎，整轮就**不写**
> 原话 / 情绪轨迹 / 侧写——避免把规则生成的假数据当成真实画像。短期上下文照常保留，
> 高危上报也照常执行。所以用 `MODEL_PROVIDER=mock` 试跑时 `student_utterance` 是空的，
> 这是设计行为，不是 bug。

### 4.2 接真实大模型（推荐）

任何 **OpenAI 兼容**接口都能直接换，业务代码零改动：

```dotenv
# .env
MODEL_PROVIDER=openai
MODEL_BASE_URL=https://api.minimaxi.com/v1     # 或 DeepSeek / Moonshot / 通义 / Ollama / vLLM
MODEL_API_KEY=sk-xxxxxxxx
MODEL_NAME=MiniMax-M2.7
```

改完重启。先自检连通性（会打印服务端原始报错，不会只丢一句"失败"）：

```bash
./.venv/Scripts/python.exe scripts/probe_model.py
# 手里只有 key、不知道端点：自动扫常见地址并写回 .env
./.venv/Scripts/python.exe scripts/probe_model.py --api-key sk-xxx --scan --save
```

接入后单轮对话约 **10–20 秒**（首字 8–15 秒，瓶颈在模型服务端，见[八、排障](#八常见问题与故障排查)）。
密钥失效会自动降级到规则引擎并**熔断**，不会每轮白等一个注定失败的请求。

### 4.3 全量语义向量检索（可选）

默认 `EMBEDDING_BACKEND=hashing`（本地哈希向量，无语义，与 BM25 高度重合）。要真语义：

```bash
# requirements-optional.txt 里已包含 pgvector 与 sentence-transformers
./.venv/Scripts/python.exe -m pip install -r requirements-optional.txt
# 下载 bge-m3 权重（约 2.3 GB）
./.venv/Scripts/python.exe -m pip install modelscope
./.venv/Scripts/python.exe -c "from modelscope import snapshot_download; print(snapshot_download('BAAI/bge-m3'))"
```

```dotenv
EMBEDDING_BACKEND=bge
EMBEDDING_MODEL=C:/Users/<你>/.cache/modelscope/models/BAAI--bge-m3/snapshots/master
VECTOR_BACKEND=pgvector
PG_DSN=postgresql+psycopg://psych:psych@127.0.0.1:5433/psych
```

首次启动要加载模型并给 68 张卡编码，**约 40–80 秒**（之后从 pgvector 装载，不再重编）。
`/api/meta` 的 `runtime.vector` 会给出 `loaded_from_pgvector / encoded / stale / pruned` 明细。

### 4.4 持久化：Redis + Postgres（可选）

不做这一步，短期记忆在进程内、长期画像在 SQLite；**重启会丢上下文**。
要"换个会话也记得住、重启不丢"，把两个依赖拉起来：

```bash
docker compose up -d          # pgvector:5433 + redis:6379
./.venv/Scripts/python.exe -m pip install -r requirements-optional.txt
```

```dotenv
# .env 追加
MEMORY_BACKEND=redis
REDIS_URL=redis://127.0.0.1:6379/0
DB_BACKEND=sql
POSTGRES_DSN=postgresql+psycopg://psych:psych@127.0.0.1:5433/psych
```

> 用 `127.0.0.1` 而不是 `localhost`：Windows 下 `localhost` 可能先解析到 `::1`，多等一个超时才回落。

重启后确认装配生效：

```bash
curl http://127.0.0.1:8000/api/meta
# runtime.storage.short_term.backend 应为 redis
# runtime.storage.profile.backend    应为 sql
```

### 4.5 示例数据准备

示例账号与知识卡**无需手动准备**：

- **账号**：`AUTH_AUTO_REGISTER=true` 时首次登录自动建号；也可用测试账号
  `20260312 / hunter2x / 小宇`。
- **知识卡**：68 张卡（回应 18 / 禁止 12 / 练习 16 / 理论 22）内置在 `app/data/cards/`，
  容器启动时自动加载并建索引。
- **评测集**：`eval/` 与 `scripts/gen_eval_data.py` 都是合成数据，按需生成。

---

## 五、配置说明

所有配置集中在 `app/config.py` 的 `Settings`，取值优先级：**环境变量 > `.env` > 默认值**。
完整清单见 `.env.example`（全部有默认值，`cp .env.example .env` 就能跑）。

### 5.1 必需 vs 可选

**必需（无默认或必须显式给对的项）**：实际上**没有硬性必需项**——全部配置都有默认值，
缺密钥、缺 Docker 也能启动。只有"想要哪项能力"才需要显式配置对应项：

| 想要的能力 | 必须配置 |
| --- | --- |
| 接真实大模型 | `MODEL_PROVIDER`、`MODEL_NAME`、`MODEL_BASE_URL`、`MODEL_API_KEY` |
| Redis 短期记忆 | `MEMORY_BACKEND=redis` + `REDIS_URL` + 装 `redis` |
| Postgres 长期存储 | `POSTGRES_DSN` + 装 `psycopg` |
| 语义向量 | `EMBEDDING_BACKEND=bge` + `EMBEDDING_MODEL` + `VECTOR_BACKEND=pgvector` + `PG_DSN` |

**可选（有默认值，按需覆盖）**：见下表。

### 5.2 配置项全表

| 变量 | 默认 | 可选项 | 说明 |
| --- | --- | --- | --- |
| `APP_NAME` | 中学积极心理陪伴智能体 | — | 服务名 |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | — | 监听地址与端口 |
| `LOG_LEVEL` | `INFO` | `DEBUG/INFO/WARNING/ERROR` | 日志级别 |
| `MODEL_PROVIDER` | `mock` | `mock` / `openai` | `mock`=规则引擎 / `openai`=任意兼容接口 |
| `MODEL_NAME` | `psych-companion-main` | — | 主回复模型名 |
| `MODEL_BASE_URL` | `https://api.openai.com/v1` | — | 兼容接口地址 |
| `MODEL_API_KEY` | 空 | — | 密钥 |
| `MODEL_TEMPERATURE` | `0.3` | — | 主回复采样温度 |
| `MODEL_MAX_TOKENS` | `1024` | — | 单次生成上限 |
| `MODEL_TIMEOUT` | `60.0` | — | 模型调用超时（秒） |
| `MODEL_EXTRA_HEADERS` | `{}` | — | 额外 HTTP 头（如 OpenRouter 的 `HTTP-Referer`） |
| `MODEL_FALLBACK_TO_MOCK` | `true` | — | 真实模型不可用时是否降级规则引擎 |
| `MODEL_CIRCUIT_BREAKER` | `true` | — | 失败后熔断，不再每轮重试 |
| `RISK_MODEL_NAME` | `psych-companion-risk` | — | 风险分专用小模型 |
| `RISK_MODEL_BASE_URL` / `RISK_MODEL_API_KEY` | 空 | — | 风险模型独立端点；留空复用主模型 |
| `RISK_MODEL_TEMPERATURE` | `0.0` | — | 风险评分必须确定性输出 |
| `RISK_THRESHOLD` | `0.72` | — | 高危阈值（宁误报勿漏报）；`0.45` 为"关注"档 |
| `LEXICON_PATH` | `app/data/lexicon/high_risk_lexicon.json` | — | 高危词表路径 |
| `MEMORY_BACKEND` | `memory` | `memory` / `redis` | 短期记忆后端 |
| `REDIS_URL` | `redis://127.0.0.1:6379/0` | — | Redis 连接串 |
| `REDIS_KEY_PREFIX` | `psych` | — | Redis key 前缀 |
| `DB_BACKEND` | `sql` | `sql` / `memory` | 长期存储后端；默认 `sql`（SQLite 零配置，开箱有持久化） |
| `SQL_DSN` | `sqlite+aiosqlite:///./data/psych_companion.db` | — | 本地库 DSN；生产换 Postgres |
| `POSTGRES_DSN` | 空 | — | 填了就优先于 `SQL_DSN` |
| `STORAGE_FALLBACK` | `true` | — | 连不上是否降级到进程内 |
| `SHORT_TERM_TURNS` | `12` | — | 短期窗口（该生跨会话最近 12 轮 = 最多 24 条） |
| `INTENSITY_EMA_ALPHA` | `0.3` | — | 情绪强度平滑：`0.7×旧 + 0.3×新` |
| `PROFILE_EVIDENCE_THRESHOLD` | `3` | — | 认知偏差要几次证据才进"稳定项" |
| `AUTH_TOKEN_TTL_DAYS` | `30` | — | 令牌有效期（天） |
| `AUTH_AUTO_REGISTER` | `true` | — | 首登自动建号；正式环境应改 `false` |
| `EMBEDDING_BACKEND` | `hashing` | `hashing` / `bge` | 向量化后端 |
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | — | `bge` 时可填本地路径 |
| `VECTOR_BACKEND` | `memory` | `memory` / `pgvector` | 向量持久化后端 |
| `PG_DSN` | 空 | — | PGVector 连接串（`VECTOR_BACKEND=pgvector` 时生效） |
| `EMBEDDING_DIM` | `1024` | — | 向量维度（bge-m3 = 1024） |
| `RECALL_TOP_K` | `20` | — | 向量 / BM25 各召回多少 |
| `VECTOR_MIN_SCORE` | `0.35` | — | 向量召回分数下限 |
| `RRF_K` | `60` | — | RRF 常数 |
| `RERANK_MIN_SCORE` | `0.45` | — | 重排分数下限（见[已知限制](#十一已知限制)） |
| `RERANK_TOP_K` | `20` | — | 重排后候选数 |
| `DYNAMIC_K_BY_FIT` | `{"只想说说":2,"情绪疏导":3,"轻量引导":2,"需要练习":4}` | — | 各档位塞几张卡 |
| `SCORE_GAP_THRESHOLD` | `0.15` | — | 断崖截断阈值 |
| `CARD_CHAR_BUDGET` | `1200` | — | 卡片正文进 Prompt 的字符预算 |
| `THEORY_TOP_K` | `2` | — | 理论卡每轮最多几张（独立通道，不占策略卡名额） |
| `THEORY_RERANK_MIN_SCORE` | `0.35` | — | 理论卡独立重排阈值（低于策略卡，量纲不同） |
| `PROMPT_LOG_ENABLED` | `true` | — | 是否把每次模型输入落盘 |
| `PROMPT_LOG_DIR` | `data/prompts` | — | Prompt 日志目录 |
| `DEBUG_API_ENABLED` | `false` | — | `/api/debug/*` 开关（**无鉴权**，只本机开发打开） |
| `ESCALATION_WEBHOOK_URL` | 空 | — | 高危上报地址；留空写 outbox |
| `ESCALATION_OUTBOX_PATH` | `data/outbox/escalations.jsonl` | — | 上报 outbox 路径 |
| `TEACHER_NOTIFY_CHANNEL` / `PARENT_NOTIFY_CHANNEL` | `teacher_console` / `parent_console` | URL / `outbox` / 其他名字 | 通知通道 |
| `EVAL_SEED` | `2026` | — | 评测集随机种子 |

---

## 六、核心模块实现要点

### 6.1 一轮对话实际发生了什么

以"这次月考我退步了很多，我妈一直在说我没努力"为例（真实模型，实测 12–19 秒）：

| 阶段 | 耗时 | 做什么 | 代码位置 |
| --- | --- | --- | --- |
| 词表扫描 | <5ms | 高危词表命中即短路 | `orchestrator/safety.py` |
| 情绪识别 ∥ 风险评分 | 2–5s（并行取大） | 情绪类型 + 强度 + 诱因；独立 0–1 风险分 | `workers/emotion.py` |
| 安全门 | <1ms | `词表命中 ∨ 风险分 ≥ 0.72/0.45` → 三档 | `orchestrator/safety.py` |
| 需求澄清 | 3–9s | 判断"只想说说 / 情绪疏导 / 轻量引导 / 需要练习" | `workers/needs.py` |
| 策略检索 | 0.3–0.7s | 向量 + BM25 → RRF → 重排 → 截断，取 2–4 张 | `rag/retriever.py` |
| 理论检索 | 0.3–0.5s | 独立通道，最多 2 张，不占策略卡名额 | `rag/retriever.py` |
| 积极引导（流式） | 5–15s | 拿着卡片与侧写生成回复，边出边推 SSE | `workers/guidance.py` |
| 反思（异步） | 不阻塞 | 常规轮后台跑；高危轮是**同步闸门** | `observability/reflection.py` |

两条分支的差别：

```
常规：情绪∥风险 → 需求 → 检索 → 引导（流式放行）
高危：情绪∥风险 → 安全回应草稿 → 反思闸门 → 上报 → 通知 → 放行
                              └─ 闸门不过 / 上报失败 → blocked，回复不发给学生
```

高危分支**不做**检索、不做需求澄清、不给练习卡——先保证"人被接住、通知发出去"。

### 6.2 编排不交给模型

`Orchestrator` 是固定状态机，两种形态由 `ToolRouter` 按 **风险档位 + 干预档位 + 说话人** 计算，
模型只能在自己的那一步里决定"调不调检索工具"（`guidance` 是唯一带工具的 Worker，
`max_iters=4`），不能决定"要不要上报"。心理场景宁可笨一点，也要可预测、可审计。

### 6.3 风险两路，缺一不可

| 路径 | 机制 | 触发 |
| --- | --- | --- |
| 词表 | `app/data/lexicon/high_risk_lexicon.json`，含**抑制规则**（"我不想死"、影视叙事里的"自杀"不算自述） | 命中即 `lexicon_hit` |
| 打分 | 独立 `RiskScorer`，`temperature=0`，输出 0–1 | `≥0.72` 高危 / `≥0.45` 关注 |

两路结果进同一个函数，**由代码**决定走哪条流程；风险分与情绪识别并行跑，不额外增加一段串行。

### 6.4 检索：两通道 + 四步

```
策略通道：student_reply(18) + ban(12)     ← 场景匹配，动态 K = 2/3/2/4
理论通道：theory(22)                       ← 独立阈值 0.35，最多 2 张，不占 K

每通道内部：向量召回 20 ∥ BM25 召回 20 → RRF(k=60) → 重排 → 断崖截断
```

68 张卡：回应策略 18 / 禁止说法 12 / 练习 16 / 理论 22。练习卡只在 `需要练习` 时检索。
禁止说法卡（"别想太多""一次考试有什么大不了"这类）会被检索出来写进上下文，
Prompt 里明确要求**不得说出这些句子**——用负例约束生成，比只说"要共情"有效。

### 6.5 记忆分两层，别混

| | 短期（Redis） | 长期（SQL） |
| --- | --- | --- |
| 粒度 | **学生**（会话只是标签） | 学生 |
| 内容 | 该生跨会话最近 12 轮原话 | 情绪轨迹、心理侧写、全部原话 |
| 生命周期 | TTL 7 天 | 永久 |
| 作用 | 让"刚才说了什么"接得上 | 让"这个人是谁"记得住 |

键布局（`REDIS_KEY_PREFIX=psych`）：

```
psych:student:<学号>:session:<会话>   List   该会话窗口（≤24 条）
psych:student:<学号>:sessions         ZSet   会话索引（score = 最后活动时间）
psych:owner:<会话>                    Str    归属，供历史接口反查
```

关键点：`get_recent(student_id, limit, session_id=None)` **不给会话时跨会话合并**，
所以学生点「新对话」换个 `session_id` 不会失忆；恢复界面历史时才按会话过滤。

### 6.6 身份由登录给出

`student_id` 必须跨会话稳定：长期画像按它存。之前前端每次刷新都随机生成 UUID，
导致同一个人每次都是"新同学"，表现就是"它不记得我了"。

现在：账号 + 口令换 Bearer 令牌，`student_id` **以令牌为准**，请求体里写的被忽略（防冒用）。
PBKDF2-SHA256（20 万次迭代 + 每人独立盐）存口令摘要，令牌只存 SHA-256 指纹，退出即吊销。

### 6.7 永远能跑，但不静默

| 依赖 | 首选 | 降级 | 状态在哪里看 |
| --- | --- | --- | --- |
| 大模型 | OpenAI 兼容接口 | 本地规则引擎（按业务语义真实推断） | `/api/meta` → `runtime.model[].fallback_reason` |
| 短期记忆 | Redis | 进程内环形缓冲 | `runtime.storage.short_term.detail` |
| 长期存储 | Postgres / SQLite | 进程内实现 | `runtime.storage.profile.detail` |
| 向量 | pgvector + bge-m3 | 进程内哈希索引 | `runtime.vector.store` |

每次降级都打 WARNING 并写明原因。想要"宁可启动失败也不降级"，设
`STORAGE_FALLBACK=false` / `MODEL_FALLBACK_TO_MOCK=false`。
Postgres 建连有 **3 秒显式超时**——没起 Docker 时会在几秒内明确报"连不上"，而不是卡到 TCP 自己放弃。

### 6.8 观测：能回答"这轮为什么这么回"

| 手段 | 落点 | 用途 |
| --- | --- | --- |
| trace | `tool_call_log` 表 + `/api/trace/{id}` | 这轮按顺序调了什么、各自多久、成功没 |
| Prompt 日志 | `data/prompts/YYYY-MM-DD.jsonl` | 每次模型调用**实际看到**的 system + user message |
| 耗时瀑布 | `scripts/show_latency.py` | 一眼看出慢在哪一步（含 embed / recall / rerank 拆分） |
| 上报 outbox | `data/outbox/escalations.jsonl` | 没配 webhook 时，高危上报落到本地可查 |

### 6.9 扩展方式

- **加一张知识卡**：在 `app/data/cards/<collection>/` 下加一个 JSON 文件，重启自动加载并重编向量；
  卡片文本一改，`content_hash` 指纹失效会自动重编（见[九、数据表](#九数据表)）。
- **加一个 Worker**：在 `app/workers/` 加模块，遵循既有 Worker 接口，再在 `ToolRouter` 里注册。
- **加一个配置项**：`app/config.py` 加字段 + `.env.example` 加样例即可，业务代码零改动。
- **换存储后端**：改 `DB_BACKEND` / `MEMORY_BACKEND` / `VECTOR_BACKEND`，`container.py` 已做装配与降级。

---

## 七、验证方式

### 7.1 一条命令自检（推荐）

```bash
./.venv/Scripts/python.exe scripts/smoke_test.py
```

它检查的是**链路**：服务存活 → 后端装配 → 登录 → 对话 → 历史读回 → trace 落库。
各步骤 FAIL 会指明卡在哪；降级项（比如"短期记忆在进程内"）单独标 WARN，不判失败。

```
  [PASS] 服务存活 —— model=openai/MiniMax-M2.7 status=ok
  [PASS] 模型[main] —— openai / MiniMax-M2.7
  [PASS] 存储[short_term] —— redis
  [PASS] 存储[profile] —— sql
  [PASS] 登录 —— student_id=smoke-test 新建=是
  [PASS] 对话 —— 12.0s route=react risk=low trace=trace_936e1beee182…
  [PASS] 会话历史 —— 2 条
  [PASS] 工具调用轨迹 —— 10 步：safety_lexicon, emotion_recognition, risk_scorer, …
结果：6/6 通过
```

退出码 0/1，可直接放进部署后的健康检查。

### 7.2 界面验证点

- 打开 **http://127.0.0.1:8000/**，登录后发一条消息，应看到流式回复。
- 打开 **http://127.0.0.1:8000/docs**，能看到全部接口（OpenAPI 交互文档）。
- 打开 **http://127.0.0.1:8000/api/meta**，确认 `runtime.storage.*.backend` 符合预期。

### 7.3 接口验证点

```bash
# 存活 + 模型后端
curl http://127.0.0.1:8000/health

# 运行时状态（降级原因、存储后端、向量明细）
curl http://127.0.0.1:8000/api/meta

# 登录
curl -X POST http://127.0.0.1:8000/api/auth/login \
  -H "Content-Type: application/json" \
  -d '{"student_id":"20260312","password":"hunter2x","name":"小宇"}'

# 同步对话
curl -X POST http://127.0.0.1:8000/api/chat/sync \
  -H "Content-Type: application/json" \
  -d '{"session_id":"s1","student_id":"20260312","text":"这次月考又考砸了，我真的太笨了"}'
```

### 7.4 跑测试

```bash
./.venv/Scripts/python.exe -m pytest -q      # 170 passed，约 40 秒
```

---

## 八、常见问题与故障排查

| 现象 | 先看哪里 |
| --- | --- |
| 启动后一直转圈 | 是否配了 `VECTOR_BACKEND=pgvector` 但 Docker 没起；日志应有明确的连接超时（每次尝试 3 秒） |
| 回复"像模板"、不是模型水平 | `/api/meta` → `runtime.model[].fallback_reason`（密钥错 / 地址错 / 已熔断） |
| 重启后"不记得了" | `/api/meta` → `runtime.storage.short_term.backend` 是否 `memory` |
| 换个会话就不记得 | 同上；还要确认前端传的 `session_id` 变了但 `student_id` 没变 |
| 回复很慢 | `scripts/show_latency.py`，看最慢的是哪一步 |
| 高危没触发/误触发 | `data/prompts/*.jsonl` 看那轮 prompt；对照 `high_risk_lexicon.json` |
| 高危上报没送到 | `data/outbox/escalations.jsonl`（未配 webhook 时落这里） |
| 检索召回不对 | `scripts/eval_retrieval.py` 的阈值敏感度表 |
| 干净克隆首次启动报错 | 见下方两条高频坑 |

**两个新拉代码的人最容易踩的坑**：

1. **`sqlalchemy` 没带 `[asyncio]`** → 导入 `sqlalchemy.ext.asyncio` 抛 `ImportError: greenlet`。
   必须装 `sqlalchemy[asyncio]>=2.0`（`requirements.txt` 里已经是这个写法）。
2. **`data/` 目录不存在** → SQLite 报 `OperationalError: unable to open database file`，存储静默降级。
   已通过 `ensure_sqlite_parent()` 在建引擎前自动补目录解决，新代码无需手动 `mkdir`。

**慢在哪一步**（数据来自 `tool_call_log.duration_ms`）：

```bash
./.venv/Scripts/python.exe scripts/show_latency.py          # 最近 5 轮
./.venv/Scripts/python.exe scripts/show_latency.py -n 20    # 最近 20 轮
./.venv/Scripts/python.exe scripts/show_latency.py --trace trace_xxx
```

```
  positive_guidance            6040 ms   30.9%  ██████████
  need_clarification           5122 ms   26.2%  ████████
  risk_scorer                  3808 ms   19.5%  ██████      (与情绪识别并行)
  strategy_retrieval            337 ms    1.7%  █
  → 最慢一步：positive_guidance（6.04s）
```

三点判读口径：

- `emotion_recognition` 与 `risk_scorer` **并行**，相加会高估总耗时（脚本已按组内取大折算）。
- 检索两步的 `detail` 里有分阶段数据，可再区分 **embed / recall / rerank**。
  正常值：embed ≈350ms、recall ≈2ms、rerank ≈30ms。若 embed 突然到几十秒，
  说明向量模型正在首次加载——检查启动日志的预热是否被打断。
- 最慢的是某个 Worker，说明瓶颈在**模型服务端**，不在本地代码。先确认没触发降级，
  再考虑换更快的模型（同族 `-highspeed` 变体实测约快 20%）。

**看某次调用的 prompt**（每次模型输入都落盘）：

```bash
./.venv/Scripts/python.exe scripts/show_prompt.py          # 最近一轮
./.venv/Scripts/python.exe scripts/show_prompt.py --trace trace_xxx
```

**Windows 提示**：`run.py` 已强制 `SelectorEventLoop`（psycopg3 异步不兼容默认的
`ProactorEventLoop`），不需要手动设置。用 Git Bash、PowerShell 均可。

---

## 九、数据表

`DB_BACKEND=sql` 时自动建表（SQLite / Postgres 同一套 ORM，只换 DSN）：

| 表 | 内容 |
| --- | --- |
| `emotion_trajectory` | 时间、情绪类型、强度、诱因域 |
| `student_profile` | 年级、优势、稳定偏差、需求、风险等级、上次诱因、证据计数 |
| `student_utterance` | 学生与助手原话 + `trace_id` |
| `tool_call_log` | 工具名、入参、是否成功、耗时（跨进程可追溯） |
| `student_account` | `student_id / name / salt / password_hash / created_at / last_login_at / extra` |
| `auth_token` | 令牌指纹（主键）+ `student_id` + 过期时间，退出即删 |
| `card_vectors` | pgvector 专用：`card_id / collection / embedding / content_hash` |

两个设计细节：

- `student_account.extra` 是 JSON 扩展位——加年级、班级、班主任不用重建表；
  真要单独成列，在 `SqlAuthStore.ADDED_COLUMNS` 补一条，启动时幂等补列。
- `card_vectors.content_hash` 是卡片**检索文本**的 SHA-256。卡片正文或检索锚点一改，
  指纹失效 → 向量自动重编并回写。否则库里存的是"旧文本的向量"，语义完全错位。

---

## 十、评测

```bash
# 一次跑完：生成评测集 → 两项评测 → 汇总（eval/report.json）
./.venv/Scripts/python.exe scripts/eval_all.py

# 或分开
./.venv/Scripts/python.exe scripts/gen_eval_data.py            # 200 条查询 + 50 段对话
./.venv/Scripts/python.exe scripts/eval_retrieval.py --json eval/report_retrieval.json
./.venv/Scripts/python.exe scripts/eval_profile_recall.py --json eval/report_profile.json
```

**检索 Top5 命中率**（200 条查询，每条一张金标主卡）：

| 配置 | 命中率 | 相对只走向量 |
| --- | --- | --- |
| A 只走向量 | 90.5% (181/200) | — |
| B 向量 + BM25（RRF） | 94.0% (188/200) | +3.5 pp |
| C + 重排 | **100.0%** (200/200) | +9.5 pp |
| D + 断崖/动态 K（完整管线） | 100.0% (200/200) | +9.5 pp |

分样本：`exact` 向量 91.8% → 100%；`paraphrase` 88.9% → 100%。

**侧写事实召回**（50 段对话 × 8 轮，每段问 3 件早期事实）：

| 配置 | 年级/升学 | 优势 | 上次诱因 | 合计 |
| --- | --- | --- | --- | --- |
| A1 只留最近 12 条原话 | 100% | **0%** | 100% | **66.7%** |
| A2 只留最近 12 轮原话 | 100% | 100% | 100% | 100% |
| B1 12 条原话 + 侧写摘要 | 100% | 100% | 100% | 100% |
| B2 12 轮原话 + 侧写摘要 | 100% | 100% | 100% | 100% |

复现了"早期优势掉出原话窗口就答不出来（0%）、把侧写摘要固定进 Prompt 就能捞回来（100%）"，
12 条口径下整体 +33.3 pp。**这就是为什么要有长期画像，而不只是多存几轮对话。**

> ⚠️ 评测集是**合成数据**（`scripts/gen_eval_data.py`）。绝对值不代表线上效果，
> 可参考的是各配置之间的相对关系。默认哈希向量器的余弦分布偏低，自带标定阈值 0.15；
> 接真实 embedding 后回到文档口径的 0.35（敏感度表见 `eval_retrieval.py` 输出）。

---

## 十一、已知限制

按"上线前必须处理"的优先级排：

1. **对话接口未强制鉴权**。不带令牌时 `student_id` 取请求体，等于谁都能声称自己是某学号。
   演示可用；生产必须在网关层拦住无令牌请求，或给接口加开关。
2. **`RERANK_MIN_SCORE` 当前不生效**。`retriever` 里 `min_score` 被入参覆盖，
   策略卡实际按 `VECTOR_MIN_SCORE`（0.35）过滤，0.45 这个阈值从没起作用。
   改动会改变召回分布，需要重跑评测标定，因此先如实记录。
3. **家长通知通道是占位**。默认 `parent_console` 只写日志 / outbox，等真实通道接上。
4. **无速率限制、无对话内容审核二次过滤**。模型输出直接进 SSE。
5. **评测只覆盖检索与侧写召回**，没有端到端回复质量集，也没有对抗样本集。
6. **单进程假设**。熔断状态、向量预热、内存降级都在进程内；多副本部署需要外部共享状态。
7. **Windows 未做长时间压测**。开发环境为 Windows 11 + Python 3.13，Linux 部署更稳。

---

## 十二、设计口径与取舍

实现时对原始需求里模糊或冲突的地方做了判断，逐条记录，避免"看着像但说不清为什么"：

1. **Worker 数量**：架构图标题写「4 WORKERS」，但「资源建议」框标成 `WORKER 0`（与情绪识别重号）。
   判定为图注笔误，按 4 个 Worker 实现：情绪识别、需求澄清、积极引导、资源建议。
2. **风险判定位置**：入口先过词表（命中可短路），未命中再由风险分与阈值共同决定分支；
   风险分与情绪识别并行，不额外串一段。
3. **`intervention_fit` 四档**：文档只给了"轻量引导 → K=2"，其余按 token 预算推断为 2/3/2/4。
4. **高危轮是否跑情绪识别**：脚注说"每轮运行"，正文说"词表命中直接上报"。
   实现为**都跑**（轨迹需要），但词表命中时跳过需求澄清 / 检索 / 资源建议。
5. **老师说话**：仍走 ReAct，但**不推学生练习卡**，回复只陈述系统实际记录到的事实。
6. **12 轮的口径**：文档同时出现"12 轮"与"12 轮原话"。短期窗口按**轮**（12 轮 = 24 条）；
   评测里两种口径都给了对照（见[十、评测](#十评测)）。
7. **向量阈值**：文档 0.35 是按稠密模型标定的；本地哈希向量器自带 0.15，接真模型自动回 0.35。
8. **重排器**：未指定实现，用"字段匹配 + IDF 词项覆盖"的本地实现，分值口径与文档示例不同，
   断崖阈值需按实际分布标定。

---

## 十三、许可与免责

MIT License。

**这是辅助工具，不是医疗服务**：不做诊断、不替代心理老师或医生。
高危识别与上报只是"多一道提醒"，误报漏报都可能发生。
真实部署必须配套人工值守流程，并遵守《未成年人保护法》《个人信息保护法》对
未成年人个人信息的处理要求（监护人同意、最小必要、留存期限、访问审计）。
