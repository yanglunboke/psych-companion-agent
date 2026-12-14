"""全局配置。

所有阈值、检索参数、存储后端都集中在这里，避免散落在业务代码里。
取值来源优先级：环境变量 > .env > 默认值。
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """应用配置。"""

    model_config = SettingsConfigDict(
        env_file=(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---------------- 服务 ----------------
    app_name: str = "中学积极心理陪伴智能体"
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "INFO"

    # ---------------- 模型后端 ----------------
    model_provider: Literal["mock", "openai"] = "mock"
    model_name: str = "psych-companion-main"
    model_base_url: str = "https://api.openai.com/v1"
    model_api_key: str = ""
    model_temperature: float = 0.3
    #: 单次输出上限。推理型模型的 reasoning_content 也计入这个额度，1024 在
    #: 实测中会被推理吃掉大半，导致正文说半句就断（末尾停在"如果这种"）。
    model_max_tokens: int = 2048
    #: 教师端单次输出上限。刻意比学生端高：教师端产出物是几百到上千字的
    #: 结构化方案，推理型模型先吃掉一大截 reasoning_content —— 实测同一段
    #: 教案请求，推理一次烧掉 2.7 万字、正文还要 2800 字，2048 额度下
    #: **一个正文都不吐**（直连验证：2048 → 0 字，4096 → 546 字）。
    #: 4096 对教案模式仍偏紧：推理多一点就会在流程中段被截断（实测停在
    #: "安排一次"），故给到 6144。学生端回复硬约束在 200 字内，不需要
    #: 这么高的额度，也不该为它付首字延迟。
    teacher_max_tokens: int = 6144
    model_timeout: float = 60.0
    #: 推理深度（none/minimal/low/medium/high/xhigh）。留空则由服务端默认值
    #: 决定；设 low 能明显降低首字延迟，代价是共情措辞的细致度。
    model_reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh"] | None = None
    #: 教师端专用的推理深度。与学生端分开的理由是**两边要的东西不同**：
    #: 学生端靠细腻的共情措辞，值得多花几秒推理；教师端要的是"照着能做的
    #: 步骤"，产出的结构由提示词定死了，推理再久也换不来更多信息。
    #: 实测同一段集体安抚请求：默认 → ttft 13.5s / 总 45s+ / 推理 1.08 万字；
    #: low → ttft 3.7s / 总 17.3s / 推理 466 字，正文反而更完整。
    teacher_reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh"] | None = "low"
    #: 额外的 HTTP 头（OpenRouter 需要 HTTP-Referer / X-Title 等）
    model_extra_headers: dict[str, str] = Field(default_factory=dict)
    #: 真实模型不可用（鉴权失败/网络不通）时，是否透明降级到本地规则模型
    model_fallback_to_mock: bool = True
    #: 真实模型失败后是否熔断（不再重试），避免每轮白跑一个注定失败的请求
    model_circuit_breaker: bool = True

    # 风险分专用小模型：更小更快，temperature=0
    risk_model_name: str = "psych-companion-risk"
    risk_model_base_url: str = ""
    risk_model_api_key: str = ""
    risk_model_temperature: float = 0.0
    risk_model_extra_headers: dict[str, str] = Field(default_factory=dict)

    # ---------------- 安全门 ----------------
    risk_threshold: float = 0.72
    lexicon_path: str = "app/data/lexicon/high_risk_lexicon.json"

    # ---------------- 记忆 ----------------
    #: 短期记忆后端：memory（进程内）/ redis（热缓存，最近 12 轮）
    memory_backend: Literal["memory", "redis"] = "memory"
    redis_url: str = "redis://127.0.0.1:6379/0"
    redis_key_prefix: str = "psych"
    #: 长期存储后端：memory（进程内）/ sql（Postgres 生产 / SQLite 本地）。
    #: 默认 sql：SQLite 零配置、开箱就有持久化（账号、画像、原话），
    #: 否则"重启后登录没了"是新拉代码的人最容易踩的坑。连不上会自动降级。
    db_backend: Literal["memory", "sql"] = "sql"
    #: SQLAlchemy 异步 DSN。生产：postgresql+psycopg://user:pw@host:5432/psych
    #: 本地：sqlite+aiosqlite:///./data/psych_companion.db
    sql_dsn: str = "sqlite+aiosqlite:///./data/psych_companion.db"
    postgres_dsn: str = ""
    #: 后端连不上时是否自动降级到进程内实现（保证服务永远能起）
    storage_fallback: bool = True
    short_term_turns: int = 12
    intensity_ema_alpha: float = 0.3
    profile_evidence_threshold: int = 3

    # ---------------- 账号与登录 ----------------
    #: 登录令牌有效期（天）。到期后需重新登录。
    auth_token_ttl_days: int = 30
    #: 首次登录是否自动建号（学校演示环境用；正式环境应由校方导入名单后关闭）
    auth_auto_register: bool = True

    # ---------------- RAG 检索 ----------------
    #: 向量化后端：hashing（本地哈希，无语义，离线默认）/ bge（真实语义模型）
    embedding_backend: Literal["hashing", "bge"] = "hashing"
    #: 语义向量模型（embedding_backend=bge 时生效）
    embedding_model: str = "BAAI/bge-m3"
    #: 向量后端：memory（进程内索引，默认，零依赖）/ pgvector（Postgres + pgvector，
    #: 卡片全量元数据+向量入库、向量召回走 PG 余弦最近邻，内存索引仅作兜底）
    vector_backend: Literal["memory", "pgvector"] = "memory"
    #: PGVector 连接串（vector_backend=pgvector 时生效）
    #: 形如 postgresql+psycopg://user:pw@host:5432/psych
    pg_dsn: str = ""
    #: 向量维度（bge-m3 = 1024）
    embedding_dim: int = 1024
    recall_top_k: int = 20
    vector_min_score: float = 0.35
    rrf_k: int = 60
    rerank_min_score: float = 0.45
    rerank_top_k: int = 20
    dynamic_k_by_fit: dict[str, int] = Field(
        default_factory=lambda: {
            "只想说说": 2,
            "情绪疏导": 3,
            "轻量引导": 2,
            "需要练习": 4,
        },
    )
    score_gap_threshold: float = 0.15
    #: 本轮 Prompt 里策略卡正文的字符预算（超出挤占上下文、拖慢首字）
    card_char_budget: int = 1200
    #: 理论卡（积极心理学理论依据）每轮最多带几张进 Prompt。
    #: 走独立检索通道，**不占**策略卡的档位 K 名额。
    theory_top_k: int = 2
    #: 理论卡的独立重排阈值（低于策略卡的 0.45——理论卡无场景匹配，
    #: 分数量纲不同，共用阈值会误杀大部分理论卡）。用真实历史对话回放
    #: 标定：错配 top1 分约 0.32~0.39，相关命中约 0.45+，取 0.42 作
    #: 「宁缺毋滥」分界（空命中则本论不喂理论卡）。
    theory_rerank_min_score: float = 0.42

    # ---------------- 话题停滞与自然转折 ----------------
    #: 总开关。关掉后检测与提示都不生效，对话行为回到改造前。
    stall_enabled: bool = True
    #: 同一话题连续多少轮判为"打转"（含当前轮）。取 4 是保守值——两三轮的
    #: 反复倾诉常常还是正常的情绪宣泄，四轮以上才开始像卡住。
    stall_min_rounds: int = 4
    #: 参与相似度计算的最近学生原话条数（含当前轮）
    stall_window: int = 6
    #: 转折后冷却多少轮不再转折，避免每轮都在转话题
    stall_cooldown_rounds: int = 4
    #: 相似度阈值。None 表示按 embedding 后端自动取标定值（bge-m3=0.62）。
    #: 字面哈希后端没有语义能力，标定显示 same/diff 分布完全重合，故不设默认值，
    #: 此时功能自动关闭；确实要用需显式配置本项。
    stall_similarity_threshold: float | None = None
    #: 按学生的停滞状态保留时长（秒）。超时清理，避免进程内状态无限增长。
    stall_state_ttl_seconds: int = 7200

    # ---------------- Prompt 日志 ----------------
    #: 是否把每次 AI 调用的 system prompt / user message 落盘
    prompt_log_enabled: bool = True
    #: Prompt 日志目录（按天滚动 data/prompts/YYYY-MM-DD.jsonl）
    prompt_log_dir: str = "data/prompts"

    # ---------------- 调试接口 ----------------
    #: 是否开启 /api/debug/* 与 /debug/memory 调试页。
    #: 默认关闭：这些接口能读到学生原话且**没有鉴权**，只能在可信的本机开发环境打开。
    debug_api_enabled: bool = False

    # ---------------- 高危上报 ----------------
    escalation_webhook_url: str = ""
    escalation_outbox_path: str = "data/outbox/escalations.jsonl"
    teacher_notify_channel: str = "teacher_console"
    parent_notify_channel: str = "parent_console"

    # ---------------- 评测 ----------------
    eval_seed: int = 2026

    # ---------------- 派生路径 ----------------
    @property
    def project_root(self) -> Path:
        return PROJECT_ROOT

    @property
    def data_dir(self) -> Path:
        return PROJECT_ROOT / "app" / "data"

    @property
    def lexicon_file(self) -> Path:
        path = Path(self.lexicon_path)
        return path if path.is_absolute() else PROJECT_ROOT / path

    @property
    def outbox_file(self) -> Path:
        path = Path(self.escalation_outbox_path)
        return path if path.is_absolute() else PROJECT_ROOT / path

    @property
    def prompt_log_directory(self) -> Path:
        path = Path(self.prompt_log_dir)
        return path if path.is_absolute() else PROJECT_ROOT / path

    @field_validator("dynamic_k_by_fit", mode="before")
    @classmethod
    def _parse_dynamic_k(cls, value: object) -> object:
        """支持 ``DYNAMIC_K_BY_FIT=只想说说:2,情绪疏导:3`` 形式的环境变量。"""
        if isinstance(value, str):
            parsed: dict[str, int] = {}
            for chunk in value.split(","):
                if not chunk.strip():
                    continue
                key, _, val = chunk.partition(":")
                parsed[key.strip()] = int(val.strip())
            return parsed
        return value


def ensure_sqlite_parent(dsn: str) -> None:
    """为 SQLite 的 DSN 补出父目录。

    SQLite 不会自己建目录：``data/`` 不存在时建连直接抛
    ``OperationalError: unable to open database file``。空目录又不进 git，
    所以刚克隆下来的仓库天然没有 ``data/`` —— 这会让存储静默降级到进程内，
    表现为"能用但一重启就失忆"，很难查。建引擎前先补一下最省事。
    """
    if not dsn.startswith("sqlite"):
        return
    _, _, tail = dsn.partition(":///")
    # 内存库（``:memory:``）没有文件，跳过
    if not tail or tail.startswith(":"):
        return
    path = Path(tail).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)


def sqlalchemy_engine_kwargs(dsn: str, *, connect_timeout: int = 3) -> dict[str, Any]:
    """按 DSN 给出建引擎时的连接参数。

    Postgres 不给超时的话，服务端不在线时会阻塞到 TCP 自己放弃（实测启动
    卡 90–100 秒才降级），本机没起 Docker 的人会以为"程序挂了"。
    这里统一加 3 秒上限，让"连不上"变成一条快速、明确的 WARNING。
    """
    if dsn.startswith(("postgresql", "postgres")):
        return {"connect_args": {"connect_timeout": connect_timeout}}
    return {}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """返回进程内单例配置。"""
    return Settings()


def reload_settings() -> Settings:
    """清缓存重新加载配置（测试用）。"""
    get_settings.cache_clear()
    return get_settings()


__all__ = [
    "PROJECT_ROOT",
    "Settings",
    "ensure_sqlite_parent",
    "get_settings",
    "reload_settings",
    "sqlalchemy_engine_kwargs",
]
