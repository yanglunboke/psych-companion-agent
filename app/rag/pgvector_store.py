"""PGVector 持久化向量存储 —— 策略卡的**权威存储**。

把卡片**全量**（元数据 + 向量）落进带 ``pgvector`` 扩展的 Postgres，让 Postgres
成为策略知识库的共享、持久、可扩展的唯一权威来源：

* **向量召回**：直接查 PG 的余弦最近邻（ANN），不再依赖进程内哈希向量；
* **卡片元数据**：``scene / title / text / payload / keywords`` 全量入库，
  检索的重排、BM25、截断都能从库里读回卡片，进程内 ``CardIndex`` 只在
  PG 不可用时兜底；
* **JSON 只是导入源**：``app/data/cards/*.json`` 只在首次导入、卡片新增或
  改动时把增量同步进 PG，不反向覆盖库里的权威数据。

设计原则沿用整个记忆层的口径：

* **可降级**：连不上 Postgres、或 ``pgvector`` 扩展未启用时，上层回退到
  进程内 ``CardIndex``（内存哈希/内存向量），服务照常能跑；
* **幂等建表**：``create_all`` + 保证扩展已启用；重复调用无副作用；
* **接口最小**：暴露 ``upsert`` / ``search`` / ``delete`` / ``fetch_all``，
  与 :class:`app.rag.retriever.Retriever` 解耦。

生产建议索引：卡片量级小（几十张）用 IVFFlat 即可；量大再换 HNSW。
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from app.config import sqlalchemy_engine_kwargs

logger = logging.getLogger(__name__)

#: 向量维度（bge-m3 默认 1024）。切换模型时同步改这里或改为运行时探测。
DEFAULT_DIM = 1024

#: 扩展启用与建索引的 SQL 片段（Postgres 方言专用）。
_ENABLE_EXTENSION = "CREATE EXTENSION IF NOT EXISTS vector"
_IVFFLAT_INDEX = (
    "CREATE INDEX IF NOT EXISTS ix_card_vectors_ivfflat "
    "ON card_vectors USING ivfflat (embedding vector_cosine_ops) WITH (lists = 16)"
)
#: 内容指纹列（幂等补列）。卡片正文/检索文本改了，向量必须失效重编，
#: 否则库里存的是"旧文本的向量"，与当前语义完全错位。
_CONTENT_HASH_COLUMN = (
    "ALTER TABLE card_vectors ADD COLUMN IF NOT EXISTS content_hash VARCHAR(64)"
)
#: 卡片元数据列（幂等补列）。把卡片从"只存向量"升级为"全量权威存储"，
#: 检索的重排 / BM25 / 截断都能从库里读回完整卡片，进程内索引只作兜底。
_METADATA_COLUMNS = (
    "ALTER TABLE card_vectors ADD COLUMN IF NOT EXISTS scene VARCHAR(64)",
    "ALTER TABLE card_vectors ADD COLUMN IF NOT EXISTS title VARCHAR(255)",
    "ALTER TABLE card_vectors ADD COLUMN IF NOT EXISTS text TEXT",
    "ALTER TABLE card_vectors ADD COLUMN IF NOT EXISTS payload JSONB",
    "ALTER TABLE card_vectors ADD COLUMN IF NOT EXISTS keywords JSONB",
)


class PgVectorStore:
    """基于 SQLAlchemy + pgvector 的卡片向量存储。"""

    def __init__(self, dsn: str, *, dim: int = DEFAULT_DIM, echo: bool = False) -> None:
        self.dsn = dsn
        self.dim = dim
        self._echo = echo
        self._engine = None
        self._sessionmaker = None

    # ------------------------------------------------------------------
    def _build_engine(self):
        """延迟建 engine，避免无 pgvector 环境下 import 即失败。"""
        if self._engine is not None:
            return self._engine, self._sessionmaker
        from sqlalchemy import (  # noqa: PLC0415
            JSON,
            Column,
            Float,
            Integer,
            String,
            Text,
        )
        from sqlalchemy.ext.asyncio import (  # noqa: PLC0415
            AsyncSession,
            async_sessionmaker,
            create_async_engine,
        )
        from sqlalchemy.orm import DeclarativeBase  # noqa: PLC0415
        from pgvector.sqlalchemy import Vector  # noqa: PLC0415

        class Base(DeclarativeBase):
            pass

        class CardVectorRow(Base):  # noqa: WPS431
            __tablename__ = "card_vectors"

            card_id: Any = Column(String(128), primary_key=True)
            collection: Any = Column(String(32), index=True)
            embedding: Any = Column(Vector(self.dim))
            #: 检索文本的内容指纹，用于判断向量是否过期
            content_hash: Any = Column(String(64), default="")
            #: 卡片元数据（权威存储，检索从库里读回完整卡片）
            scene: Any = Column(String(64), default="")
            title: Any = Column(String(255), default="")
            text: Any = Column(Text, default="")
            payload: Any = Column(JSON, default=dict)
            keywords: Any = Column(JSON, default=list)

        self._Base = Base
        self._Row = CardVectorRow
        self._engine = create_async_engine(
            self.dsn, echo=self._echo, future=True, **sqlalchemy_engine_kwargs(self.dsn)
        )
        self._sessionmaker = async_sessionmaker(
            self._engine, expire_on_commit=False
        )
        return self._engine, self._sessionmaker

    # ------------------------------------------------------------------
    async def init_schema(self) -> None:
        """建表 + 启用扩展 + 建索引（幂等）。"""
        engine, _ = self._build_engine()
        async with engine.begin() as conn:
            # 必须先启用扩展，再建表——表的 embedding 列用了 vector 类型
            if conn.dialect.name == "postgresql":
                await conn.exec_driver_sql(_ENABLE_EXTENSION)
            await conn.run_sync(self._Base.metadata.create_all)
            if conn.dialect.name == "postgresql":
                # 老表补列（幂等）：向量指纹列 + 卡片元数据列
                await conn.exec_driver_sql(_CONTENT_HASH_COLUMN)
                for ddl in _METADATA_COLUMNS:
                    await conn.exec_driver_sql(ddl)
                await conn.exec_driver_sql(_IVFFLAT_INDEX)

    async def upsert_many(
        self,
        items: list[tuple[str, str, np.ndarray, str, dict]],
    ) -> None:
        """批量写入 ``(card_id, collection, embedding, content_hash, meta)``。

        ``meta`` 是卡片全量元数据字典：``scene / title / text / payload / keywords``。
        用 Postgres 的 ``INSERT ... ON CONFLICT DO UPDATE`` 做 upsert，
        重复写入同一 card_id 时覆盖向量、内容指纹与元数据。
        """
        if not items:
            return
        _, sessionmaker = self._build_engine()
        from sqlalchemy.dialects.postgresql import insert as pg_insert  # noqa: PLC0415

        rows = [
            {
                "card_id": card_id,
                "collection": collection,
                "embedding": np.asarray(vec, dtype=np.float32).tolist(),
                "content_hash": content_hash,
                "scene": (meta or {}).get("scene", ""),
                "title": (meta or {}).get("title", ""),
                "text": (meta or {}).get("text", ""),
                "payload": (meta or {}).get("payload", {}),
                "keywords": (meta or {}).get("keywords", []),
            }
            for card_id, collection, vec, content_hash, meta in items
        ]
        async with sessionmaker() as session:
            stmt = pg_insert(self._Row).values(rows)
            stmt = stmt.on_conflict_do_update(
                index_elements=[self._Row.card_id],
                set_={
                    "collection": stmt.excluded.collection,
                    "embedding": stmt.excluded.embedding,
                    "content_hash": stmt.excluded.content_hash,
                    "scene": stmt.excluded.scene,
                    "title": stmt.excluded.title,
                    "text": stmt.excluded.text,
                    "payload": stmt.excluded.payload,
                    "keywords": stmt.excluded.keywords,
                },
            )
            await session.execute(stmt)
            await session.commit()

    async def search(
        self,
        query_vec: np.ndarray,
        *,
        top_k: int = 20,
        collections: list[str] | None = None,
    ) -> list[tuple[str, str, float]]:
        """余弦相似度检索，返回 ``[(card_id, collection, similarity), ...]``。

        similarity 由 ``1 - cosine_distance`` 得出，与检索层其余代码用的
        余弦相似度口径一致。
        """
        _, sessionmaker = self._build_engine()
        from sqlalchemy import func  # noqa: PLC0415
        from sqlalchemy import select  # noqa: PLC0415

        qvec = np.asarray(query_vec, dtype=np.float32).tolist()
        async with sessionmaker() as session:
            stmt = select(
                self._Row.card_id,
                self._Row.collection,
                (1.0 - self._Row.embedding.cosine_distance(qvec)).label("sim"),
            )
            if collections:
                stmt = stmt.where(self._Row.collection.in_(collections))
            stmt = stmt.order_by(
                self._Row.embedding.cosine_distance(qvec)
            ).limit(top_k)
            result = await session.execute(stmt)
            return [
                (row.card_id, row.collection, float(row.sim)) for row in result.all()
            ]

    async def fetch_all(self) -> list[tuple[str, str, np.ndarray, str, dict]]:
        """读出库里全部卡片（向量 + 内容指纹 + 全量元数据）。

        返回 ``[(card_id, collection, embedding, content_hash, meta), ...]``，
        ``meta`` 含 ``scene / title / text / payload / keywords``。供启动时：
        * 把已持久化的向量灌回内存索引，省掉重新编码；
        * 用库里的卡片元数据重建内存 ``CardIndex``（PG 不可用时的兜底）。
        内容指纹用于判断向量是否过期。
        """
        _, sessionmaker = self._build_engine()
        from sqlalchemy import select  # noqa: PLC0415

        async with sessionmaker() as session:
            stmt = select(self._Row)
            result = await session.execute(stmt)
            return [
                (
                    row.card_id,
                    row.collection,
                    np.asarray(row.embedding, dtype=np.float32),
                    row.content_hash or "",
                    {
                        "scene": row.scene or "",
                        "title": row.title or "",
                        "text": row.text or "",
                        "payload": row.payload or {},
                        "keywords": row.keywords or [],
                    },
                )
                for row in result.scalars().all()
            ]

    async def delete_missing(self, keep_ids: list[str]) -> int:
        """删除不在 ``keep_ids`` 里的向量（清理卡片删除/改 id 后的残留）。

        返回删除条数。
        """
        _, sessionmaker = self._build_engine()
        from sqlalchemy import delete  # noqa: PLC0415

        async with sessionmaker() as session:
            if keep_ids:
                stmt = delete(self._Row).where(self._Row.card_id.notin_(keep_ids))
            else:
                stmt = delete(self._Row)
            result = await session.execute(stmt)
            await session.commit()
            return int(result.rowcount or 0)

    async def delete(self, card_id: str) -> None:
        _, sessionmaker = self._build_engine()
        async with sessionmaker() as session:
            row = await session.get(self._Row, card_id)
            if row is not None:
                await session.delete(row)
                await session.commit()

    async def dispose(self) -> None:
        if self._engine is not None:
            await self._engine.dispose()


__all__ = ["PgVectorStore", "DEFAULT_DIM"]
