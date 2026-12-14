"""教师端专用检索。

为什么不复用 :class:`~app.rag.retriever.Retriever`：

学生卡的字段是**为机器判定设计的** —— ``scene="exam_failure"`` 这种可枚举
的场景键、``applicable_fit``、``applicable_distortions``、``steps``。重排器
按这四项给分，合计占 0.90 权重（0.45 场景精确匹配 + 0.20 档位 + 0.15 偏差
+ 0.10 步骤），只有 0.10 留给词项覆盖。

教师卡一项都没有：``scene`` 是「学生考试失利」「沉默不语」这样的中文短语
（124 张卡 124 个互不相同的值，没有可枚举的键），也没有 fit / distortion。
塞进学生侧那条管线，0.90 的分全部拿不到，只剩 0.10 的词项覆盖在工作，
重排阈值 0.45 也就永远过不去 —— 表现为"教师端永远检索不到卡"。

所以教师端另走一条打分：

* **标题命中**（0.42）—— 教师卡的标题就是场景名，"学生课堂顶撞"这张卡
  对应老师说的"他上课顶撞我"，逐字重合是最强信号；
* **关键词命中**（0.28）—— 卡片自带的 ``keywords`` 里有标签词
  （「先降唤醒」「量尺问句」），比正文里的散词有区分度；
* **BM25 相对分**（0.18）—— 取本轮的最高分做归一，衡量"在这批候选里
  有多突出"，而不是绝对分（绝对分随查询长度剧烈漂移）；
* **余弦相似度**（0.12）—— 只作微弱修正。hashing 后端没有语义能力，
  给高权重反而会把"考砸了"和"疑病"拉近（实测两者余弦 0.28 vs 0.18，
  差距不足以主导排序）。

再加上 ``card_kind`` 的模式过滤与 ``consult`` 卡的自指加权（见
:mod:`app.rag.teacher_query`），这条链路在实测里 top1 全部命中预期卡。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from app.rag.index import CardIndex, IndexedCard
from app.rag.teacher_query import (
    MODE_KEYWORDS,
    MODE_KINDS,
    expand_aliases,
    kinds_allowed,
)
from app.rag.tokenizer import tokenize
from app.schemas import RetrievedCard, RetrievalResult, StructuredQuery, TeacherMode

logger = logging.getLogger(__name__)


@dataclass
class TeacherRetrievalConfig:
    """教师端检索参数。

    与学生侧的 :class:`~app.rag.retriever.RetrieverConfig` 分开：那边的
    阈值是按学生卡的分数分布标定的，直接搬过来会把教师卡全滤掉。
    """

    #: 本轮最多带几张卡进 Prompt。教师卡正文 500–700 字，三张已经到
    #: 2000 字上下，再多会冲淡指令、也让首字变慢。
    top_k: int = 3
    #: 最低分。低于它视为"这一轮没有匹配的卡"，宁可空手也不给错卡。
    #: 实测：正确命中的 top1 在 0.30–0.60，无关卡的 top1 在 0.20–0.28。
    min_score: float = 0.26
    #: 断崖阈值：与上一名分差超过它就截断后面所有卡。
    gap_threshold: float = 0.18
    #: 卡片正文字符预算（粗算 token 占用的代理指标）
    char_budget: int = 2600
    #: 检索时候选池的宽度（BM25 取前 N 再逐张打分）
    candidate_pool: int = 40

    #: 打分权重（合计 1.0）
    w_title: float = 0.42
    w_keywords: float = 0.28
    w_bm25: float = 0.18
    w_cosine: float = 0.12

    #: ``consult`` 卡（老师自身的情绪与职业困惑）的自指加权。
    #: 老师说的是自己的事 → 放大；说的是学生的事 → 压制。
    consult_boost: float = 1.35
    consult_penalty: float = 0.70


class TeacherRetriever:
    """教师策略卡检索。"""

    def __init__(self, index: CardIndex, config: TeacherRetrievalConfig | None = None) -> None:
        self.index = index
        self.config = config or TeacherRetrievalConfig()

    # ------------------------------------------------------------------
    def _coverage(self, query_tokens: set[str], target_tokens: list[str]) -> float:
        """查询词在目标文本里的 IDF 加权覆盖率。"""
        bm25 = self.index.bm25()
        weights = 0.0
        covered = 0.0
        for token in set(target_tokens):
            idf = bm25.idf(token)
            if idf <= 0:
                continue
            weights += idf
            if token in query_tokens:
                covered += idf
        return (covered / weights) if weights > 0 else 0.0

    def _is_self_focus(self, text: str) -> bool:
        """老师这句话说的是**自己**的处境，还是某个学生的处境。

        判定很轻：出现第一人称的自我情绪/自我处境表述就算自指。
        这件事必须判对，因为 ``consult`` 卡（职业倦怠、共情疲劳）和学生
        处置卡（考试失利、课堂顶撞）的建议方向完全相反 —— 一个让老师照
        顾自己，一个让老师去接学生。判错了给出来的方案会南辕北辙。
        """
        markers = (
            "我很", "我很累", "我特别", "我真的", "我自己", "我被", "我快",
            "我撑", "我受够", "我不想干", "我睡不着", "我累", "我委屈",
            "我挫败", "我没力气", "我扛不住", "我心里", "我最近",
            "当老师", "做老师", "我教", "我这班上", "我带的班",
        )
        if any(marker in text for marker in markers):
            return True
        # "家长投诉到校长那里"没有"我"字开头，但主语无疑是老师自己
        return any(phrase in text for phrase in ("投诉我", "骂我", "指责我", "针对我"))

    # ------------------------------------------------------------------
    def search(
        self,
        text: str,
        mode: TeacherMode,
        *,
        top_k: int | None = None,
    ) -> RetrievalResult:
        """按老师的原话检索策略卡。"""
        candidates = [
            card
            for card in self.index.by_collection("teacher")
            if kinds_allowed(mode, card.payload)
        ]
        aliases = expand_aliases(text)
        query = StructuredQuery(
            collection="teacher",
            scene="",
            keywords=[text, *aliases, *MODE_KEYWORDS.get(mode, ())],
        )
        if not candidates:
            return RetrievalResult(query=query, dynamic_k=0)

        self_focus = self._is_self_focus(text)
        allowed = {card.card_id for card in candidates}
        # 查询串分两份，用途不同：
        #
        # * ``recall_text`` 补上别名扩展、模式取向词与自我照顾词，只用于
        #   **召回**。老师不会自己说"我要焦点解决技巧"，也不会说"沉默不语"，
        #   他要的东西在那批卡里，不补这些词就召不回来。
        # * ``anchor_tokens`` 只含老师原话 + 别名扩展，用于**打分**。这一点
        #   必须分开：把"职业倦怠"这类模式词放进打分集，会让标题叫「职业倦怠」
        #   的那张卡在任何一轮都拿满标题分（实测它一度霸占 top1，连"学生考砸
        #   了"都被压下去）——那是自己把答案塞进考卷。别名则是老师原话的
        #   语义本身，不是答案，可以进打分。
        recall_text = " ".join([text, *aliases, *MODE_KEYWORDS.get(mode, ())])
        if self_focus:
            recall_text += " 教师自我照顾 教师情绪 职业倦怠"
        query_tokens = set(tokenize(" ".join([text, *aliases])))

        bm25 = self.index.bm25()
        hits = bm25.search(
            recall_text, top_k=self.config.candidate_pool, allowed=allowed
        )
        if not hits:
            return RetrievalResult(query=query, dynamic_k=0)

        top_bm25 = max(score for _, score in hits) or 1.0
        qvec = self.index.embedder.embed(text)
        by_id = {card.card_id: card for card in candidates}

        scored: list[tuple[float, IndexedCard]] = []
        for card_id, bm25_score in hits:
            card = by_id.get(card_id)
            if card is None:
                continue
            title_cov = self._coverage(query_tokens, tokenize(card.title))
            keyword_cov = self._coverage(query_tokens, tokenize(" ".join(card.keywords)))
            relative = bm25_score / top_bm25
            cosine = 0.0
            if card.vector is not None:
                cosine = max(0.0, float(np.dot(qvec, card.vector)))
            score = (
                self.config.w_title * title_cov
                + self.config.w_keywords * keyword_cov
                + self.config.w_bm25 * relative
                + self.config.w_cosine * cosine
            )
            if str(card.payload.get("card_kind") or "") == "consult":
                score *= self.config.consult_boost if self_focus else self.config.consult_penalty
            scored.append((score, card))

        scored.sort(key=lambda item: item[0], reverse=True)

        # 断崖截断 + 阈值 + 字符预算
        limit = top_k if top_k is not None else self.config.top_k
        selected: list[RetrievedCard] = []
        used = 0
        prev: float | None = None
        for score, card in scored:
            if len(selected) >= limit:
                break
            if score < self.config.min_score:
                break
            if prev is not None and (prev - score) > self.config.gap_threshold:
                break
            cost = len(card.text) + len(card.title)
            if selected and used + cost > self.config.char_budget:
                break
            used += cost
            prev = score
            selected.append(
                RetrievedCard(
                    card_id=card.card_id,
                    collection=card.collection,
                    scene=card.scene,
                    title=card.title,
                    text=card.text,
                    rerank_score=round(score, 4),
                    final_score=round(score, 4),
                    payload=card.payload,
                )
            )

        logger.debug(
            "教师端检索 mode=%s self_focus=%s 候选=%d 命中=%d 入选=%s",
            mode.value,
            self_focus,
            len(hits),
            len(scored),
            [c.card_id for c in selected],
        )
        return RetrievalResult(
            query=query,
            recalled_bm25=[
                RetrievedCard(
                    card_id=card_id,
                    collection=by_id[card_id].collection,
                    scene=by_id[card_id].scene,
                    title=by_id[card_id].title,
                    text=by_id[card_id].text,
                    final_score=round(score, 4),
                    payload=by_id[card_id].payload,
                )
                for card_id, score in hits[: self.config.candidate_pool]
                if card_id in by_id
            ],
            fused=[
                RetrievedCard(
                    card_id=card.card_id,
                    collection=card.collection,
                    scene=card.scene,
                    title=card.title,
                    text=card.text,
                    final_score=round(score, 4),
                    payload=card.payload,
                )
                for score, card in scored[: self.config.candidate_pool]
            ],
            reranked=[
                RetrievedCard(
                    card_id=card.card_id,
                    collection=card.collection,
                    scene=card.scene,
                    title=card.title,
                    text=card.text,
                    final_score=round(score, 4),
                    payload=card.payload,
                )
                for score, card in scored[: self.config.candidate_pool]
            ],
            selected=selected,
            dynamic_k=limit,
            token_budget_used=used,
        )


__all__ = ["TeacherRetrievalConfig", "TeacherRetriever", "MODE_KINDS"]