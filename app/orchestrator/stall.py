"""话题停滞检测与自然转折。

**要解决的问题**：学生可能连续多轮围绕同一件事反复说，越说越陷。此时继续
"接住情绪 + 追问细节"会把对话钉死在这件事上；一味给方法又变成说教。真正需要
的是——识别"出不来"，然后把话头**自然地**引开一档。

**为什么不再加一个 LLM Worker（C3）**：

* "是否在打转"是**可测的**：相邻轮学生原话的语义相似度就是信号。用 embedding
  算相似度比让模型主观判断更稳定、更便宜、可解释，而且**不增加一次 LLM 往返**
  —— 那会把首字延迟直接抬高数秒，在本项目里不可接受。
* "转折"不是一个独立动作，而是**在现有引导回复里加一段约束**。所以它的产物
  是一段注入 Prompt 的提示，不是一次单独调用。

**三层判据（全部满足才触发）**：

1. **轮次**：同一话题至少延续 ``stall_min_rounds`` 轮（默认 4）；
2. **相似度**：窗口内相邻轮**平均**相似度过线，且最后一对不低于阈值的 90%
   （平均抗表述抖动，末对防"刚换话题就被转折"）；
3. **例外闸门**：情绪正在恶化、或处于转折冷却期时**不触发**。

设计取向是**宁可漏判也不误判**：在别人正说到痛处时硬转折，比不转折伤害大得多。

**已知局限**：冷却状态存在进程内，多 worker 部署时各进程各算各的，同一学生
可能被不同进程轮流转折。当前单进程 uvicorn 下无影响；水平扩容时需把状态外移
到 Redis（与短期记忆同一套键前缀）。
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

from app.prompts import STALL_TRANSITION_HINT
from app.schemas import EmotionResult, NeedResult, ProfileSummary, StallSignal, Turn

logger = logging.getLogger(__name__)

#: 不同 embedding 后端的相似度阈值默认值。
#:
#: 由 ``scripts/calibrate_stall_threshold.py`` 在真实学生原话上实测得出
#: （same 12 对 / diff 10 对，取自 data/psych_companion.db）：
#:
#: * **bge-m3**：same 中位 0.665（p10 0.601）、diff 中位 0.493（p90 0.614）。
#:   取 **0.58** 而非 0.62：端到端回放里有真实同题窗口落在 0.605（相邻 0.623 /
#:   0.577 / 0.614，学生连续四轮绕同桌矛盾），0.62 会把它整段漏掉。同题窗口实测
#:   落在 0.60~0.66，而降阈值带来的风险由另两道约束吸收——窗口取**均值**（单对
#:   噪声相互抵消）、末对接**阈值 90% 的下限**（刚换话题就挡住）。
#: * **hashing**：same 中位 0.114、diff 中位 0.108，两组分布**完全重合**。
#:   它是字面哈希，没有语义能力，拿来判"是否同一件事"只会输出噪声。
#:   因此**不提供默认阈值**：未显式配置时该后端下功能自动关闭。
_DEFAULT_THRESHOLD_BY_EMBEDDER: dict[str, float] = {
    "bge-m3": 0.58,
}

#: 剥掉标点与空白后做字符 n-gram（中文没有空格分词，2-gram 足够稳）
_PUNCT = re.compile(r"[\s，。！？、；：,.!?;:~…\-—_\"'“”‘’()（）\[\]【】]+")


def _char_ngrams(text: str, n: int = 2) -> set[str]:
    clean = _PUNCT.sub("", text or "")
    if len(clean) < n:
        return {clean} if clean else set()
    return {clean[i : i + n] for i in range(len(clean) - n + 1)}


def _char_jaccard(a: str, b: str) -> float:
    """字符 2-gram Jaccard：零依赖兜底，embedding 不可用时用。"""
    sa, sb = _char_ngrams(a), _char_ngrams(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


@dataclass
class _StudentStallState:
    """按学生维度的轮次与冷却状态。"""

    round_index: int = 0
    last_transition_round: int = 0
    transition_count: int = 0
    last_seen: float = field(default_factory=time.time)


class TopicStallDetector:
    """话题停滞检测器。"""

    name = "topic_stall"

    def __init__(self, settings, *, embedder=None) -> None:
        self.settings = settings
        self.embedder = embedder
        self._states: dict[str, _StudentStallState] = {}
        #: 文本 md5 → 向量。历史原话每轮都会重新参与比较，不缓存的话每轮
        #: 都要把最近几条重编一遍，白白吃掉几十到几百毫秒的首字延迟。
        self._vec_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._cache_cap = 2048

    # ------------------------------------------------------------------
    async def detect(
        self,
        *,
        student_id: str,
        recent_turns: list[Turn],
        current_text: str,
        emotion: EmotionResult | None = None,
        needs: NeedResult | None = None,
        profile: ProfileSummary | None = None,
    ) -> StallSignal:
        """判定本轮是否处于"同一话题打转"，并在命中且未被抑制时给出转折提示。"""
        s = self.settings
        state = self._state(student_id)
        # 轮次计数放在所有闸门之前：即使功能关闭或历史不足，轮次也要推进，
        # 否则冷却期永远算不出来。
        state.round_index += 1

        if not s.stall_enabled:
            return StallSignal(suppressed_reason="话题转折功能已关闭")

        threshold = self._threshold()
        if threshold is None:
            # 当前向量后端（如字面哈希）没有语义能力，算出来的相似度是噪声。
            # 与其用一个编造的阈值制造误判，不如明确关闭并留下可排查的原因。
            return StallSignal(
                suppressed_reason=(
                    f"向量后端 {getattr(self.embedder, 'name', 'unknown')} 无法判断语义重复，"
                    "请改用语义 embedding（EMBEDDING_BACKEND=bge）或显式配置阈值"
                )
            )

        texts = [
            t.content.strip() for t in recent_turns if t.role == "student" and t.content.strip()
        ]
        if current_text and current_text.strip():
            texts.append(current_text.strip())
        window = max(2, int(s.stall_window))
        texts = texts[-window:]

        if len(texts) < int(s.stall_min_rounds):
            return StallSignal(rounds=len(texts), method="insufficient_history")

        # 编码是同步阻塞调用（bge 在 CPU 上编码短句约几十毫秒），放到线程里跑，
        # 不占事件循环 —— 本服务是单进程 asyncio，阻塞它等于所有请求一起卡住。
        sims, method = await asyncio.to_thread(self._pairwise_similarities, texts)

        # 判定用两个条件，缺一不可：
        #
        # 1. **窗口内平均相似度**过线——这一条抗抖动。真实对话里同一件事也有
        #    表述起伏（实测四轮同题相邻相似度是 0.650 / 0.704 / 0.569），
        #    要求"每一对都过线"会让一个 0.569 把整段判废。
        # 2. **最后一对**（当前轮 vs 上一轮）不能偏离太多——这一条防"刚换话题
        #    就被转折"。只放宽 10%（``* 0.9``），够吸收措辞波动，挡得住真换台。
        mean_sim = float(np.mean(sims)) if sims else 0.0
        last_sim = sims[-1] if sims else 0.0
        candidate = mean_sim >= threshold and last_sim >= threshold * 0.9

        # 未触发时仍报告"从末尾往回数连续几轮同题"，便于排查
        streak = 0
        for value in reversed(sims):
            if value >= threshold:
                streak += 1
            else:
                break
        rounds = len(texts) if candidate else streak + 1

        signal = StallSignal(
            rounds=rounds,
            similarity=round(mean_sim, 3),
            method=method,
        )

        if not candidate:
            return signal

        # 闸门 1：冷却期。刚转过一轮又立刻转，学生只会觉得你在敷衍。
        if state.last_transition_round > 0:
            since = state.round_index - state.last_transition_round
            if since < int(s.stall_cooldown_rounds):
                signal.suppressed_reason = f"冷却期（距上次转折 {since} 轮）"
                return signal

        # 闸门 2：情绪正在恶化时不转折 —— 此刻他需要被接住，不是被带走。
        if self._emotion_worsening(emotion, profile):
            signal.suppressed_reason = "情绪正在恶化，先接住"
            return signal

        angle = self._pick_angle(profile, needs)
        signal.stalled = True
        signal.angle = angle
        signal.hint = STALL_TRANSITION_HINT.format(
            rounds=rounds,
            similarity=mean_sim,
            angle=angle,
        )
        state.last_transition_round = state.round_index
        state.transition_count += 1
        logger.info(
            "判定话题停滞：学生 %s 连续 %d 轮同题，平均相似度 %.2f（%s）",
            student_id,
            rounds,
            mean_sim,
            method,
        )
        return signal

    # ------------------------------------------------------------------
    def _threshold(self) -> float | None:
        """相似度阈值；返回 None 表示当前后端不具备语义区分能力。"""
        configured = self.settings.stall_similarity_threshold
        if configured is not None:
            return float(configured)
        name = getattr(self.embedder, "name", "") if self.embedder else ""
        return _DEFAULT_THRESHOLD_BY_EMBEDDER.get(name)

    def _pairwise_similarities(self, texts: list[str]) -> tuple[list[float], str]:
        """相邻轮相似度；embedding 失败时降级字符 n-gram（C4 降级要求）。"""
        encoded = self._embed_cached(texts)
        if encoded is not None:
            vecs, method = encoded
            sims: list[float] = []
            for i in range(len(vecs) - 1):
                a, b = vecs[i], vecs[i + 1]
                denom = float(np.linalg.norm(a) * np.linalg.norm(b))
                sims.append(float(np.dot(a, b) / denom) if denom > 0 else 0.0)
            return sims, method
        return [_char_jaccard(texts[i], texts[i + 1]) for i in range(len(texts) - 1)], "char_ngram"

    def _embed_cached(self, texts: list[str]) -> tuple[np.ndarray, str] | None:
        """按文本哈希命中缓存，只对新增文本做一次批量编码。"""
        if self.embedder is None:
            return None
        try:
            keys = [hashlib.md5(t.encode("utf-8")).hexdigest() for t in texts]
            missing: list[str] = []
            missing_keys: list[str] = []
            for text, key in zip(texts, keys):
                if key not in self._vec_cache:
                    missing.append(text)
                    missing_keys.append(key)
            if missing:
                fresh = np.asarray(self.embedder.embed_many(missing), dtype=np.float32)
                for key, vec in zip(missing_keys, fresh):
                    self._vec_cache[key] = vec
                    self._vec_cache.move_to_end(key)
                while len(self._vec_cache) > self._cache_cap:
                    self._vec_cache.popitem(last=False)
            # 缓存命中要刷新 LRU 位置，否则热点文本会被新文本挤掉
            for key in keys:
                self._vec_cache.move_to_end(key)
            mat = np.vstack([self._vec_cache[key] for key in keys])
            return mat, getattr(self.embedder, "name", "embedding")
        except Exception as exc:  # noqa: BLE001 - 任何编码失败都要降级而不是中断对话
            logger.warning("话题停滞检测降级为字符相似度：%s", exc)
            return None

    @staticmethod
    def _emotion_worsening(
        emotion: EmotionResult | None, profile: ProfileSummary | None
    ) -> bool:
        """本轮情绪是否出现**急性抬升**。

        判"恶化"要的是"比自己的基线整整高出一档"（gap ≥ 1.0），而不是缓慢漂移。
        一开始用 0.5，结果学生在 4 分高原上停两三轮、基线以 0.3 的步长慢慢追，
        gap 长期卡在 0.5 附近，闸门会一直拦着不转折——那就变成了"永远不转"。
        """
        if emotion is None or profile is None:
            return False
        ema = float(getattr(profile, "intensity_ema", 0.0) or 0.0)
        if ema <= 0.0:
            # 没有历史基线就没法谈"恶化"，不要拿 0 基线把每一轮都判成恶化
            return False
        return emotion.intensity >= 4 and emotion.intensity - ema >= 1.0

    @staticmethod
    def _pick_angle(profile: ProfileSummary | None, needs: NeedResult | None) -> str:
        """选一个具体的转折切口。

        刻意**不用**升学目标做切口：打转的场景常常正是学业受挫，拿目标切入等于
        在伤口上追问。只用两类安全素材——学生自己的品格优势、以及当下的日常小事。
        """
        strengths = list(getattr(profile, "strengths", []) or []) if profile else []
        if strengths:
            strength = strengths[0]
            return f"他的一项优势「{strength}」——最近有没有哪件小事让这项优势露出来"
        return "今天里一件跟这件事无关的小事，比如吃了什么、昨晚睡得怎么样、路上看到什么"

    # ------------------------------------------------------------------
    def _state(self, student_id: str) -> _StudentStallState:
        self._evict_expired()
        state = self._states.get(student_id)
        if state is None:
            state = _StudentStallState()
            self._states[student_id] = state
        state.last_seen = time.time()
        return state

    def _evict_expired(self) -> None:
        ttl = int(self.settings.stall_state_ttl_seconds)
        if ttl <= 0:
            return
        now = time.time()
        dead = [key for key, value in self._states.items() if now - value.last_seen > ttl]
        for key in dead:
            self._states.pop(key, None)


__all__ = ["TopicStallDetector"]
