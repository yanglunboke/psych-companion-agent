"""话题停滞检测与转折提示测试。

用可控制的假向量器把"相似度"变成确定值，避免依赖 bge 模型加载：
「考试」类文本 → [1,0]，「打球」类文本 → [0,1]，余弦只有 1.0 / 0.0 两种，
判定边界清楚，失败时能一眼看出是哪道闸门出错。
"""

from __future__ import annotations

import numpy as np
import pytest

from app.config import Settings
from app.orchestrator.stall import TopicStallDetector
from app.prompts import build_user_message
from app.schemas import CauseDomain, EmotionResult, ProfileSummary, Turn


class TopicEmbedder:
    """把文本映射到两维单位向量的假向量器。"""

    name = "fake-topic"
    calibrated_min_score = None
    needs_warmup = False

    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self.mapping = mapping
        self.calls = 0

    def embed(self, text: str) -> np.ndarray:
        self.calls += 1
        vec = np.asarray(self.mapping.get(text, [0.0, 0.0]), dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def embed_many(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self.embed(t) for t in texts]) if texts else np.zeros((0, 2), np.float32)


def _settings(**overrides) -> Settings:
    base = dict(
        stall_enabled=True,
        stall_min_rounds=4,
        stall_window=6,
        stall_cooldown_rounds=4,
        stall_similarity_threshold=0.6,
        stall_state_ttl_seconds=7200,
    )
    base.update(overrides)
    return Settings(**base)


def _student_turns(*texts: str) -> list[Turn]:
    return [Turn(role="student", content=t, ts=float(i)) for i, t in enumerate(texts)]


SAME_TOPIC = {
    "这次月考又考砸了": [1.0, 0.0],
    "我真的觉得自己学不好数学": [1.0, 0.0],
    "再怎么努力成绩还是上不去": [1.0, 0.0],
    "我怕我以后都这样了": [1.0, 0.0],
    "是不是我这辈子就这样了": [1.0, 0.0],
}
OTHER_TOPIC = {
    "周末约了同学去打球": [0.0, 1.0],
    "刚才食堂的饭挺好吃": [0.0, 1.0],
}


@pytest.mark.asyncio
async def test_stall_detected_when_same_topic_repeats() -> None:
    """连续 4 轮同一件事 → 判定打转并给出转折提示。"""
    embedder = TopicEmbedder({**SAME_TOPIC, **OTHER_TOPIC})
    detector = TopicStallDetector(_settings(), embedder=embedder)

    signal = await detector.detect(
        student_id="s001",
        recent_turns=_student_turns("这次月考又考砸了", "我真的觉得自己学不好数学", "再怎么努力成绩还是上不去"),
        current_text="我怕我以后都这样了",
    )

    assert signal.stalled is True
    assert signal.rounds == 4
    assert signal.similarity == pytest.approx(1.0)
    assert signal.hint
    assert "话题停滞提醒" in signal.hint
    # 提示里必须带上轮次，模型才知道"已经不是第一次了"
    assert "连续 4 轮" in signal.hint


@pytest.mark.asyncio
async def test_no_stall_when_topic_changes() -> None:
    """话题切换 → 不触发，且 rounds 归位到当前话题的连续段。"""
    embedder = TopicEmbedder({**SAME_TOPIC, **OTHER_TOPIC})
    detector = TopicStallDetector(_settings(), embedder=embedder)

    signal = await detector.detect(
        student_id="s002",
        recent_turns=_student_turns("这次月考又考砸了", "这次月考又考砸了", "这次月考又考砸了"),
        current_text="周末约了同学去打球",
    )

    assert signal.stalled is False
    assert signal.rounds == 1
    assert signal.suppressed_reason == ""


@pytest.mark.asyncio
async def test_cooldown_suppresses_second_transition() -> None:
    """转折之后冷却期内不再转折，避免每轮都在换话题。"""
    embedder = TopicEmbedder({**SAME_TOPIC, **OTHER_TOPIC})
    detector = TopicStallDetector(_settings(), embedder=embedder)
    turns = _student_turns(
        "这次月考又考砸了", "我真的觉得自己学不好数学", "再怎么努力成绩还是上不去"
    )

    first = await detector.detect(
        student_id="s003", recent_turns=turns, current_text="我怕我以后都这样了"
    )
    assert first.stalled is True

    # 下一轮仍在说同一件事：命中判据，但应被冷却期拦下
    second = await detector.detect(
        student_id="s003",
        recent_turns=[*turns, Turn(role="student", content="我怕我以后都这样了", ts=9.0)],
        current_text="是不是我这辈子就这样了",
    )
    assert second.stalled is False
    assert "冷却期" in second.suppressed_reason


@pytest.mark.asyncio
async def test_emotion_worsening_suppresses_transition() -> None:
    """情绪明显往上冲时不转折——此刻该接住而不是带走。"""
    embedder = TopicEmbedder({**SAME_TOPIC, **OTHER_TOPIC})
    detector = TopicStallDetector(_settings(), embedder=embedder)
    emotion = EmotionResult(
        emotion_type="沮丧",
        intensity=5,
        cause_domain=CauseDomain.学业,
        risk_score=0.2,
    )
    profile = ProfileSummary(student_id="s004", intensity_ema=2.0)

    signal = await detector.detect(
        student_id="s004",
        recent_turns=_student_turns("这次月考又考砸了", "我真的觉得自己学不好数学", "再怎么努力成绩还是上不去"),
        current_text="我怕我以后都这样了",
        emotion=emotion,
        profile=profile,
    )

    assert signal.stalled is False
    assert "情绪正在恶化" in signal.suppressed_reason


@pytest.mark.asyncio
async def test_emotion_plateau_does_not_block_forever() -> None:
    """情绪停在高原（比基线高一点但没再冲）不应一直拦住转折。"""
    embedder = TopicEmbedder(SAME_TOPIC)
    detector = TopicStallDetector(_settings(), embedder=embedder)
    emotion = EmotionResult(
        emotion_type="沮丧", intensity=4, cause_domain=CauseDomain.学业, risk_score=0.2
    )
    # 基线 3.3，本轮 4.0：gap 0.7，属于高原不是急性抬升
    profile = ProfileSummary(student_id="s004b", intensity_ema=3.3)

    signal = await detector.detect(
        student_id="s004b",
        recent_turns=_student_turns("这次月考又考砸了", "我真的觉得自己学不好数学", "再怎么努力成绩还是上不去"),
        current_text="我怕我以后都这样了",
        emotion=emotion,
        profile=profile,
    )

    assert signal.stalled is True


@pytest.mark.asyncio
async def test_insufficient_history_returns_reason() -> None:
    """轮次不够时明确标注原因，而不是静默返回 False。"""
    detector = TopicStallDetector(_settings(), embedder=TopicEmbedder(SAME_TOPIC))

    signal = await detector.detect(
        student_id="s005",
        recent_turns=_student_turns("这次月考又考砸了"),
        current_text="我真的觉得自己学不好数学",
    )

    assert signal.stalled is False
    assert signal.method == "insufficient_history"


@pytest.mark.asyncio
async def test_degrades_to_char_ngram_when_embedder_fails() -> None:
    """向量器抛错时降级字符相似度，对话不中断（C4 降级要求）。"""

    class BrokenEmbedder:
        name = "broken"
        needs_warmup = False

        def embed_many(self, texts):
            raise RuntimeError("模型不可用")

    detector = TopicStallDetector(_settings(), embedder=BrokenEmbedder())

    signal = await detector.detect(
        student_id="s006",
        recent_turns=_student_turns(
            "这次月考又考砸了", "这次月考又考砸了", "这次月考又考砸了"
        ),
        current_text="这次月考又考砸了",
    )

    assert signal.method == "char_ngram"
    assert signal.stalled is True


@pytest.mark.asyncio
async def test_middle_dip_still_triggers() -> None:
    """中间一轮表述有起伏（0.56，低于阈值）不应把整段判废——平均仍过线就该转。"""
    # 余弦 0.56 对应 2 维单位向量 [0.56, 0.8285]
    embedder = TopicEmbedder(
        {
            "这次月考又考砸了": [1.0, 0.0],
            "我真的觉得自己学不好数学": [1.0, 0.0],
            "再怎么努力成绩还是上不去": [1.0, 0.0],
            "我怕我以后都这样了": [0.56, 0.8285],
        }
    )
    detector = TopicStallDetector(_settings(), embedder=embedder)

    signal = await detector.detect(
        student_id="s009",
        recent_turns=_student_turns("这次月考又考砸了", "我真的觉得自己学不好数学", "再怎么努力成绩还是上不去"),
        current_text="我怕我以后都这样了",
    )

    assert signal.stalled is True
    assert signal.similarity == pytest.approx(0.853, abs=0.01)


@pytest.mark.asyncio
async def test_last_pair_drifting_blocks_transition() -> None:
    """平均分够、但当前轮明显跑偏时不该转折——他已经在往外走了。"""
    embedder = TopicEmbedder(
        {
            "这次月考又考砸了": [1.0, 0.0],
            "我真的觉得自己学不好数学": [1.0, 0.0],
            "再怎么努力成绩还是上不去": [1.0, 0.0],
            "刚才食堂的饭挺好吃": [0.4, 0.9165],
        }
    )
    detector = TopicStallDetector(_settings(), embedder=embedder)

    signal = await detector.detect(
        student_id="s010",
        recent_turns=_student_turns("这次月考又考砸了", "我真的觉得自己学不好数学", "再怎么努力成绩还是上不去"),
        current_text="刚才食堂的饭挺好吃",
    )

    assert signal.stalled is False


@pytest.mark.asyncio
async def test_disabled_switch_short_circuits() -> None:
    """总开关关闭时不判定、不提提示。"""
    detector = TopicStallDetector(_settings(stall_enabled=False), embedder=TopicEmbedder(SAME_TOPIC))

    signal = await detector.detect(
        student_id="s007",
        recent_turns=_student_turns("这次月考又考砸了", "这次月考又考砸了", "这次月考又考砸了"),
        current_text="这次月考又考砸了",
    )

    assert signal.stalled is False
    assert signal.hint == ""
    assert "已关闭" in signal.suppressed_reason


@pytest.mark.asyncio
async def test_lexical_backend_auto_disabled_without_explicit_threshold() -> None:
    """字面哈希后端没有语义能力：未显式配阈值时应明确关闭，而不是用噪声阈值乱判。"""

    class LexicalEmbedder:
        name = "hashing"
        needs_warmup = False

        def embed_many(self, texts):
            return np.vstack([np.eye(4)[hash(t) % 4] for t in texts])

    detector = TopicStallDetector(
        _settings(stall_similarity_threshold=None), embedder=LexicalEmbedder()
    )

    signal = await detector.detect(
        student_id="s008",
        recent_turns=_student_turns("这次月考又考砸了", "这次月考又考砸了", "这次月考又考砸了"),
        current_text="这次月考又考砸了",
    )

    assert signal.stalled is False
    assert "无法判断语义重复" in signal.suppressed_reason


def test_stall_hint_lands_at_end_of_user_message() -> None:
    """转折提示必须是用户消息的最后一块，不被检索卡等材料冲淡。"""
    hint = "【话题停滞提醒 v1】请转折。"
    message = build_user_message(
        text="我怕我以后都这样了",
        recent_turns=_student_turns("这次月考又考砸了"),
        stall_hint=hint,
    )

    assert "【本轮特别要求】" in message
    assert message.rstrip().endswith(hint)


def test_user_message_unchanged_without_stall_hint() -> None:
    """没触发转折时，用户消息里不应出现任何停滞相关内容。"""
    message = build_user_message(text="今天天气不错")

    assert "本轮特别要求" not in message
    assert "话题停滞" not in message
