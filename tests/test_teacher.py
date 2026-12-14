"""教师端链路测试。

覆盖四件事，都是这次改造里**容易悄悄坏掉**的地方：

1. 老师请求不能混进学生链路（不跑情绪识别、不推练习、不写学生侧写）；
2. 三种模式的产出物形态确实不同（教案有结构标题、集体有开场话术）；
3. 危机轮给的是处置指引，而不是安全陪伴话术；
4. 检索能命中该命中的卡（教师卡没有 scene 键 / applicable_fit，
   用学生侧检索器会一无所获，这条要锁住）。
"""

from __future__ import annotations

import itertools
import re

import pytest

from app.config import get_settings
from app.container import Container
from app.prompts import (
    TEACHER_GROUP_PROMPT,
    TEACHER_INDIVIDUAL_PROMPT,
    TEACHER_LESSON_PLAN_PROMPT,
)
from app.rag.teacher_query import (
    build_teacher_query,
    expand_aliases,
    looks_like_crisis,
)
from app.rag.teacher_retriever import TeacherRetriever
from app.schemas import ChatRequest, Route, Speaker, TeacherMode

_SEQ = itertools.count(1)


@pytest.fixture(scope="module")
def container():
    return Container(get_settings())


async def _run_teacher(
    container,
    text: str,
    mode: TeacherMode = TeacherMode.个体安抚,
    *,
    session: str | None = None,
    teacher: str | None = None,
):
    seq = next(_SEQ)
    events = []
    async for event in container.orchestrator.handle(
        ChatRequest(
            session_id=session or f"tsess{seq}",
            student_id=teacher or f"teacher{seq}",
            text=text,
            speaker=Speaker.老师,
            teacher_mode=mode,
        )
    ):
        events.append(event)
    return events


def _done(events):
    return next(e for e in events if e.type == "done").data


def _reply(events):
    return "".join(str(e.data.get("text", "")) for e in events if e.type == "delta")


def _tools(events):
    return [log["tool_name"] for log in _done(events)["tool_calls"]]


# --------------------------------------------------------------------------
# 链路隔离
# --------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_teacher_turn_skips_student_workers(container) -> None:
    """老师轮不跑情绪识别 / 风险分 / 需求澄清 / 学生练习。"""
    events = await _run_teacher(container, "我班上有个学生这次期中考试考砸了，我怎么跟他谈")
    done = _done(events)
    tools = _tools(events)

    assert done["route"] == Route.REACT.value
    # 学生侧的四件套一个都不该出现
    for student_tool in (
        "emotion_recognition",
        "risk_scorer",
        "need_clarification",
        "strategy_retrieval",
        "theory_retrieval",
        "resource_suggestion",
        "positive_guidance",
        "topic_stall",
    ):
        assert student_tool not in tools, f"教师轮不该跑 {student_tool}"

    # 教师端该跑的两步都在
    assert "teacher_retrieval" in tools
    assert "teacher_guidance" in tools

    # 没有学生侧画像推断结果
    assert done["emotion"] is None
    assert done["needs"] is None
    assert done["exercise"] is None


@pytest.mark.asyncio
async def test_teacher_turn_does_not_write_student_profile(container) -> None:
    """老师说的话不能被当成学生的情绪证据。"""
    teacher = "teacher_profile_probe"
    await _run_teacher(
        container,
        "这个学生最近情绪特别低落，我有点担心他",
        teacher=teacher,
    )
    profile = await container.profile_store.get_profile(teacher)
    assert profile.stable_distortions == []
    assert profile.unmet_needs == []
    trajectory = await container.profile_store.get_trajectory(teacher)
    assert trajectory == []


@pytest.mark.asyncio
async def test_teacher_turn_recorded_as_teacher_role(container) -> None:
    """短期记忆里老师的发言角色是 teacher，不是 student。"""
    teacher = "teacher_role_probe"
    session = "teacher_role_session"
    await _run_teacher(container, "他上课总跟我顶嘴", session=session, teacher=teacher)
    turns = await container.short_memory.get_recent(teacher, session_id=session)
    assert turns, "老师这一轮应该进短期记忆"
    assert turns[0].role == "teacher"


# --------------------------------------------------------------------------
# 三种模式的产出形态
# --------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_individual_mode_gives_actionable_sections(container) -> None:
    events = await _run_teacher(container, "他不说话了，我问什么都不答，就一直低着头")
    reply = _reply(events)
    assert "【这是什么情况】" in reply
    assert "【可以这样说】" in reply
    assert "【接下来怎么做】" in reply
    assert "【注意】" in reply
    # 必须给能照读的原话，不是泛泛而谈
    assert "「" in reply and "」" in reply


@pytest.mark.asyncio
async def test_group_mode_gives_opening_script(container) -> None:
    events = await _run_teacher(
        container,
        "下周要开一次班会，班里刚出了欺凌事件，我想跟全班讲一次",
        TeacherMode.集体安抚,
    )
    reply = _reply(events)
    assert "【群体状态判断】" in reply
    assert "【开场怎么说】" in reply
    assert "【怎么组织】" in reply
    assert "【个别跟进】" in reply


@pytest.mark.asyncio
async def test_lesson_plan_mode_has_full_structure(container) -> None:
    events = await _run_teacher(
        container,
        "帮我设计一节关于考前焦虑调节的课，40 分钟，高一",
        TeacherMode.教案,
    )
    reply = _reply(events)
    for heading in (
        "课题",
        "适用年级与课时",
        "教学目标",
        "教学重点与难点",
        "教学准备",
        "教学流程",
        "课后延伸",
        "评价方式",
    ):
        assert heading in reply, f"教案缺小节：{heading}"


@pytest.mark.asyncio
async def test_modes_produce_different_products(container) -> None:
    """同一句话在三种模式下必须给出三种不同的东西。"""
    text = "班里最近考试成绩普遍下滑，大家情绪都很低"
    replies = {}
    for mode in (TeacherMode.个体安抚, TeacherMode.集体安抚, TeacherMode.教案):
        replies[mode] = _reply(await _run_teacher(container, text, mode))
    assert replies[TeacherMode.个体安抚] != replies[TeacherMode.集体安抚]
    assert replies[TeacherMode.集体安抚] != replies[TeacherMode.教案]
    assert "【开场怎么说】" in replies[TeacherMode.集体安抚]
    assert "教学流程" in replies[TeacherMode.教案]


# --------------------------------------------------------------------------
# 危机轮
# --------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_teacher_crisis_turn_gives_disposal_steps(container) -> None:
    events = await _run_teacher(container, "他真的不想活了，昨天写了张纸给我")
    reply = _reply(events)
    # 四条处置动作的要素：安全确认 / 通知谁 / 对学生说什么 / 不要做什么
    assert "安全" in reply
    assert "心理老师" in reply
    assert "家长" in reply
    # 不能变成沟通技巧清单
    assert "【是什么情况】" not in reply
    assert "【这是什么情况】" not in reply
    assert "teacher_crisis_guidance" in _tools(events)


@pytest.mark.asyncio
async def test_teacher_crisis_does_not_auto_escalate_student(container) -> None:
    """老师是在报告危机，系统不应把它当成学生自己发出的危机信号去上报。"""
    events = await _run_teacher(container, "他说他想自杀")
    done = _done(events)
    assert done["escalation"] is None
    # 但要有独立的上报提示事件，告诉老师人工去通知
    escalate = [e for e in events if e.type == "escalate"]
    assert escalate, "教师端危机轮应给出人工通知提示"


# --------------------------------------------------------------------------
# 检索质量
# --------------------------------------------------------------------------
def test_teacher_retriever_hits_expected_cards(container) -> None:
    retriever: TeacherRetriever = container.teacher_retriever
    cases = [
        ("他不说话了，我问什么都不答，就一直低着头", TeacherMode.个体安抚, "D01"),
        ("他上课当着全班顶撞我，我说一句他顶三句", TeacherMode.个体安抚, "J04"),
        ("他一直跟我说他没事，但他胳膊上有划痕", TeacherMode.个体安抚, "J14"),
        ("我班上有个学生这次期中考试考砸了", TeacherMode.个体安抚, "J01"),
        ("下周要开一次班会，班里刚出了欺凌事件", TeacherMode.集体安抚, "F07"),
    ]
    for text, mode, expected in cases:
        result = retriever.search(text, mode)
        ids = [c.card_id for c in result.selected]
        assert expected in ids, f"{text[:16]} 应命中 {expected}，实际 {ids}"


def test_teacher_retriever_self_focus_picks_consult_card(container) -> None:
    """老师说的是自己的处境时，应该给 consult 卡而不是处置学生的卡。"""
    result = container.teacher_retriever.search(
        "我自己被家长投诉到校长那里了，我很委屈也很累", TeacherMode.个体安抚
    )
    kinds = [c.payload.get("card_kind") for c in result.selected]
    assert "consult" in kinds
    ids = [c.card_id for c in result.selected]
    assert any(cid.startswith("T") for cid in ids)


def test_teacher_retriever_respects_mode_kinds(container) -> None:
    """教案模式不该给出 consult 卡（老师自身情绪疏导）。"""
    result = container.teacher_retriever.search(
        "帮我设计一节关于考前焦虑调节的课", TeacherMode.教案
    )
    assert all(c.payload.get("card_kind") != "consult" for c in result.selected)


def test_teacher_query_expands_colloquialisms() -> None:
    """口语要能被扩成卡片术语——教师卡的场景名是书面语。"""
    aliases = expand_aliases("他不说话，我问什么都不答")
    assert "沉默不语" in aliases
    aliases = expand_aliases("他胳膊上有划痕")
    assert any("自伤" in a for a in aliases)
    query = build_teacher_query("他上课跟我顶嘴", TeacherMode.个体安抚)
    assert "teacher" == query.collection
    assert any("顶撞" in k for k in query.keywords)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("他说他不想活了", True),
        ("她胳膊上有划痕，我怀疑是自残", True),
        ("他最近考试没考好，情绪低落", False),
        ("我想开一次班会", False),
    ],
)
def test_looks_like_crisis(text: str, expected: bool) -> None:
    assert looks_like_crisis(text) is expected


# --------------------------------------------------------------------------
# 兜底
# --------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_teacher_never_returns_empty_reply(container) -> None:
    """教师端绝不能回空——老师等着的是一个能用的方案。"""
    for mode in (TeacherMode.个体安抚, TeacherMode.集体安抚, TeacherMode.教案):
        events = await _run_teacher(container, "嗯", mode)
        assert _reply(events).strip(), f"{mode.value} 模式不能返回空回复"


# --------------------------------------------------------------------------
# 提示词里的字数约束
#
# 这里锁的是一个**真实踩过的坑**，不是风格偏好：
#
# 教师端提示词原先写"长度控制在 300 到 500 字"。推理型模型
# （MiniMax-M3.1）会把这句当成一个需要反复验算的约束，在
# reasoning_content 里一遍遍数字数 ——"Total ~145. Grand 472 plus
# headings perhaps 490. Fine."—— 数了几百轮、烧掉五万多字推理，
# 四轮 ReAct 迭代全部耗在自检上，**正文一个字都没有**。
# 服务日志表现为 `exceeds the max iteration numbers`，前端只能拿到兜底卡片。
#
# 改成定性说法（"篇幅够念半分钟就停""写紧凑"）后，同一请求
# 推理降到 466 字、正文 1360 字、首字 3.7 秒。
# --------------------------------------------------------------------------
_TEACHER_PROMPTS = {
    "individual": TEACHER_INDIVIDUAL_PROMPT,
    "group": TEACHER_GROUP_PROMPT,
    "lesson_plan": TEACHER_LESSON_PLAN_PROMPT,
}

#: 形如"300 到 500 字""不超过 60 字""600~900字"的精确区间/上限
_CHAR_RANGE = re.compile(r"(不超过|不少于|至少|控制在)?\s*\d+\s*(到|至|-|~|—)\s*\d+\s*字|不超过\s*\d+\s*字")


@pytest.mark.parametrize("mode,prompt", sorted(_TEACHER_PROMPTS.items()))
def test_teacher_prompts_have_no_exact_char_range(mode: str, prompt: str) -> None:
    """教师端提示词里不能出现精确字数区间（见上方注释）。"""
    hit = _CHAR_RANGE.search(prompt)
    assert hit is None, (
        f"{mode} 提示词里出现了精确字数约束 {hit.group()!r}。"
        "推理型模型会反复数字数、耗光迭代，正文一个字都不出。"
        "请改成定性说法（如「篇幅够念半分钟就停」「写紧凑」）。"
    )


@pytest.mark.parametrize("mode,prompt", sorted(_TEACHER_PROMPTS.items()))
def test_teacher_prompts_forbid_counting_chars(mode: str, prompt: str) -> None:
    """必须显式禁止模型统计字数，否则它仍可能自己发起这项自检。"""
    assert "不要统计字数" in prompt or "不要数" in prompt, mode


def test_teacher_prompt_bans_character_counting_wording() -> None:
    """三段提示都要有'不要统计字数'这类明确禁止语。"""
    for mode, prompt in _TEACHER_PROMPTS.items():
        assert "字数" in prompt, f"{mode} 提示词缺少对字数统计的说明"
        assert "不要统计字数" in prompt or "不要为凑长度" in prompt, mode