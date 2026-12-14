"""教师端 Worker：把老师的诉求变成可执行的方案。

与学生端的分工完全不同：

* ``GuidanceWorker`` 说话的对象是学生，产出是**一段能被学生接住的话**，
  长度硬约束在 200 字内，语气是同龄朋友；
* :class:`TeacherWorker` 说话的对象是老师，产出是**一套老师照着就能做
  的动作**——可以照读的原话、按顺序的步骤、必须避开的说法、什么时候
  转介。它必须结构化、可以不短，但不能空泛。

三条路径对应 :class:`~app.schemas.TeacherMode` 的三个值；第四条
:meth:`TeacherWorker.crisis_guidance` 是危机兜底，不走模式。

**空回复的教训照抄学生端。** 之前 ``GuidanceWorker`` 挂上工具后，模型
反复发起工具调用、撞上 ``max_iters`` 被强制中断，一个字都没吐出来，前端
落到"请联系身边可信任的成年人"那句危机话术上。教师端这次直接不挂工具：
卡片由编排器检索好写进消息，模型没有可调用的东西，就不存在"只调工具不
说话"这条路。同理保留首跑空产出时的无工具重试，作为双保险。
"""

from __future__ import annotations

import logging
from typing import AsyncIterator, Sequence

from agentscope.event import TextBlockDeltaEvent
from agentscope.message import UserMsg

from app.models.sanitize import ThinkFilter, strip_think
from app.prompts import (
    TEACHER_CRISIS_PROMPT,
    TEACHER_GROUP_PROMPT,
    TEACHER_INDIVIDUAL_PROMPT,
    TEACHER_LESSON_PLAN_PROMPT,
    build_teacher_message,
)
from app.schemas import (
    ProfileSummary,
    RetrievedCard,
    SessionContext,
    TeacherMode,
    Turn,
)
from app.workers.base import BaseWorker

logger = logging.getLogger(__name__)

#: 模式 → (显示名, 一句话目标)。目标要写进用户消息里，让模型知道这一轮
#: 交付的是"话术与步骤"还是"一份教案"，而不是靠它从系统提示里猜。
MODE_LABELS: dict[TeacherMode, tuple[str, str]] = {
    TeacherMode.个体安抚: (
        "个体安抚",
        "老师面对的是一个具体的学生。交付物是：老师说得出嘴的原话 + 今天就能做的步骤。",
    ),
    TeacherMode.集体安抚: (
        "集体安抚",
        "老师面对的是班级或一群人。交付物是：一段能对全班讲的话 + 一个可组织的活动 + 个别跟进名单的判断标准。",
    ),
    TeacherMode.教案: (
        "教案",
        "老师要一份能直接进课堂的教案。交付物按教案结构写全，每个环节都要有可直接念的原话。",
    ),
}

#: 模式 → 系统提示
MODE_PROMPTS: dict[TeacherMode, str] = {
    TeacherMode.个体安抚: TEACHER_INDIVIDUAL_PROMPT,
    TeacherMode.集体安抚: TEACHER_GROUP_PROMPT,
    TeacherMode.教案: TEACHER_LESSON_PLAN_PROMPT,
}

#: 危机轮提示：塞进用户消息的「本轮特别提醒」，比换系统提示更稳 ——
#: 换系统提示会让模型丢掉模式结构（该给教案的给成一段处置指引）。
CRISIS_HINT = """老师转述的内容里出现了自伤、自杀、被虐待、被侵害或被威胁的信号。这一轮请把安全放在所有内容之前：

1. 【接下来怎么做】的第一条必须是"立刻确认这个学生此刻安全、不独处、远离危险物品"；
2. 第二条必须是"当天当面通知心理老师与家长，不要只发消息、不要等"；
3. 【可以这样说】只能围绕安全与陪伴，不得给沟通技巧、不得分析原因、不得判断风险等级；
4. 【注意】必须写出：不要单独长时间谈心、不要承诺保密、不要让学生先回去上课再说。

其余部分照常给，但全都让位于上面四条。"""


class TeacherWorker(BaseWorker):
    """教师端 Worker（唯一直接对老师说话的模块）。"""

    name = "teacher_guidance"
    #: 教师端不挂工具，但**不能**因此把迭代上限压到 2。实测：MiniMax 有时
    #: 第一轮只产出推理、不给正文，那一轮就消耗掉一次迭代；``max_iters=2``
    #: 只剩一次"强制收尾"的机会，收尾再被推理吃掉就直接判定超限、一个字
    #: 都不吐（服务日志里两次 ``exceeds the max iteration numbers 2``）。
    #: 给到 4 与学生端一致：正常一轮就结束，异常时也留得下收尾余量。
    max_iters = 4

    # ------------------------------------------------------------------
    async def stream(
        self,
        ctx: SessionContext,
        mode: TeacherMode,
        cards: Sequence[RetrievedCard] = (),
        *,
        crisis: bool = False,
        recent_turns: Sequence[Turn] | None = None,
        student_note: str | None = None,
    ) -> AsyncIterator[str]:
        """流式产出给老师看的回复。"""
        label, goal = MODE_LABELS[mode]
        content = build_teacher_message(
            text=ctx.current_text,
            mode_label=label,
            mode_goal=goal,
            mode_value=mode.value,
            recent_turns=recent_turns if recent_turns is not None else ctx.recent_turns,
            cards=cards,
            student_note=student_note,
            crisis_hint=CRISIS_HINT if crisis else None,
        )
        emitted = False
        async for delta in self._stream_once(content, MODE_PROMPTS[mode]):
            emitted = True
            yield delta

        if not emitted:
            # 教师端没挂工具，理论上不会出现"只调工具不说话"这条路。仍然
            # 保留一次重试：万一模型把全部额度花在推理上（推理型模型的
            # reasoning_content 与正文共享 max_tokens），重跑一次通常能好。
            logger.warning(
                "教师端首跑未产出正文（mode=%s），原样重试一次", mode.value
            )
            async for delta in self._stream_once(content, MODE_PROMPTS[mode]):
                yield delta

    # ------------------------------------------------------------------
    async def crisis_guidance(self, ctx: SessionContext) -> str:
        """危机轮的四条处置指引（非流式）。

        危机场景要的是**準确**不是**流畅**：整段拿到手再交给前端，避免
        流式过程中前半句已经到了老师屏幕上、后半句被中断。
        """
        content = build_teacher_message(
            text=ctx.current_text,
            mode_label="危机处置",
            mode_goal="不再讨论沟通技巧。只给按顺序的四条处置动作。",
            mode_value="crisis",
            recent_turns=ctx.recent_turns,
            cards=(),
            crisis_hint=CRISIS_HINT,
        )
        agent = self.build_agent(TEACHER_CRISIS_PROMPT, name="teacher_crisis")
        try:
            msg = await agent.reply(UserMsg(name="teacher", content=content))
        except Exception as exc:  # noqa: BLE001
            logger.error("教师端危机指引生成失败：%s", exc)
            return ""
        parts: list[str] = []
        for block in msg.content or []:
            text = getattr(block, "text", None)
            if not text:
                continue
            cleaned = strip_think(str(text)).strip()
            if cleaned:
                parts.append(cleaned)
        return "\n".join(parts).strip()

    # ------------------------------------------------------------------
    async def _stream_once(self, content: str, system_prompt: str) -> AsyncIterator[str]:
        """跑一次 Agent，产出老师可见正文增量。"""
        agent = self.build_agent(system_prompt)
        think_filter = ThinkFilter()
        started = False
        async for evt in agent.reply_stream(UserMsg(name="teacher", content=content)):
            # 只转发正文增量。教师端虽然不挂工具，仍要挡推理块：
            # 模型的内部分析（"这个老师可能在撒谎"）绝不能出现在老师屏幕上。
            if not isinstance(evt, TextBlockDeltaEvent):
                continue
            delta = evt.delta
            if not delta:
                continue
            clean = think_filter.feed(delta)
            if not started:
                clean = clean.lstrip()
                if not clean:
                    continue
                started = True
            if clean:
                yield clean
        tail = think_filter.flush()
        if not started:
            tail = tail.lstrip()
        if tail:
            yield tail


__all__ = ["CRISIS_HINT", "MODE_LABELS", "MODE_PROMPTS", "TeacherWorker"]