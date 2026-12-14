"""提示词与提示构造。

``build_user_message`` 是唯一的上下文拼装入口：把「12 轮原话 + 侧写摘要 +
情绪 JSON + 检索到的卡」四样东西同时塞进用户消息 —— 既给人看的可读部分，
也给规则模型用的 ``<<CTX>>`` JSON 块。
"""

from __future__ import annotations

import json
from typing import Any, Sequence

from app.prompts.templates import (
    EMOTION_SYSTEM_PROMPT,
    GUIDANCE_SYSTEM_PROMPT,
    NEEDS_SYSTEM_PROMPT,
    RISK_SYSTEM_PROMPT,
    SAFETY_SYSTEM_PROMPT,
    STALL_TRANSITION_HINT,
    TEACHER_CRISIS_PROMPT,
    TEACHER_GROUP_PROMPT,
    TEACHER_INDIVIDUAL_PROMPT,
    TEACHER_LESSON_PLAN_PROMPT,
)
from app.schemas import EmotionResult, NeedResult, ProfileSummary, RetrievedCard, Turn


def _dump(value: Any) -> str:
    if hasattr(value, "model_dump"):
        return json.dumps(value.model_dump(mode="json"), ensure_ascii=False, indent=2)
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)


def build_user_message(
    *,
    text: str,
    recent_turns: Sequence[Turn] = (),
    profile: ProfileSummary | None = None,
    emotion: EmotionResult | None = None,
    needs: NeedResult | None = None,
    cards: Sequence[RetrievedCard] = (),
    theory_cards: Sequence[RetrievedCard] = (),
    exercise_text: str | None = None,
    reflection_hint: str | None = None,
    stall_hint: str | None = None,
    extra: dict[str, Any] | None = None,
) -> str:
    """把本轮上下文拼成一条用户消息。"""
    ctx: dict[str, Any] = {
        "text": text,
        "recent_texts": [t.content for t in recent_turns if t.role == "student"],
        "recent_turns": [
            {"role": t.role, "content": t.content, "ts": t.ts} for t in recent_turns
        ],
        "profile": profile.model_dump(mode="json") if profile else None,
        "emotion": emotion.model_dump(mode="json") if emotion else None,
        "needs": needs.model_dump(mode="json") if needs else None,
        "cards": [
            {
                "card_id": c.card_id,
                "collection": c.collection,
                "scene": c.scene,
                "title": c.title,
                "text": c.text,
                "payload": c.payload,
                "final_score": c.final_score,
            }
            for c in cards
        ],
        "theory_cards": [
            {
                "card_id": c.card_id,
                "collection": c.collection,
                "scene": c.scene,
                "title": c.title,
                "text": c.text,
                "final_score": c.final_score,
            }
            for c in theory_cards
        ],
        "exercise_text": exercise_text,
        "reflection_hint": reflection_hint,
        "stall_hint": stall_hint,
    }
    if extra:
        ctx.update(extra)

    blocks: list[str] = []
    blocks.append("<<CTX>>")
    blocks.append(_dump(ctx))
    blocks.append("<<END>>")
    blocks.append("")
    blocks.append("【学生这一轮的原话】")
    blocks.append(text)
    if recent_turns:
        blocks.append("")
        blocks.append("【最近 12 轮原话｜仅作背景参考，不要在本轮回复中复述或主动提起】")
        for turn in recent_turns:
            role = {"student": "学生", "assistant": "陪伴助手", "teacher": "老师"}.get(
                turn.role, turn.role
            )
            blocks.append(f"{role}：{turn.content}")
    if profile is not None:
        blocks.append("")
        blocks.append(profile.to_prompt_text())
    if emotion is not None:
        blocks.append("")
        blocks.append("【情绪识别结果】")
        blocks.append(_dump(emotion))
    if needs is not None:
        blocks.append("")
        blocks.append("【需求澄清结果】")
        blocks.append(_dump(needs))
    if cards:
        blocks.append("")
        blocks.append("【本轮检索到的策略卡】")
        for card in cards:
            blocks.append(f"- {card.card_id}（{card.collection} / {card.scene}）：{card.text}")
    if theory_cards:
        blocks.append("")
        blocks.append("【可引用的心理学理论依据】")
        blocks.append(
            "以下是与本轮情绪/需求相关的积极心理学理论与研究证据。"
            "仅在与当前回复真正相关时才引用（一句话带出即可），"
            "不要堆砌、不要为了显示专业而强行引用；不相关就完全不要提。"
        )
        for card in theory_cards:
            blocks.append(f"- {card.card_id}（{card.title}）：{card.text}")
    if exercise_text:
        blocks.append("")
        blocks.append("【练习卡】")
        blocks.append(exercise_text)
    if reflection_hint:
        blocks.append("")
        blocks.append("【上一轮的复盘提醒】")
        blocks.append(reflection_hint)
    if stall_hint:
        # 放在最后：这是本轮最具体、最需要优先遵守的当轮约束，
        # 与检索卡/侧写里的长期建议不同，不应被前面的材料冲淡。
        blocks.append("")
        blocks.append("【本轮特别要求】")
        blocks.append(stall_hint)

    return "\n".join(blocks)


def build_teacher_message(
    *,
    text: str,
    mode_label: str,
    mode_goal: str,
    mode_value: str = "",
    recent_turns: Sequence[Turn] = (),
    cards: Sequence[RetrievedCard] = (),
    student_note: str | None = None,
    crisis_hint: str | None = None,
) -> str:
    """把老师端的本轮上下文拼成一条用户消息。

    与学生端的区别：

    * 老师的原话不是"学生这一轮的原话"，标题必须准确 —— 混了角色，
      模型会掉回学生端口吻，开始安慰老师而不是给方案；
    * 不带情绪识别 JSON、不带需求澄清 JSON。那些字段是给学生侧编排用的，
      喂给老师端只会让模型去分析学生情绪，而老师要的是"我该怎么做"；
    * **带卡片全文**（建议步骤 + 不要这样说 + 可以这样说）。学生端只需
      用到卡的「必须步骤」，老师端的「可以这样说」本身就是产出物的一半，
      漏掉它模型就只剩空泛建议。
    """
    blocks: list[str] = []
    blocks.append("<<CTX>>")
    blocks.append(
        _dump(
            {
                "speaker": "teacher",
                # 两个字段都给：``teacher_mode`` 是机器可读的枚举值（离线规则
                # 模型与后续审计都靠它），``teacher_mode_label`` 是给人看的中文名。
                # 只给中文名会让离线模型判不出模式。
                "teacher_mode": mode_value or mode_label,
                "teacher_mode_label": mode_label,
                "teacher_crisis": crisis_hint is not None,
                "text": text,
                "recent_turns": [
                    {"role": t.role, "content": t.content, "ts": t.ts} for t in recent_turns
                ],
                "cards": [
                    {
                        "card_id": c.card_id,
                        "scene": c.scene,
                        "title": c.title,
                        "text": c.text,
                        "payload": c.payload,
                    }
                    for c in cards
                ],
            }
        )
    )
    blocks.append("<<END>>")
    blocks.append("")
    blocks.append(f"【当前模式】{mode_label}")
    blocks.append(mode_goal)
    blocks.append("")
    blocks.append("【老师这一轮的原话】")
    blocks.append(text)

    if recent_turns:
        blocks.append("")
        blocks.append("【最近几轮对话｜仅作背景参考，不要在本轮输出里复述或罗列】")
        for turn in recent_turns:
            role = {"student": "学生", "assistant": "助手", "teacher": "老师"}.get(
                turn.role, turn.role
            )
            blocks.append(f"{role}：{turn.content}")

    if student_note:
        blocks.append("")
        blocks.append("【这名学生的既有侧写｜可作背景，不要直接讲给老师听】")
        blocks.append(student_note)

    if cards:
        blocks.append("")
        blocks.append("【本轮检索到的教师策略卡】")
        blocks.append(
            "这些卡是本轮的执行依据：先按卡的「建议步骤」落地，"
            "「可以这样说」可改写但保留原意，「不要这样说」里的说法一律不许出现。"
        )
        for card in cards:
            blocks.append("")
            blocks.append(f"〔{card.card_id}｜{card.scene}〕")
            blocks.append(card.text)
    else:
        blocks.append("")
        blocks.append("【本轮没有检索到匹配的策略卡】")
        blocks.append(
            "不要编造所谓「标准流程」。就按你的专业判断给最小可执行的建议，"
            "并在措辞上更保守：多问一句、少断言一句。"
        )

    if crisis_hint:
        blocks.append("")
        blocks.append("【本轮特别提醒】")
        blocks.append(crisis_hint)

    return "\n".join(blocks)


__all__ = [
    "EMOTION_SYSTEM_PROMPT",
    "GUIDANCE_SYSTEM_PROMPT",
    "NEEDS_SYSTEM_PROMPT",
    "RISK_SYSTEM_PROMPT",
    "SAFETY_SYSTEM_PROMPT",
    "STALL_TRANSITION_HINT",
    "TEACHER_CRISIS_PROMPT",
    "TEACHER_GROUP_PROMPT",
    "TEACHER_INDIVIDUAL_PROMPT",
    "TEACHER_LESSON_PLAN_PROMPT",
    "build_teacher_message",
    "build_user_message",
]
