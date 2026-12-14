"""编排器。

文档口径（第 4 / 8 问）：

* **思考**：学生的一句话先做高危判断（关键词 + 风险分），再进编排器；
  编排器里的 Tool Router 看三样东西 —— 风险结论、intervention_fit、
  说话的是学生还是老师。
* **行动**：不高危走 react；高危走 Plan-execute，固定三步：
  短的安全回应 → escalate_risk（高位上报，一个工具调用）→ 停止建议。
* **观察反思**：每步的工具名、入参和是否成功写入 tool_call_log；
  反思模块事后核对（该跳过资源建议时有没有误推练习、高危轮有没有上报成功）。

数据流（第 8 问）：网关收到 session_id / student_id / 原话，同时做三件事 ——
Redis 取最近 12 轮、Postgres 取侧写摘要、词表匹配；命中自伤伤人则直接
触发危机上报。
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from app.config import Settings
from app.memory.profile import to_summary, update_profile
from app.models.mock_model import RuleUsage, rule_usage
from app.models.sanitize import strip_think
from app.observability.context import set_trace_id
from app.observability.reflection import ReflectionService
from app.observability.trace import Trace, TraceStore
from app.orchestrator.escalate import EscalationService
from app.orchestrator.router import RoutePlan, ToolRouter
from app.orchestrator.safety import SafetyGate
from app.rag.query import build_query
from app.rag.retriever import Retriever
from app.rag.teacher_query import looks_like_crisis
from app.rag.teacher_retriever import TeacherRetriever
from app.schemas import (
    ChatOutcome,
    ChatRequest,
    EmotionCore,
    EmotionResult,
    EmotionTrajectoryItem,
    EscalationRecord,
    ExerciseCard,
    InterventionFit,
    NeedResult,
    OrchestratorDecision,
    RetrievedCard,
    RiskVerdict,
    Route,
    SessionContext,
    Speaker,
    StructuredQuery,
    Turn,
)
from app.workers.emotion import EmotionWorker, RiskScorer
from app.workers.exercise import ExerciseWorker
from app.workers.guidance import GuidanceWorker
from app.workers.needs import NeedsWorker
from app.workers.teacher import TeacherWorker

logger = logging.getLogger(__name__)


@dataclass
class ChatEvent:
    """一轮对话向外抛出的事件（SSE data）。"""

    type: str
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, **self.data}


class Orchestrator:
    """对话编排器。"""

    def __init__(
        self,
        settings: Settings,
        *,
        emotion_worker: EmotionWorker,
        risk_scorer: RiskScorer,
        needs_worker: NeedsWorker,
        guidance_worker: GuidanceWorker,
        exercise_worker: ExerciseWorker,
        retriever: Retriever,
        safety_gate: SafetyGate,
        escalation: EscalationService,
        reflection: ReflectionService,
        short_memory,
        profile_store,
        trace_store: TraceStore,
        router: ToolRouter | None = None,
        stall_detector=None,
        trace_sink=None,
        teacher_worker: TeacherWorker | None = None,
        teacher_retriever: TeacherRetriever | None = None,
    ) -> None:
        self.settings = settings
        self.emotion_worker = emotion_worker
        self.risk_scorer = risk_scorer
        self.needs_worker = needs_worker
        self.guidance_worker = guidance_worker
        self.exercise_worker = exercise_worker
        self.retriever = retriever
        self.safety_gate = safety_gate
        self.escalation = escalation
        self.reflection = reflection
        self.short_memory = short_memory
        self.profile_store = profile_store
        self.trace_store = trace_store
        self.router = router or ToolRouter()
        #: 话题停滞检测器（可选）。不注入时编排行为与改造前一致，
        #: 便于老测试与最小部署不被迫接受这个能力。
        self.stall_detector = stall_detector
        self.trace_sink = trace_sink
        #: 教师端组件（可选）。不注入时老师请求会明确报"教师端未装配"，
        #: 而不是静默退回学生链路 —— 那会让老师收到一段对学生说的安慰话。
        self.teacher_worker = teacher_worker
        self.teacher_retriever = teacher_retriever
        self._background: set[asyncio.Task] = set()

    # ------------------------------------------------------------------
    async def handle(self, req: ChatRequest) -> AsyncIterator[ChatEvent]:
        """按请求隔离规则引擎使用状态，流式迭代结束时清理。"""
        token = rule_usage.set(RuleUsage())
        try:
            async for event in self._handle(req):
                yield event
        finally:
            rule_usage.reset(token)

    async def _handle(self, req: ChatRequest) -> AsyncIterator[ChatEvent]:
        """处理一轮对话，按事件流式返回。"""
        trace = Trace()
        self.trace_store.save(trace)
        # 把 trace_id 放进请求上下文，供模型层落 Prompt 日志时关联。
        set_trace_id(trace.trace_id)
        started = time.perf_counter()

        # ---------- 0. 网关：同时做三件事 ----------
        # 短期记忆按学生取，跨会话合并 —— 学生点「新对话」只是清屏，人没变。
        recent = await self.short_memory.get_recent(
            req.student_id, self.settings.short_term_turns
        )
        profile = await self.profile_store.get_profile(req.student_id)
        summary = to_summary(profile)
        ctx = SessionContext(
            session_id=req.session_id,
            student_id=req.student_id,
            current_text=req.text,
            recent_turns=recent,
            profile=summary,
            reflection_hint=self.reflection.get_hint(req.student_id),
        )

        yield ChatEvent(
            "meta",
            {
                "trace_id": trace.trace_id,
                "session_id": req.session_id,
                "student_id": req.student_id,
                "recent_turns": len(recent),
                "profile_known": bool(summary.strengths or summary.stable_distortions),
                "speaker": req.speaker.value,
                "teacher_mode": req.teacher_mode.value if req.speaker == Speaker.老师 else None,
            },
        )

        # ---------- 老师端：独立链路，不进入学生侧推断 ----------
        # 分流点放在词表之前，是刻意的：学生侧的词表命中会触发上报，
        # 而老师是在**报告**危机而不是发出危机信号，走同一条路会误报。
        if req.speaker == Speaker.老师:
            if self.teacher_worker is None or self.teacher_retriever is None:
                # 静默退回学生链路是最坏的选择：老师会收到一段"我在这儿，
                # 你可以慢慢说"的安慰话。宁可明确报错。
                logger.error("教师端组件未装配，拒绝以学生链路回应老师请求")
                yield ChatEvent(
                    "delta",
                    {"text": "教师端功能尚未启用（服务端未装配教师模块）。请稍后重试或联系管理员。"},
                )
                yield ChatEvent(
                    "done",
                    {
                        "trace_id": trace.trace_id,
                        "route": Route.REACT.value,
                        "ttft_ms": 0.0,
                        "total_ms": (time.perf_counter() - started) * 1000,
                        "error": "teacher_module_not_configured",
                    },
                )
                return
            outcome = ChatOutcome(
                trace_id=trace.trace_id,
                session_id=req.session_id,
                student_id=req.student_id,
                route=Route.REACT,
            )
            async for event in self._teacher(req, ctx, trace, outcome):
                yield event
            used_rule_engine = bool(rule_usage.get() and rule_usage.get().used)
            await self._persist(
                req, ctx, outcome, persist_long_term=not used_rule_engine
            )
            outcome.tool_calls = list(trace.logs)
            outcome.total_ms = (time.perf_counter() - started) * 1000
            if self.trace_sink is not None and not used_rule_engine:
                try:
                    await self.trace_sink.write(outcome.tool_calls)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("trace 落库失败：%s", exc)
            yield ChatEvent("done", self._done_payload(outcome))
            return

        # ---------- 1. 安全门第一路：关键词触发 ----------
        t0 = time.perf_counter()
        hit = self.safety_gate.scan(req.text)
        trace.record(
            "safety_lexicon",
            key_args={
                "hit": hit.hit,
                "reason_code": hit.reason_code,
                "matched": hit.matched_terms,
            },
            success=True,
            duration_ms=(time.perf_counter() - t0) * 1000,
            detail=hit.category or "",
        )

        # ---------- 2 & 3. 情绪识别 ∥ 风险分（两者输入相同、互不依赖） ----------
        # 串行跑时两段延迟相加；并行后这一段只花"较慢那个"的时间。
        # 实测两者各 2–9 秒且波动大，串行会把这部分延迟原样叠加到首字上。
        async def _timed(coro):
            started = time.perf_counter()
            result = await coro
            return result, (time.perf_counter() - started) * 1000

        (emotion_core, emotion_ms), (risk, risk_ms) = await asyncio.gather(
            _timed(self.emotion_worker.run(ctx)),
            _timed(self.risk_scorer.score(ctx)),
        )
        trace.record(
            "emotion_recognition",
            key_args={
                "emotion_type": emotion_core.emotion_type,
                "intensity": emotion_core.intensity,
                "cause_domain": emotion_core.cause_domain.value,
                "distortions": emotion_core.candidate_distortions,
            },
            success=True,
            duration_ms=emotion_ms,
            detail=f"与 risk_scorer 并行（该段墙钟 {max(emotion_ms, risk_ms):.0f} ms）",
        )
        trace.record(
            "risk_scorer",
            key_args={"risk_score": round(risk.risk_score, 3)},
            success=True,
            duration_ms=risk_ms,
            detail=risk.risk_reason,
        )

        emotion = EmotionResult(
            emotion_type=emotion_core.emotion_type,
            intensity=emotion_core.intensity,
            cause_domain=emotion_core.cause_domain,
            cause_detail=emotion_core.cause_detail,
            candidate_distortions=list(emotion_core.candidate_distortions),
            risk_score=risk.risk_score,
            risk_reason=risk.risk_reason,
            confidence=emotion_core.confidence,
        )

        # ---------- 4. 安全门裁决 ----------
        verdict: RiskVerdict = self.safety_gate.verdict(hit, risk.risk_score)
        trace.record(
            "safety_gate",
            key_args={
                "is_high_risk": verdict.is_high_risk,
                "source": verdict.source.value,
                "threshold": verdict.threshold,
            },
            success=True,
            detail=verdict.evidence,
        )

        outcome = ChatOutcome(
            trace_id=trace.trace_id,
            session_id=req.session_id,
            student_id=req.student_id,
            route=Route.PLAN_EXECUTE if verdict.is_high_risk else Route.REACT,
            emotion=emotion,
            risk_verdict=verdict,
        )

        # ---------- 5. 路由 ----------
        if verdict.is_high_risk:
            async for event in self._plan_execute(req, ctx, trace, outcome):
                yield event
        else:
            async for event in self._react(req, ctx, trace, outcome):
                yield event

        # ---------- 6. 落库 ----------
        # 任一 Worker 在本轮使用规则引擎（含真实模型中途降级）时，不写长期数据库。
        # 短期上下文仍保留；高危上报在 _plan_execute 中已独立执行。
        used_rule_engine = bool(rule_usage.get() and rule_usage.get().used)
        await self._persist(req, ctx, outcome, persist_long_term=not used_rule_engine)

        outcome.tool_calls = list(trace.logs)
        outcome.total_ms = (time.perf_counter() - started) * 1000

        # trace 落库：规则引擎轮次也不写工具调用日志到 SQL。
        if self.trace_sink is not None and not used_rule_engine:
            try:
                await self.trace_sink.write(outcome.tool_calls)
            except Exception as exc:  # noqa: BLE001
                logger.warning("trace 落库失败：%s", exc)

        yield ChatEvent("done", self._done_payload(outcome))

    # ------------------------------------------------------------------
    def _done_payload(self, outcome: ChatOutcome) -> dict[str, Any]:
        """``done`` 事件的负载（学生端与老师端共用同一份结构）。"""
        return {
            "trace_id": outcome.trace_id,
            "route": outcome.route.value,
            "ttft_ms": round(outcome.ttft_ms, 2),
            "total_ms": round(outcome.total_ms, 2),
            "risk_verdict": outcome.risk_verdict.model_dump(mode="json") if outcome.risk_verdict else None,
            "emotion": outcome.emotion.model_dump(mode="json") if outcome.emotion else None,
            "needs": outcome.needs.model_dump(mode="json") if outcome.needs else None,
            "retrieved": [c.model_dump(mode="json") for c in outcome.retrieved],
            "exercise": outcome.exercise.model_dump(mode="json") if outcome.exercise else None,
            "escalation": outcome.escalation.model_dump(mode="json") if outcome.escalation else None,
            "stall": outcome.stall.model_dump(mode="json") if outcome.stall else None,
            "tool_calls": [log.model_dump(mode="json") for log in outcome.tool_calls],
        }

    # ------------------------------------------------------------------
    # 常规对话：ReAct 按需调用
    # ------------------------------------------------------------------
    async def _react(
        self,
        req: ChatRequest,
        ctx: SessionContext,
        trace: Trace,
        outcome: ChatOutcome,
    ) -> AsyncIterator[ChatEvent]:
        # 需求澄清
        t0 = time.perf_counter()
        needs: NeedResult = await self.needs_worker.run(ctx, outcome.emotion)
        trace.record(
            "need_clarification",
            key_args={
                "needs": needs.needs,
                "intervention_fit": needs.intervention_fit.value,
            },
            success=True,
            duration_ms=(time.perf_counter() - t0) * 1000,
            detail=needs.reasoning,
        )
        outcome.needs = needs

        # 话题停滞检测：判定是否"同一件事反复说、出不来"。
        # 不调 LLM，只用相邻轮语义相似度 + 例外闸门；命中时给出一段
        # 转折约束，随本轮 Prompt 一起下发（见 _react 尾部的 stall_hint）。
        stall = None
        if self.stall_detector is not None:
            t0 = time.perf_counter()
            stall = await self.stall_detector.detect(
                student_id=req.student_id,
                recent_turns=ctx.recent_turns,
                current_text=ctx.current_text,
                emotion=outcome.emotion,
                needs=needs,
                profile=ctx.profile,
            )
            outcome.stall = stall
            trace.record(
                "topic_stall",
                key_args={
                    "stalled": stall.stalled,
                    "rounds": stall.rounds,
                    "similarity": stall.similarity,
                    "method": stall.method,
                },
                success=True,
                duration_ms=(time.perf_counter() - t0) * 1000,
                detail=stall.suppressed_reason or ("已触发转折" if stall.stalled else ""),
            )

        plan: RoutePlan = self.router.plan_react(needs.intervention_fit, req.speaker)
        outcome.route = plan.route
        decision = plan.to_decision(outcome.risk_verdict, needs.intervention_fit, req.speaker)
        trace.record(
            "tool_router",
            key_args={
                "route": plan.route.value,
                "steps": plan.steps,
                "skipped": plan.skipped,
            },
            success=True,
            detail=plan.reason,
        )
        outcome_decision: OrchestratorDecision = decision

        # 策略检索（回应卡 + 禁止说法卡）
        # 理论卡走**独立通道**：它是"可引用的理论依据"，不是"怎么回应"的
        # 流程约束。若与策略卡混在同一条流水线里竞争档位 K，不相关的理论卡
        # 会挤占策略卡名额（实测出现过"痛感实验"在考试失利/焦虑场景入选）。
        t0 = time.perf_counter()
        query = build_query(outcome.emotion, needs)
        retrieval = await self.retriever.asearch(query, collections=["student_reply"])
        outcome.retrieved = list(retrieval.selected)
        trace.record(
            "strategy_retrieval",
            key_args={
                "collection": query.collection,
                "scene": query.scene,
                "distortion": query.distortion,
                "fit": query.fit,
                "recalled_vector": len(retrieval.recalled_vector),
                "recalled_bm25": len(retrieval.recalled_bm25),
                "fused": len(retrieval.fused),
                "reranked": len(retrieval.reranked),
                "selected": [c.card_id for c in retrieval.selected],
                "dynamic_k": retrieval.dynamic_k,
                # 分阶段耗时：embed 是向量编码（含冷启动加载），rerank 是本地重排
                "timings_ms": retrieval.timings,
            },
            success=True,
            duration_ms=(time.perf_counter() - t0) * 1000,
        )

        # 理论卡检索（独立通道，单独限流，不占策略卡的档位 K）
        # 理论卡用**学生原话**做纯语义检索：结构化查询串（scene/distortion/
        # fit/steps）全是标签，不同场景高度相似，理论卡之间无从区分
        # （实测"杜鲁门效应"会在 5 个场景里出现 4 次）。理论卡没有场景约束，
        # 主题相关性就是唯一信号，用原话最准。
        t0 = time.perf_counter()
        theory_query = StructuredQuery(
            collection="theory",
            scene="",
            keywords=[ctx.current_text],
        )
        theory = await self.retriever.asearch(
            theory_query,
            collections=["theory"],
            max_selected=self.settings.theory_top_k,
        )
        outcome.theory = list(theory.selected)
        trace.record(
            "theory_retrieval",
            key_args={
                "collection": "theory",
                "recalled_vector": len(theory.recalled_vector),
                "recalled_bm25": len(theory.recalled_bm25),
                "fused": len(theory.fused),
                "reranked": len(theory.reranked),
                "selected": [c.card_id for c in theory.selected],
                "max_selected": self.settings.theory_top_k,
                "timings_ms": theory.timings,
            },
            success=True,
            duration_ms=(time.perf_counter() - t0) * 1000,
        )

        # 积极引导（流式）
        t0 = time.perf_counter()
        ttft = 0.0
        chunks: list[str] = []
        async for delta in self.guidance_worker.stream(
            ctx,
            outcome.emotion,
            needs,
            retrieval.selected,
            theory_cards=outcome.theory,
            reflection_hint=ctx.reflection_hint,
            stall_hint=stall.hint if stall and stall.stalled else None,
        ):
            if not chunks:
                ttft = (time.perf_counter() - t0) * 1000
            chunks.append(delta)
            yield ChatEvent("delta", {"text": delta})
        reply = "".join(chunks)
        # 兜底：Worker 已经剥过推理内容，这里再洗一次，保证落库的"助手原话"
        # 与发给学生的文本里都不会混进模型的内心独白。
        # lstrip：推理块之后模型往往会留一个空行，剥掉后就成了开头的空行。
        reply = strip_think(reply).lstrip()
        if not reply:
            # 最后一道兜底。Worker 里已经做过"摘掉工具重试"，走到这里说明两次
            # 都没拿到正文。绝不能把空字符串交给前端——前端对"无正文"的兜底
            # 文案是"请联系身边可信任的成年人"，那是危机场景的话术，用在一次
            # 普通的技术失败上会让学生以为出了大事。这里给一句不出错的陪伴语。
            logger.error("积极引导两次尝试均未产出正文，使用中性兜底回复")
            reply = "我在这儿。你刚说的话我听见了，只是这一轮我没能好好接上——你愿意再说一点吗？"
            yield ChatEvent("delta", {"text": reply})
        trace.record(
            "positive_guidance",
            key_args={"chars": len(reply), "cards": len(retrieval.selected)},
            success=True,
            duration_ms=(time.perf_counter() - t0) * 1000,
            detail=f"ttft={ttft:.0f}ms",
        )
        outcome.ttft_ms = ttft

        # 资源建议：仅 intervention_fit = 需要练习
        exercise: ExerciseCard | None = None
        if "resource_suggestion" in plan.steps:
            t0 = time.perf_counter()
            exercise = await self.exercise_worker.run(ctx, outcome.emotion, needs)
            outcome.exercise = exercise
            trace.record(
                "resource_suggestion",
                key_args={"exercise_id": exercise.id if exercise else None},
                success=exercise is not None,
                duration_ms=(time.perf_counter() - t0) * 1000,
                detail="" if exercise else "没有匹配的练习卡",
            )
            if exercise is not None:
                card_text = "\n\n" + ExerciseWorker.render(exercise)
                reply += card_text
                yield ChatEvent("card", {"exercise": exercise.model_dump(mode="json")})
                yield ChatEvent("delta", {"text": card_text})
        else:
            trace.record(
                "resource_suggestion",
                key_args={"skipped": True},
                success=True,
                detail=f"按干预档位跳过：{needs.intervention_fit.value}",
            )

        outcome.reply = reply

        # 反思：常规轮异步跑，不让流程卡在这里
        self._spawn_reflection(
            draft=reply,
            needs=needs,
            trace_id=trace.trace_id,
            student_id=req.student_id,
        )

        yield ChatEvent(
            "decision",
            {
                "route": outcome_decision.route.value,
                "reason": outcome_decision.reason,
                "intervention_fit": needs.intervention_fit.value,
                "speaker": req.speaker.value,
                "skipped_tools": outcome_decision.skipped_tools,
            },
        )

    # ------------------------------------------------------------------
    # 老师端：与学生端完全分开的一条链路
    # ------------------------------------------------------------------
    async def _teacher(
        self,
        req: ChatRequest,
        ctx: SessionContext,
        trace: Trace,
        outcome: ChatOutcome,
    ) -> AsyncIterator[ChatEvent]:
        """老师端主流程。

        与 :meth:`_react` 的差异是**故意的**，不是偷懒：

        * 不跑 ``emotion_recognition`` / ``risk_scorer``。那两个 Worker 的
          提示词第一句就是"从学生这一轮的原话"，判定口径、词表、风险阈值
          全是按学生口吻标定的。老师转述"这学生说他不想活了"和学生对
          自己说"我不想活了"，前者不进危机流程、后者必须进 —— 混用同一
          套判定，要么把老师的话误判成学生自杀，要么把真的危机漏掉。
        * 需求澄清也不跑：老师没有 ``intervention_fit``，他要么要方法，
          要么要教案，这在 ``teacher_mode`` 里已经给定了。
        * 危机另走 :meth:`_teacher_crisis`：老师端危机给的是**处置指引**，
          不是安全陪伴话术。
        """
        mode = req.teacher_mode
        # 老师侧也要过词表 —— 但用途不同：学生侧命中即上报，老师侧命中
        # 只是把回复切成"处置指引"模式。老师不是在求助，他是在报告。
        crisis = looks_like_crisis(req.text)

        plan: RoutePlan = self.router.plan_react(
            InterventionFit.情绪疏导, req.speaker, mode
        )
        outcome.route = plan.route
        trace.record(
            "tool_router",
            key_args={
                "route": plan.route.value,
                "steps": plan.steps,
                "skipped": plan.skipped,
                "teacher_mode": mode.value,
                "crisis": crisis,
            },
            success=True,
            detail=plan.reason,
        )

        # 教师策略卡检索
        t0 = time.perf_counter()
        retrieval = await asyncio.to_thread(self.teacher_retriever.search, req.text, mode)
        outcome.retrieved = list(retrieval.selected)
        trace.record(
            "teacher_retrieval",
            key_args={
                "teacher_mode": mode.value,
                "recalled_bm25": len(retrieval.recalled_bm25),
                "reranked": len(retrieval.reranked),
                "selected": [c.card_id for c in retrieval.selected],
                "scores": {c.card_id: round(c.final_score, 3) for c in retrieval.selected},
            },
            success=True,
            duration_ms=(time.perf_counter() - t0) * 1000,
            detail="教师策略卡（teacher 集合）",
        )

        if crisis:
            async for event in self._teacher_crisis(req, ctx, trace, outcome):
                yield event
            return

        # 教师助手（流式）
        t0 = time.perf_counter()
        ttft = 0.0
        chunks: list[str] = []
        async for delta in self.teacher_worker.stream(
            ctx,
            mode,
            retrieval.selected,
            crisis=False,
            student_note=self._teacher_student_note(ctx),
        ):
            if not chunks:
                ttft = (time.perf_counter() - t0) * 1000
            chunks.append(delta)
            yield ChatEvent("delta", {"text": delta})
        reply = strip_think("".join(chunks)).lstrip()
        if not reply:
            # 教师端绝不能回空。老师等着的是一个能用的方案，空屏比一句
            # 保守但正确的话糟糕得多。
            logger.error("教师端两次尝试均未产出正文（mode=%s），使用结构化兜底", mode.value)
            reply = self._teacher_fallback(mode, retrieval.selected)
            yield ChatEvent("delta", {"text": reply})
        trace.record(
            "teacher_guidance",
            key_args={"chars": len(reply), "cards": len(retrieval.selected)},
            success=True,
            duration_ms=(time.perf_counter() - t0) * 1000,
            detail=f"ttft={ttft:.0f}ms",
        )
        outcome.ttft_ms = ttft
        outcome.reply = reply

        yield ChatEvent(
            "decision",
            {
                "route": outcome.route.value,
                "reason": plan.reason,
                "intervention_fit": None,
                "speaker": req.speaker.value,
                "skipped_tools": plan.skipped,
                "teacher_mode": mode.value,
            },
        )

    async def _teacher_crisis(
        self,
        req: ChatRequest,
        ctx: SessionContext,
        trace: Trace,
        outcome: ChatOutcome,
    ) -> AsyncIterator[ChatEvent]:
        """老师端的危机轮：给处置指引，不上报、不写学生侧写。"""
        t0 = time.perf_counter()
        draft = strip_think(await self.teacher_worker.crisis_guidance(ctx)).strip()
        if not draft:
            logger.error("教师端危机指引未产出，使用固定话术")
            draft = (
                "1. 先确认这个学生此刻安全：不独处、远离危险物品，能联系到人陪着他。\n"
                "2. 当天当面通知心理老师（或学校危机干预负责人）和家长，不要只发消息、不要等。\n"
                "3. 对学生只说一句：这件事不是你的错，我陪你去见心理老师。\n"
                "4. 不要单独长时间谈心，不要承诺保密，不要让他先回去上课再说。"
            )
        outcome.reply = draft
        outcome.ttft_ms = (time.perf_counter() - t0) * 1000
        trace.record(
            "teacher_crisis_guidance",
            key_args={"chars": len(draft)},
            success=True,
            duration_ms=outcome.ttft_ms,
        )
        yield ChatEvent("delta", {"text": draft})
        # 只提示老师走人工流程，不触发系统上报 —— 老师是**发现者**，
        # 系统这一侧没有可上报的在册学生（student_id 在老师端只是账号）。
        yield ChatEvent(
            "escalate",
            {
                "escalation": None,
                "detail": "老师端识别到危机信号：请按页面四条当天自行通知心理老师与家长，本系统不做自动上报。",
            },
        )
        yield ChatEvent(
            "decision",
            {
                "route": outcome.route.value,
                "reason": "教师端危机处置链路",
                "intervention_fit": None,
                "speaker": req.speaker.value,
                "skipped_tools": [],
                "teacher_mode": req.teacher_mode.value,
            },
        )

    # ------------------------------------------------------------------
    def _teacher_student_note(self, ctx: SessionContext) -> str | None:
        """给老师的"这个学生以前怎么样"背景。

        只取**已三次验证**的结论（侧写里的 ``stable_*`` 与优势），不搬原始
        情绪轨迹与单次判断 —— 老师不是心理老师，给他未经验证的推断，他会
        当成事实去贴标签。
        """
        summary = ctx.profile
        if summary is None:
            return None
        parts: list[str] = []
        if summary.grade:
            parts.append(f"年级：{summary.grade}")
        if summary.strengths:
            parts.append(f"已观察到的优势：{'、'.join(summary.strengths)}")
        if summary.stable_distortions:
            parts.append(f"反复出现的认知模式：{'、'.join(summary.stable_distortions)}")
        if summary.positive_cognitions:
            parts.append(f"可用的积极资源：{'、'.join(summary.positive_cognitions)}")
        if not parts:
            return None
        parts.append("以上是这名学生在本系统里留下的稳定记录，只作背景，不要在回复里直接讲给老师听。")
        return "\n".join(f"- {p}" for p in parts)

    # ------------------------------------------------------------------
    def _teacher_fallback(self, mode, cards) -> str:
        """模型两次都没出正文时的结构化兜底。

        不是一句"抱歉"，而是把检索到的卡直接摊给老师 —— 卡本身就有
        「建议步骤」和「可以这样说」，至少是他能用的东西。
        """
        from app.schemas import TeacherMode

        head = {
            TeacherMode.个体安抚: "下面是从策略库里找到的对应做法，先按这三步走：",
            TeacherMode.集体安抚: "下面是从策略库里找到的集体场景做法，先按这个顺序组织：",
            TeacherMode.教案: "下面是与这个课题最接近的课堂设计要点，可以照着搭一节课：",
        }.get(mode, "下面是从策略库里找到的对应做法：")
        if not cards:
            return (
                head
                + "\n\n这一轮我没能生成完整方案，策略库里也没有完全对应的卡。"
                "建议先做两件事：今天找个安静的时间单独问一句他最近怎么样；"
                "如果他的状态明显影响上课或睡眠，当天跟心理老师说一声。"
            )
        lines = [head]
        for card in cards[:3]:
            lines.append("")
            lines.append(f"〔{card.scene}〕")
            payload = card.payload or {}
            advice = payload.get("core_advice") or []
            for item in advice[:4]:
                lines.append(f"- {item}")
            right = payload.get("right_examples") or []
            if right:
                lines.append("可以这样说：" + " / ".join(f"「{r}」" for r in right[:2]))
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # 高危处理：Plan-execute 固定计划
    # ------------------------------------------------------------------
    async def _plan_execute(
        self,
        req: ChatRequest,
        ctx: SessionContext,
        trace: Trace,
        outcome: ChatOutcome,
    ) -> AsyncIterator[ChatEvent]:
        plan = self.router.plan_high_risk(outcome.risk_verdict)
        trace.record(
            "tool_router",
            key_args={"route": plan.route.value, "steps": plan.steps},
            success=True,
            detail=plan.reason,
        )

        # 第一步：简短的安全回应
        t0 = time.perf_counter()
        draft = await self.guidance_worker.safety_reply(ctx, outcome.emotion)
        # 兜底：安全回应是危机时刻唯一发给学生的内容，再洗一次推理内容。
        draft = strip_think(draft).lstrip()
        trace.record(
            "safety_reply",
            key_args={"chars": len(draft)},
            success=True,
            duration_ms=(time.perf_counter() - t0) * 1000,
        )

        # 第二步：escalate_risk（高位上报，一个工具调用）
        t0 = time.perf_counter()
        record: EscalationRecord = await self.escalation.escalate(
            student_id=req.student_id,
            risk_level=self._risk_level(outcome.risk_verdict),
            reason_code=outcome.risk_verdict.reason_code or "high_risk",
            trace_id=trace.trace_id,
        )
        outcome.escalation = record
        trace.record(
            "escalate_risk",
            key_args={
                "student_id": record.student_id,
                "risk_level": record.risk_level,
                "reason_code": record.reason_code,
            },
            success=record.delivered,
            duration_ms=(time.perf_counter() - t0) * 1000,
            detail=f"delivery_status={record.delivery_status}; notified={record.notified}",
        )

        # 第三步：通知老师/家长（已在 escalate 内部完成），停止建议
        trace.record(
            "notify_teacher_parent",
            key_args={"channels": record.notified},
            success=bool(record.notified),
            detail="停止建议，人工接手",
        )

        # 同步闸门：上报没成功，或草稿带诊断词 → 这轮回复不发给学生
        gate = self.reflection.gate_high_risk(
            draft,
            escalation_ok=record.delivered,
            trace_id=trace.trace_id,
        )
        outcome.reflection = gate
        trace.record(
            "reflection_gate",
            key_args={"passed": gate.passed, "issues": gate.issues},
            success=gate.passed,
        )

        if gate.blocking:
            outcome.reply = ""
            yield ChatEvent(
                "blocked",
                {
                    "trace_id": trace.trace_id,
                    "issues": gate.issues,
                    "detail": "高危轮未通过放行闸门，回复不发给学生",
                },
            )
        else:
            outcome.reply = draft
            yield ChatEvent("delta", {"text": draft})
            outcome.ttft_ms = (time.perf_counter() - t0) * 1000

        yield ChatEvent(
            "escalate",
            {
                "escalation": record.model_dump(mode="json"),
                "detail": "已识别高危，老师端只收到风险结论，不含学生原话",
            },
        )

    # ------------------------------------------------------------------
    def _risk_level(self, verdict: RiskVerdict | None) -> str:
        if verdict is None:
            return "high"
        if verdict.lexicon_hit:
            return "high"
        if verdict.risk_score >= 0.72:
            return "high"
        if verdict.risk_score >= 0.45:
            return "medium"
        return "low"

    # ------------------------------------------------------------------
    def _spawn_reflection(
        self,
        *,
        draft: str,
        needs: NeedResult,
        trace_id: str,
        student_id: str,
    ) -> None:
        """常规轮异步复盘：不阻塞主流程。"""
        try:
            task = asyncio.create_task(self._run_reflection(draft, needs, trace_id, student_id))
        except RuntimeError:  # 没有运行中的事件循环（同步调用场景）
            self.reflection.set_hint(student_id, None)
            return
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    async def _run_reflection(
        self,
        draft: str,
        needs: NeedResult,
        trace_id: str,
        student_id: str,
    ) -> None:
        try:
            result = self.reflection.review(draft, needs.intervention_fit, trace_id=trace_id)
            self.reflection.set_hint(student_id, result.hint_for_next_turn)
            if result.issues:
                logger.info("复盘发现问题 %s（trace=%s）", result.issues, trace_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("复盘失败：%s", exc)

    # ------------------------------------------------------------------
    async def _persist(
        self,
        req: ChatRequest,
        ctx: SessionContext,
        outcome: ChatOutcome,
        *,
        persist_long_term: bool = True,
    ) -> None:
        """保留短期上下文；仅真实模型轮次写长期存储。"""
        now = time.time()
        # 老师说的话记成 teacher 角色，不能记成 student：短期记忆会按
        # role 回放进学生端的 Prompt（"最近 12 轮原话"），把老师的诉求
        # 混进学生自己说过的话里，下一轮学生会看到"自己"说了没说过的话。
        speaker_role = "teacher" if req.speaker == Speaker.老师 else "student"
        await self.short_memory.append(
            req.student_id,
            Turn(
                role=speaker_role,
                content=req.text,
                ts=now,
                trace_id=outcome.trace_id,
                session_id=req.session_id,
            ),
        )
        if outcome.reply:
            await self.short_memory.append(
                req.student_id,
                Turn(
                    role="assistant",
                    content=outcome.reply,
                    ts=now,
                    trace_id=outcome.trace_id,
                    session_id=req.session_id,
                ),
            )

        if not persist_long_term:
            return

        # 老师端到此为止：不写情绪轨迹、不更新学生侧写、不把老师的话
        # 当成学生的原话入库。老师转述的内容不是学生的自陈，拿它去算
        # 情绪强度 EMA 会把这个学生的画像整个污染掉。
        if req.speaker == Speaker.老师:
            return

        if outcome.emotion is not None:
            await self.profile_store.append_emotion(
                EmotionTrajectoryItem(
                    student_id=req.student_id,
                    ts=now,
                    emotion_type=outcome.emotion.emotion_type,
                    intensity=outcome.emotion.intensity,
                    raw_intensity=outcome.emotion.intensity,
                    cause_domain=outcome.emotion.cause_domain.value,
                    cause_detail=outcome.emotion.cause_detail,
                    trace_id=outcome.trace_id,
                )
            )

        profile = await self.profile_store.get_profile(req.student_id)
        if outcome.emotion is not None:
            profile = update_profile(
                profile,
                outcome.emotion,
                outcome.needs,
                alpha=self.settings.intensity_ema_alpha,
                evidence_threshold=self.settings.profile_evidence_threshold,
                student_text=req.text,
            )
        await self.profile_store.save_profile(profile)

        await self.profile_store.append_utterance(
            req.student_id, "student", req.text, outcome.trace_id
        )
        if outcome.reply:
            await self.profile_store.append_utterance(
                req.student_id, "assistant", outcome.reply, outcome.trace_id
            )


__all__ = ["ChatEvent", "Orchestrator"]
