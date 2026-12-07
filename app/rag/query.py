"""结构化查询构造。

文档明确：**不用学生原句当查询**。情绪识别出来后，用结构化字段编一条查询：

    scene=exam_failure
    distortion=以偏概全
    fit=轻量引导
    steps=共情接纳、认知解离、优势强化

好处有两个：向量侧能匹配到语义相近的卡；BM25 侧能靠"以偏概全"这种
**逐字出现**的词精确命中。
"""

from __future__ import annotations

from app.schemas import EmotionCore, InterventionFit, NeedResult, StructuredQuery

#: 认知偏差 → 策略步骤
DISTORTION_STEPS: dict[str, list[str]] = {
    "以偏概全": ["认知解离", "优势强化"],
    "灾难化": ["认知解离"],
    "非黑即白": ["认知解离"],
    "过度自责": ["优势强化"],
    "读心术": ["事实澄清"],
}

#: 诱因域 + 情绪类型 → 场景标识
_SCENE_TABLE: tuple[tuple[str, str, str], ...] = (
    ("学业", "沮丧", "exam_failure"),
    ("学业", "焦虑", "exam_anxiety"),
    ("学业", "迷茫", "exam_anxiety"),
    ("人际", "委屈", "peer_conflict"),
    ("人际", "愤怒", "peer_conflict"),
    ("家庭", "委屈", "family_conflict"),
    ("家庭", "愤怒", "family_conflict"),
    ("自我", "自责", "self_doubt"),
    ("自我", "迷茫", "self_doubt"),
    ("自我", "绝望", "self_doubt"),
)

#: 诱因域兜底场景
_DOMAIN_FALLBACK = {
    "学业": "exam_failure",
    "人际": "peer_conflict",
    "家庭": "family_conflict",
    "自我": "self_doubt",
    "未知": "self_doubt",
}

#: 场景 → 补充关键词（让向量/BM25 更容易命中对应卡片）
SCENE_KEYWORDS: dict[str, list[str]] = {
    "exam_failure": ["考试失利", "学业自我否定", "考砸"],
    "exam_anxiety": ["考前焦虑", "紧张", "睡不着"],
    "exam_progress": ["考试进步", "被表扬", "考得比上次好"],
    "peer_conflict": ["同伴冲突", "被孤立", "吵架"],
    "family_conflict": ["家庭冲突", "父母", "争执"],
    "self_doubt": ["自我否定", "没用", "我很笨"],
    "loneliness": ["孤独", "没人可以说"],
    "bullying": ["校园欺凌", "起绰号", "被排挤"],
    "subject_pressure": ["选科压力", "文理分科", "选科"],
    "sports_failure": ["体育挫败", "比赛失利", "体测"],
    "appearance": ["外貌焦虑", "身材焦虑", "照镜子"],
    "friend_leaving": ["好友离别", "转学", "分开"],
    "club_competition": ["社团竞争", "名额落选", "没选上"],
    "teacher_misunderstanding": ["被老师误解", "被冤枉", "老师批评"],
    "dormitory": ["宿舍关系", "室友", "作息"],
    "parents_control": ["父母管控", "手机被收", "限制外出"],
    "procrastination": ["拖延", "时间管理", "做不完"],
    "career_confusion": ["生涯迷茫", "不知道以后想干嘛", "选科", "前途", "将来做什么"],
    "school_adaptation": ["校园适应", "转学", "新学校", "融入", "格格不入"],
    "positive_progress": ["进步", "做到了"],
    # ---- 本轮新增（S06-S29 常规场景卡）----
    "network_dependency": ["网络依赖", "手机成瘾", "停不下来", "游戏", "刷手机失控"],
    "low_mood": ["笼统低落", "说不清", "提不起劲", "烦", "崩了"],
    "anger_provoked": ["愤怒", "被冒犯", "气死", "针对我", "咽不下这口气"],
    "somatization": ["躯体化", "心慌", "胃疼", "检查正常", "胸口闷", "手抖"],
    "depressed_hopeless": ["持续低落", "无助", "没希望", "走不出来", "绝望"],
    "envy": ["嫉妒", "羡慕", "凭什么是他", "比不上", "不是滋味"],
    "guilt": ["内疚", "自责", "都怪我", "我的错", "搞砸", "如果当时"],
    "relationship_anxiety": ["关系焦虑", "不回消息", "讨厌我", "被抛下", "没安全感"],
    "social_anxiety": ["社交焦虑", "发言紧张", "脸红", "怕被笑", "上台"],
    "romance_confusion": ["青春期情感", "表白被拒", "喜欢一个人", "失恋", "早恋"],
    "being_compared": ["被比较", "别人家的孩子", "不够好", "比不上", "考第一"],
    "intergenerational_conflict": ["隔代教养", "爷爷奶奶", "管得严", "爸妈不在"],
    "parental_divorce": ["父母离异", "离婚", "跟谁", "多余的人", "新家"],
    "financial_stress": ["家庭经济压力", "条件不好", "穿名牌", "怕被看出来", "穷"],
    "bereavement": ["亲人离世", "去世", "走了", "想他", "空了一块"],
    "pet_loss": ["宠物离去", "猫死了", "狗死了", "养了好多年"],
    "breakup": ["分手", "绝交", "友谊破裂", "翻聊天记录", "回不去"],
    "transfer_farewell": ["转学离别", "离别", "舍不得", "道别", "要去新地方"],
    # ---- 危机场景（S30-S38，crisis 集合）----
    "suicidal_ideation": ["自杀", "不想活", "活着没意思", "撑不下去", "想结束"],
    "self_harm": ["自伤", "划自己", "刀片", "割腕", "伤害自己"],
    "violence_revenge": ["暴力", "报复", "打他", "带刀", "堵他"],
    "sexual_abuse": ["性侵", "被摸", "猥亵", "侵犯", "威胁我"],
    "abuse_disclosure": ["家暴", "被打", "虐待", "身上有伤", "家庭暴力"],
    "disaster_trauma": ["创伤", "噩梦", "事故", "闪回", "惊跳"],
    "chronic_bullying": ["长期被欺凌", "从小被欺负", "麻木", "没人在乎"],
    "left_behind": ["留守", "爸妈在外地", "一个人在家", "自己扛"],
}


def infer_scene(emotion: EmotionCore) -> str:
    """由情绪结果推断场景标识。

    ``cause_detail`` 里的强信号关键词优先于诱因域+情绪表——因为
    「生涯迷茫」「校园适应」「拖延」这类场景，情绪域会与旧场景重叠
    （如拖延常表现为学业焦虑），但诱因描述里往往有更精确的信号。
    """
    detail = emotion.cause_detail or ""
    if "霸凌" in detail or "欺负" in detail:
        return "bullying"
    if "孤独" in detail:
        return "loneliness"
    if "转学" in detail or "新学校" in detail or "融入" in detail or "格格不入" in detail:
        return "school_adaptation"
    if "选科" in detail or "前途" in detail or "以后想" in detail or "将来" in detail or "不知道喜欢什么" in detail:
        return "career_confusion"
    if "拖延" in detail or "不想开始" in detail or "坐不住" in detail or "作业堆" in detail:
        return "procrastination"
    # ---- 本轮新增（S06-S29 常规场景）----
    if "手机" in detail or "游戏" in detail or "停不下来" in detail or "刷" in detail:
        return "network_dependency"
    if "说不清" in detail or "提不起劲" in detail or "崩了" in detail:
        return "low_mood"
    if "气死" in detail or "针对" in detail or "冒犯" in detail or "咽不下" in detail:
        return "anger_provoked"
    if "心慌" in detail or "胃疼" in detail or "手抖" in detail or "查不出" in detail:
        return "somatization"
    if "没希望" in detail or "走不出来" in detail or "绝望" in detail:
        return "depressed_hopeless"
    if "嫉妒" in detail or "羡慕" in detail or "凭什么" in detail:
        return "envy"
    if "自责" in detail or "都怪" in detail or "内疚" in detail:
        return "guilt"
    if "不回消息" in detail or "讨厌我" in detail or "不理我" in detail:
        return "relationship_anxiety"
    if "发言" in detail or "上台" in detail or "脸红" in detail or "人多" in detail:
        return "social_anxiety"
    if "表白" in detail or "失恋" in detail or "喜欢" in detail:
        return "romance_confusion"
    if "别人家的孩子" in detail or "被比较" in detail or "比" in detail:
        return "being_compared"
    if "爷爷奶奶" in detail or "隔代" in detail or "老人" in detail:
        return "intergenerational_conflict"
    if "离婚" in detail or "离异" in detail or "新家" in detail or "多余" in detail:
        return "parental_divorce"
    if "经济" in detail or "穷" in detail or "条件不好" in detail or "名牌" in detail:
        return "financial_stress"
    if "去世" in detail or "离世" in detail or "走了" in detail or "亲人没" in detail:
        return "bereavement"
    if "宠物" in detail or "猫" in detail or "狗" in detail:
        return "pet_loss"
    if "分手" in detail or "绝交" in detail or "聊天记录" in detail:
        return "breakup"
    if "道别" in detail or "舍不得" in detail or "离别" in detail:
        return "transfer_farewell"
    cause = emotion.cause_domain.value
    for domain, emo, scene in _SCENE_TABLE:
        if cause == domain and emotion.emotion_type == emo:
            return scene
    return _DOMAIN_FALLBACK.get(cause, "self_doubt")


def infer_steps(emotion: EmotionCore) -> list[str]:
    """由认知偏差推断策略步骤。"""
    steps = ["共情接纳"]
    for distortion in emotion.candidate_distortions:
        for step in DISTORTION_STEPS.get(distortion, []):
            if step not in steps:
                steps.append(step)
    if len(steps) == 1:
        steps.append("优势强化")
    return steps


def build_query(
    emotion: EmotionCore,
    needs: NeedResult,
    *,
    collection: str = "student_reply",
) -> StructuredQuery:
    """构造结构化检索查询。"""
    scene = infer_scene(emotion)
    keywords = list(SCENE_KEYWORDS.get(scene, []))
    if emotion.cause_detail:
        keywords.append(emotion.cause_detail.split("（")[0])
    return StructuredQuery(
        collection=collection,
        scene=scene,
        distortion=list(emotion.candidate_distortions),
        fit=needs.intervention_fit.value,
        steps=infer_steps(emotion),
        keywords=keywords,
    )


def build_exercise_query(
    emotion: EmotionCore,
    needs: NeedResult,
) -> StructuredQuery:
    """资源建议阶段的查询（collection = exercise）。"""
    query = build_query(emotion, needs, collection="exercise")
    return query


__all__ = [
    "DISTORTION_STEPS",
    "SCENE_KEYWORDS",
    "build_exercise_query",
    "build_query",
    "infer_scene",
    "infer_steps",
]
