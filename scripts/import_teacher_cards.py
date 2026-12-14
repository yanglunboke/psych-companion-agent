"""把教师端策略卡表格转成知识库 JSON。

来源：``C:/Users/tblx/Desktop/AI心理陪伴平台对话场景策略卡_教师端.xlsx``
产出：``app/data/cards/teacher_cards.json``（collection=teacher）

设计要点：

* 四张卡表结构一致（卡号 / 场景名称 / 教师在对话中 / 核心建议 / 错误示例 / 正确示例），
  ``使用说明`` 是文档表，不入库。
* 卡片按来源分 ``card_kind``：tool（工具类 J）/ consult（咨询陪伴类 T）/
  state（对话状态卡 D）/ sfbc（焦点解决 F）。老师在三种模式下检索的集合
  不同：个体与集体安抚主要用 tool+state+sfbc，教案生成主要用 sfbc+tool，
  咨询陪伴类只在老师自己有情绪时才用得上。
* ``text`` 是给模型读的正文，组装成「场景 → 教师诉求 → 分步建议 → 正误对照」，
  不做字段名的机械拼接——检索文本的质量直接决定召回质量。
* ``keywords`` 交给 BM25 与向量锚点：场景名 + 技术标签（【】里的词）。
  技术标签是这个表最有区分度的信号（共情接纳/奇迹问句/评量问句…），
  必须抽出来单独入关键词。
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import openpyxl

XLSX = Path(r"C:/Users/tblx/Desktop/AI心理陪伴平台对话场景策略卡_教师端.xlsx")
OUT = Path(__file__).resolve().parents[1] / "app" / "data" / "cards" / "teacher_cards.json"

#: 工作表名 → (card_kind, 说明)
SHEETS: dict[str, tuple[str, str]] = {
    "教师工具类场景卡54": ("tool", "处理学生问题时的对话策略"),
    "教师咨询陪伴类卡40": ("consult", "处理教师自身情绪与职业困惑"),
    "对话状态卡16": ("state", "对话进行中的状态判断与应对"),
    "焦点解决技巧卡14": ("sfbc", "焦点解决取向的目标澄清与进步可视化"),
}

#: 表里已知的标签畸形（`['x'扩展】`、`【计划化』`、多余的右括号），抽取前先修
FIXES: tuple[tuple[str, str], ...] = (
    ("['应该'句式识别】", "【应该句式识别】"),
    ("['还有呢'扩展】", "【还有呢扩展】"),
    ("['一小步'提问】", "【一小步提问】"),
    ("【计划化』", "【计划化】"),
    ("（焦点解决·小步骤)", "（焦点解决·小步骤）"),
    ("（焦点解决·细节化)", "（焦点解决·细节化）"),
)

TAG_RE = re.compile(r"【([^】]{1,24})】")
STEP_RE = re.compile(r"^\s*\d+[.、]\s*")


def clean(value: object) -> str:
    """单元格转干净字符串，顺手修已知的标签畸形。"""
    if value is None:
        return ""
    text = str(value).replace("\r\n", "\n").replace("\r", "\n").strip()
    for bad, good in FIXES:
        text = text.replace(bad, good)
    return text


def split_lines(value: str) -> list[str]:
    """把「1. xxx\n2. yyy」拆成列表，去掉行首序号。"""
    out: list[str] = []
    for line in value.split("\n"):
        item = STEP_RE.sub("", line).strip()
        if item:
            out.append(item)
    return out


def extract_tags(advice: str) -> list[str]:
    """抽【技术标签】，去掉「铁律」——它不是检索信号，是约束。"""
    tags: list[str] = []
    for tag in TAG_RE.findall(advice):
        tag = tag.strip()
        if not tag or tag.startswith("铁律"):
            continue
        if tag not in tags:
            tags.append(tag)
    return tags


def is_crisis(advice: str, scene: str, wrong: str) -> bool:
    """判断这张卡是否涉及危机处置，需要打标供检索时优先、且提示模型不可安抚了事。"""
    blob = f"{advice}{scene}{wrong}"
    signals = ("自杀", "自伤", "轻生", "不想活", "伤害自己", "伤害他人", "虐待", "危机", "转介", "保密")
    return sum(1 for s in signals if s in blob) >= 2


def build_text(
    scene: str,
    teacher_says: str,
    advice_items: list[str],
    wrong: list[str],
    right: list[str],
) -> str:
    """组装给模型读的检索正文。

    正误示例只取各 2 条——它们在 payload 里完整保留，正文里过多会稀释
    核心建议的权重，反而拉低向量区分度。
    """
    parts = [f"场景：{scene}"]
    if teacher_says:
        parts.append(f"教师的处境或诉求：{teacher_says}")
    if advice_items:
        # 步骤自带句末标点（"…不连发追问。"），拼上分隔符会出现"；。"。
        # 这里统一把尾部标点吃掉再接"；"，只保留最后一个句号由 join 后补。
        cleaned = [item.rstrip("。；;，,") for item in advice_items]
        parts.append("建议步骤：" + "；".join(cleaned) + "。")
    if wrong:
        parts.append("不要这样说：" + " / ".join(wrong[:2]))
    if right:
        parts.append("可以这样说：" + " / ".join(right[:2]))
    return "\n".join(parts)


def build_keywords(scene: str, tags: list[str], kind: str) -> list[str]:
    """关键词 = 场景名 + 技术标签 + 类别词。

    场景名拆词（「学生考试失利」→ 学生/考试/失利）让 BM25 能命中更细的表述，
    但整名也要保留，否则「考试失利」这个词组的紧密度会丢。
    """
    words: list[str] = []
    if scene:
        words.append(scene)
        for piece in re.split(r"[·、/（）()\s]+", scene):
            piece = piece.strip()
            if piece and piece != scene and len(piece) >= 2:
                words.append(piece)
    words.extend(tags)
    kind_word = {"tool": "教师应对", "consult": "教师自我照顾", "state": "对话状态", "sfbc": "焦点解决"}
    if kind in kind_word:
        words.append(kind_word[kind])
    seen: set[str] = set()
    out: list[str] = []
    for w in words:
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out


def main() -> None:
    wb = openpyxl.load_workbook(XLSX, data_only=True)
    cards: list[dict] = []

    for sheet_name, (kind, kind_desc) in SHEETS.items():
        if sheet_name not in wb.sheetnames:
            print(f"[跳过] 找不到工作表：{sheet_name}")
            continue
        ws = wb[sheet_name]
        # 第 1 行是合并标题横幅，第 2 行是表头，第 3 行起是数据
        for row in ws.iter_rows(min_row=3, max_col=6, values_only=True):
            card_no = clean(row[0])
            if not card_no or not re.match(r"^[JDTF]\d+$", card_no):
                continue
            scene = clean(row[1])
            teacher_says = clean(row[2])
            advice_raw = clean(row[3])
            wrong_raw = clean(row[4])
            right_raw = clean(row[5])

            advice_items = split_lines(advice_raw)
            wrong = split_lines(wrong_raw)
            right = split_lines(right_raw)
            tags = extract_tags(advice_raw)
            if not scene and not advice_items:
                continue

            cards.append(
                {
                    "id": card_no,
                    "scene": scene,
                    "title": scene,
                    "card_kind": kind,
                    "card_kind_desc": kind_desc,
                    "teacher_situation": teacher_says,
                    "core_advice": advice_items,
                    "techniques": tags,
                    "wrong_examples": wrong,
                    "right_examples": right,
                    "crisis_relevant": is_crisis(advice_raw, scene, wrong_raw),
                    "keywords": build_keywords(scene, tags, kind),
                    "text": build_text(scene, teacher_says, advice_items, wrong, right),
                }
            )

    # 按卡号首字母 + 数字排序，便于人工核对
    cards.sort(key=lambda c: (c["id"][0], int(re.sub(r"\D", "", c["id"]) or 0)))

    payload = {
        "collection": "teacher",
        "description": (
            "教师端策略卡：处理学生问题（工具类 J）、处理教师自身情绪（咨询陪伴类 T）、"
            "对话状态判断（D）、焦点解决技巧（F）。供老师端三种模式检索——"
            "个体安抚建议、集体安抚建议、教案生成。"
        ),
        "cards": cards,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # 如实报告，不用"应该没问题"糊过去
    from collections import Counter

    counter = Counter(c["card_kind"] for c in cards)
    print(f"写入 {OUT}")
    print(f"总数 {len(cards)} 张：{dict(counter)}")
    no_advice = [c["id"] for c in cards if not c["core_advice"]]
    no_examples = [c["id"] for c in cards if not c["wrong_examples"] or not c["right_examples"]]
    crisis = [c["id"] for c in cards if c["crisis_relevant"]]
    print(f"缺核心建议：{no_advice or '无'}")
    print(f"缺正误示例：{no_examples or '无'}")
    print(f"危机相关卡（{len(crisis)}）：{crisis}")
    print(f"文件大小：{OUT.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()