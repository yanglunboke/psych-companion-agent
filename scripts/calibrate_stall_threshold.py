"""标定「话题停滞」相似度阈值。

**为什么要单独标定**：话题停滞靠相邻两轮学生原话的余弦相似度判定。同一个阈值
在不同向量器上完全不等价——bge-m3 是稠密语义向量，同一件事换个说法很容易上
0.8；哈希向量器只看字面重合，同一件事换个说法可能只有 0.4。共用阈值必然把其中
一方整个判错。

**语料来源**：本仓库数据库里积累的真实学生原话（``data/psych_companion.db``
的 ``student_utterance`` 表）。下面的配对是人工按"是不是还在说同一件事"标注的，
标注口径：

* ``same``：学生仍在说同一件事、或同一种痛苦（例如考试失利 → 我没用 → 我什么都
  做不好，属于在同一个点上打转）；
* ``diff``：明确换了事（仓鼠 → 父母吵架 → 画画）。

**用法**：

    .venv/Scripts/python.exe scripts/calibrate_stall_threshold.py

输出两种向量器下 same / diff 的分布与建议阈值（取 same 的 p10 与 diff 的 p90
之间）。建议值再人工确认后写入 ``app/config.py`` 的默认值。
"""

from __future__ import annotations

import os
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.rag.embedding import HashingEmbedder, SentenceTransformerEmbedder  # noqa: E402

#: 人工标注的相邻轮原话对（均取自 data/psych_companion.db 的真实记录）
SAME_TOPIC_PAIRS: list[tuple[str, str]] = [
    ("感觉上次没考好呀", "我明明很努力了，但就是考不好"),
    ("最近总睡不好，上课也没精神", "就是刚才说的那种睡不着，还老想事情"),
    ("就是刚才说的那种睡不着，还老想事情", "还是刚才那个事，我怕一直这样下去"),
    ("我养了一只仓鼠，给它取名叫布丁，它最近特别爱睡觉", "你还记得我那只小动物叫什么名字吗"),
    ("我上一次考试考了99分", "我上次考试，你还记得吗"),
    ("这次考试没考好，我是不是很没用", "我好像什么都做不好，很难过"),
    ("大家都比我优秀，我觉得自己很失败", "我好像什么都做不好，很难过"),
    ("每天都很累，找不到学习的动力", "我一点优点都没有"),
    ("我觉得自己最近压力很大", "我感觉我自己学习效率特别低"),
    ("我爸爸妈妈天天吵架", "吵的时候把，让我感觉我不是很期待婚姻了"),
    ("我感觉自己很不幸福", "不是因为考试，是因为其他的"),
    ("我感觉我自己学习就是在硬拖时间，让自己感觉自己花了很多时间，但实际上根本没有", "我感觉自己最近压力很大"),
]

DIFF_TOPIC_PAIRS: list[tuple[str, str]] = [
    ("3分吧", "我感觉我最近写数学题真的有拖延症"),
    ("我养了一只仓鼠，给它取名叫布丁，它最近特别爱睡觉", "我上次数学考了99分，爸妈说要奖励我"),
    ("我爸爸妈妈天天吵架", "我上次考试，你还记得吗"),
    ("我喜欢画画，但最近没什么时间", "我养了一只仓鼠，给它取名叫布丁，它最近特别爱睡觉"),
    ("我该怎么才能变得更幸福一点", "我一点优点都没有"),
    ("今天发生了一件让我开心的小事", "最近总睡不好，上课也没精神"),
    ("我感觉我自己学习就是在硬拖时间，让自己感觉自己花了很多时间，但实际上根本没有", "我爸爸妈妈天天吵架"),
    ("我上次数学考了99分，爸妈说要奖励我", "我爸爸妈妈天天吵架"),
    ("我最近和朋友之间有点不愉快", "我感觉自己很不幸福"),
    ("你还记得我那只小动物叫什么名字吗", "这次月考我退步了很多，我妈一直在说我没努力"),
]


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def _report(name: str, embedder) -> None:
    def sims(pairs):
        out = []
        for a, b in pairs:
            va, vb = embedder.embed(a), embedder.embed(b)
            out.append(_cos(va, vb))
        return out

    same = sims(SAME_TOPIC_PAIRS)
    diff = sims(DIFF_TOPIC_PAIRS)

    print(f"\n===== {name} =====")
    for label, values in (("same", same), ("diff", diff)):
        values_sorted = sorted(values)
        print(
            f"  {label:<4} n={len(values):<3} "
            f"min={min(values):.3f} p10={np.percentile(values, 10):.3f} "
            f"median={statistics.median(values):.3f} p90={np.percentile(values, 90):.3f} "
            f"max={max(values):.3f}"
        )
    low_same = float(np.percentile(same, 10))
    high_diff = float(np.percentile(diff, 90))
    gap_mid = (low_same + high_diff) / 2
    print(
        f"  same p10={low_same:.3f} | diff p90={high_diff:.3f} | "
        f"区间中点建议阈值={gap_mid:.3f}"
    )
    if low_same <= high_diff:
        print("  ⚠️ 两组分布重叠，单一阈值无法完全分开——需按「宁可漏判」取高值")
    # 展示具体误判样本，便于人工判断该阈值是否可接受
    print("  超出 diff p90 的 same 对（会被漏判）：")
    for (a, b), v in zip(SAME_TOPIC_PAIRS, same):
        if v < high_diff:
            print(f"    {v:.3f}  {a[:22]} / {b[:22]}")
    print("  低于 same p10 的 diff 对（会被误判）：")
    for (a, b), v in zip(DIFF_TOPIC_PAIRS, diff):
        if v >= low_same:
            print(f"    {v:.3f}  {a[:22]} / {b[:22]}")


def main() -> None:
    print(f"标注样本：same {len(SAME_TOPIC_PAIRS)} 对，diff {len(DIFF_TOPIC_PAIRS)} 对")
    _report("hashing", HashingEmbedder())

    # 直接用本地缓存的模型目录，并用 HF_HUB_OFFLINE 掐掉联网校验：
    # 否则 sentence-transformers 会为"检查 adapter 配置"发一次 HF 元数据请求，
    # 在代理不通的环境里直接 502，标定根本跑不起来。
    local_model = Path("C:/Users/PC/.cache/modelscope/models/BAAI--bge-m3/snapshots/master")
    if not local_model.exists():
        print(f"\n跳过 bge-m3：本地缓存不存在 {local_model}")
        return
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    _report("bge-m3", SentenceTransformerEmbedder(model_name=str(local_model)))


if __name__ == "__main__":
    main()
