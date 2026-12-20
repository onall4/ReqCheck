"""M1 需求拆分：按编号和列表结构把文档拆成条目，保留原文与位置。确定性处理，不调用 LLM。"""

# 输入是一整篇 Markdown / 纯文本需求文档，输出是 Item 列表，每个 Item 是一条候选需求。
# 这一步只看“格式”（编号、列表符号、标题），不理解内容；
# 条目究竟是需求、领域假设还是说明文字，由 M2（extract.extract_terms）交给 LLM 判断。

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Optional


@dataclass
class Item:
    """文档中的一个条目，如 Item(id="R1", text="车速超过 120 km/h 时……", section="2.1", line=7)。"""

    id: str  # 文档自带的编号（R1、FR-3）；没有编号时自动生成 I1、I2……或按句子拆分时的 S1、S2……
    text: str
    section: Optional[str]  # 所在章节号，如 "2.1"；取自最近的标题
    line: int  # 文档中的行号（从 1 开始）

    def to_dict(self) -> dict:
        return asdict(self)


# ---- 用正则识别各种行（re.compile 预先编译，(?P<名字>...) 是命名分组，用 m.group("名字") 取出）

# Markdown 标题：“## 2.1 提醒功能”
_MD_HEADING = re.compile(r"^\s*#{1,6}\s+(?P<title>.+?)\s*#*\s*$")
# 编号标题：“2.1 提醒功能”（数字编号后跟非数字的标题文字）
_NUM_HEADING = re.compile(r"^\s*(?P<num>\d+(?:\.\d+)+|\d+)\s+(?P<title>[^\d\s].*)$")
# 带编号的条目：“- R1：……”“**FR-3.1**. ……”“REQ_2）……”
# 编号 = 1–8 个字母 + 可选的 - 或 _ + 数字（可带 .1 这样的子编号），后接各种中英文分隔符
_ID_ITEM = re.compile(
    r"^\s*(?:[-*•]\s*)?(?:\*\*)?(?P<id>[A-Za-z]{1,8}[-_]?\d+(?:\.\d+)*)(?:\*\*)?\s*[:：.、)）]\s*(?:\*\*)?(?P<text>\S.*)$"
)
# 纯数字编号的条目：“1. ……”“2、……”
_NUM_ITEM = re.compile(r"^\s*(?P<num>\d+)[.、)）]\s*(?P<text>\S.*)$")
# 无编号的列表项：“- ……”“• ……”
_BULLET = re.compile(r"^\s*[-*•]\s+(?P<text>\S.*)$")
# 句子：到句号、分号、感叹号、问号为止（文档没有任何列表结构时才按句子拆）
_SENTENCE = re.compile(r"[^。；;！!？?\n]+[。；;！!？?]?")


def _section_of(title: str) -> str:
    """从标题中取章节号：“2.1 提醒功能” → "2.1"；没有编号时用整个标题。"""
    m = re.match(r"\s*(\d+(?:\.\d+)*)", title)
    return m.group(1) if m else title.strip()


def _clean(text: str) -> str:
    """去掉 Markdown 加粗符号和首尾空白。"""
    return text.replace("**", "").strip()


def split_document(text: str) -> list[Item]:
    """有编号或列表条目时只取这些条目；否则按句子拆分正文。"""
    lines = text.splitlines()
    items: list[Item] = []
    section: Optional[str] = None  # 当前所在章节，遇到标题时更新
    auto = 0  # 自动编号计数器
    last: Optional[Item] = None  # 上一个条目，用于把缩进的续行拼接上去
    # 只要文档中有任何编号或列表条目，就认为它是“结构化”的，只取条目，忽略其余说明文字
    has_structure = any(_ID_ITEM.match(l) or _NUM_ITEM.match(l) or _BULLET.match(l) for l in lines)

    for no, raw in enumerate(lines, 1):  # no 是从 1 开始的行号
        line = raw.rstrip()
        if not line.strip():  # 空行：结束上一个条目的续行
            last = None
            continue
        if m := _MD_HEADING.match(line):  # Markdown 标题：更新当前章节
            section, last = _section_of(m.group("title")), None
            continue
        # 编号标题，如“2.1 提醒功能”。要求编号含“.”，以免把“1 车速……”这类条目误当成标题
        if not _ID_ITEM.match(line) and (m := _NUM_HEADING.match(line)) and "." in m.group("num"):
            section, last = m.group("num"), None
            continue
        if not has_structure:
            # 无结构文档：每个句子算一个条目，编号 S1、S2……
            for s in _SENTENCE.findall(line):
                if s.strip():
                    auto += 1
                    items.append(Item(f"S{auto}", _clean(s), section, no))
            continue
        if m := _ID_ITEM.match(line):  # 自带编号的条目，沿用文档编号
            last = Item(m.group("id"), _clean(m.group("text")), section, no)
        elif (m := _NUM_ITEM.match(line)) or (m := _BULLET.match(line)):  # 无字母编号，自动编为 I1、I2……
            auto += 1
            last = Item(f"I{auto}", _clean(m.group("text")), section, no)
        elif last is not None and raw[:1].isspace():
            last.text += _clean(line)  # 缩进的续行
            continue
        else:
            continue  # 条目之外的说明文字
        items.append(last)

    seen: dict[str, int] = {}
    for it in items:  # 编号重复时加后缀，保证唯一
        # 例如两个章节都有 R1：第二个改为 R1_2。后续所有模块都按编号区分条目，所以必须唯一
        if it.id in seen:
            seen[it.id] += 1
            it.id = f"{it.id}_{seen[it.id]}"
        else:
            seen[it.id] = 1
    return items
