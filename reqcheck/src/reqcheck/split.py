"""M1 需求拆分：按编号和列表结构把文档拆成条目，保留原文与位置。确定性处理，不调用 LLM。"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Optional


@dataclass
class Item:
    id: str
    text: str
    section: Optional[str]
    line: int  # 文档中的行号（从 1 开始）

    def to_dict(self) -> dict:
        return asdict(self)


_MD_HEADING = re.compile(r"^\s*#{1,6}\s+(?P<title>.+?)\s*#*\s*$")
_NUM_HEADING = re.compile(r"^\s*(?P<num>\d+(?:\.\d+)+|\d+)\s+(?P<title>[^\d\s].*)$")
_ID_ITEM = re.compile(
    r"^\s*(?:[-*•]\s*)?(?:\*\*)?(?P<id>[A-Za-z]{1,8}[-_]?\d+(?:\.\d+)*)(?:\*\*)?\s*[:：.、)）]\s*(?:\*\*)?(?P<text>\S.*)$"
)
_NUM_ITEM = re.compile(r"^\s*(?P<num>\d+)[.、)）]\s*(?P<text>\S.*)$")
_BULLET = re.compile(r"^\s*[-*•]\s+(?P<text>\S.*)$")
_SENTENCE = re.compile(r"[^。；;！!？?\n]+[。；;！!？?]?")


def _section_of(title: str) -> str:
    m = re.match(r"\s*(\d+(?:\.\d+)*)", title)
    return m.group(1) if m else title.strip()


def _clean(text: str) -> str:
    return text.replace("**", "").strip()


def split_document(text: str) -> list[Item]:
    """有编号或列表条目时只取这些条目；否则按句子拆分正文。"""
    lines = text.splitlines()
    items: list[Item] = []
    section: Optional[str] = None
    auto = 0
    last: Optional[Item] = None
    has_structure = any(_ID_ITEM.match(l) or _NUM_ITEM.match(l) or _BULLET.match(l) for l in lines)

    for no, raw in enumerate(lines, 1):
        line = raw.rstrip()
        if not line.strip():
            last = None
            continue
        if m := _MD_HEADING.match(line):
            section, last = _section_of(m.group("title")), None
            continue
        if not _ID_ITEM.match(line) and (m := _NUM_HEADING.match(line)) and "." in m.group("num"):
            section, last = m.group("num"), None
            continue
        if not has_structure:
            for s in _SENTENCE.findall(line):
                if s.strip():
                    auto += 1
                    items.append(Item(f"S{auto}", _clean(s), section, no))
            continue
        if m := _ID_ITEM.match(line):
            last = Item(m.group("id"), _clean(m.group("text")), section, no)
        elif (m := _NUM_ITEM.match(line)) or (m := _BULLET.match(line)):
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
        if it.id in seen:
            seen[it.id] += 1
            it.id = f"{it.id}_{seen[it.id]}"
        else:
            seen[it.id] = 1
    return items
