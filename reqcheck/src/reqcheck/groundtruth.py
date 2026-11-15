"""穷举最小冲突子集：用于生成评估真值，也可作为小规模文档的系统化冲突枚举。

冲突子集 S 由已形式化的需求和 output / mixed 类假设组成；env 类假设始终作为环境约束。
S 是冲突的，当且仅当：只启用 S 中的条目时，背景约束一致，且存在场景冲突（定义见选题报告 3.4 节）。
按子集大小从小到大枚举，并跳过已知冲突子集的超集，因此得到的每个子集都是最小的。
"""

from __future__ import annotations

from itertools import combinations

from .model import Spec
from .solve import Checker, Status


class EnumerationUndetermined(RuntimeError):
    pass


def _restrict(spec: Spec, ids: set[str]) -> Spec:
    return spec.model_copy(update={
        "requirements": [r for r in spec.formalized() if r.id in ids],
        "assumptions": [a for a in spec.usable_assumptions() if a.scope == "env" or a.id in ids],
    })


def is_conflicting(spec: Spec, ids: set[str], timeout_ms: int = 10_000) -> bool:
    ch = Checker(_restrict(spec, ids), timeout_ms=timeout_ms)
    bg = ch.check_background()
    if bg.status == Status.UNKNOWN:
        raise EnumerationUndetermined(f"{sorted(ids)}：{bg.detail}")
    if bg.status != Status.CONSISTENT:
        return False  # 背景约束本身不一致，不算需求冲突
    res = ch.find_conflict("cegis")
    if res.status == Status.UNKNOWN:
        raise EnumerationUndetermined(f"{sorted(ids)}：{res.detail}")
    return res.status == Status.CONFLICT


def minimal_conflicts(spec: Spec, max_size: int = 4) -> list[frozenset[str]]:
    items = [r.id for r in spec.formalized()] + [a.id for a in spec.usable_assumptions() if a.scope != "env"]
    found: list[frozenset[str]] = []
    for k in range(1, max_size + 1):
        for combo in combinations(items, k):
            s = frozenset(combo)
            if any(f <= s for f in found):
                continue
            if is_conflicting(spec, set(s)):
                found.append(s)
    return found
