"""穷举最小冲突子集：用于生成评估真值，也可作为小规模文档的系统化冲突枚举。

冲突子集 S 由已形式化的需求和 output / mixed 类假设组成；env 类假设始终作为环境约束。
S 是冲突的，当且仅当：只启用 S 中的条目时，背景约束一致，且存在场景冲突（定义见选题报告 3.4 节）。
按子集大小从小到大枚举，并跳过已知冲突子集的超集，因此得到的每个子集都是最小的。
"""

from __future__ import annotations

from itertools import combinations

from .model import Spec, free_vars
from .solve import Checker, Status

# 与 solve.py 的区别：solve.py 先找场景、再在该场景下找冲突子集，可能漏掉其他场景的冲突；
# 这里反过来，直接逐个尝试“条目组合”，对每个组合问“它自己是否构成冲突”。
# 代价是组合数随条目数指数增长，所以只在 `check --enumerate` 和生成评估真值时使用，并限制子集大小。


class EnumerationUndetermined(RuntimeError):
    # 某个组合求解未能判定：此时无法给出可靠的穷举结果，直接报错而不是跳过
    pass


def _restrict(spec: Spec, ids: set[str]) -> Spec:
    # 只保留 ids 中的需求和背景假设（env 类假设属于环境约束，始终保留）
    return spec.model_copy(update={
        "requirements": [r for r in spec.formalized() if r.id in ids],
        "assumptions": [a for a in spec.usable_assumptions() if a.scope == "env" or a.id in ids],
    })


def is_conflicting(spec: Spec, ids: set[str], timeout_ms: int = 10_000) -> bool:
    # 只启用 ids 中的条目时，是否存在冲突场景（复用 solve.py 的背景检查和 CEGIS 搜索）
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


def _output_vars(spec: Spec) -> dict[str, set[str]]:
    # 每个条目引用了哪些输出变量，用于下面的连通性剪枝
    outputs = {v.name for v in spec.outputs()}
    out: dict[str, set[str]] = {}
    for r in spec.formalized():
        used = (free_vars(r.condition) if r.condition else set()) | free_vars(r.response)
        out[r.id] = used & outputs
    for a in spec.usable_assumptions():
        if a.scope != "env":
            out[a.id] = free_vars(a.expr) & outputs
    return out


def _connected(ids: tuple[str, ...], outs: dict[str, set[str]]) -> bool:
    """条目之间是否通过共享的输出变量连通。"""
    # 图搜索：条目是结点，共享输出变量的两个条目之间有边；从第一个条目出发，看能否到达全部条目
    seen, frontier = {ids[0]}, [ids[0]]
    while frontier:
        cur = frontier.pop()
        for other in ids:
            if other not in seen and outs[cur] & outs[other]:
                seen.add(other)
                frontier.append(other)
    return len(seen) == len(ids)


def minimal_conflicts(spec: Spec, max_size: int = 4) -> list[frozenset[str]]:
    """剪枝：最小冲突子集中的条目必然通过共享的输出变量连通。

    证明：固定冲突场景的输入后，若条目分成不共享输出变量的两组，两组对输出的约束相互独立，
    整体无解意味着其中一组无解（且该组的背景约束仍可满足），这一组本身就是冲突子集，与最小性矛盾。
    """
    # 按子集大小从小到大枚举：先试所有 1 个条目的组合，再试 2 个……
    outs = _output_vars(spec)
    items = list(outs)
    found: list[frozenset[str]] = []
    for k in range(1, max_size + 1):
        for combo in combinations(items, k):
            s = frozenset(combo)
            # 跳过两类组合：已知冲突子集的超集（不再是最小的），以及不连通的组合（见上面的证明）
            if any(f <= s for f in found) or not _connected(combo, outs):
                continue
            if is_conflicting(spec, set(s)):
                found.append(s)
    return found
