"""把检测结果渲染成中文文本报告。"""

# 输入是 solve.Checker.run() 返回的 Report，输出是一段纯文本，
# 即 `reqcheck check` 命令在终端打印的内容。界面（app.py）另有自己的展示方式。

from __future__ import annotations

from .model import Assumption, Requirement, Spec, free_vars
from .solve import Report, Scene, Status


def _scene_text(scene: Scene, spec: Spec) -> str:
    # 场景 → “车速(speed) = 121 km/h，提示功能开启(alert_enabled) = False”
    vm = spec.var_map()
    parts = []
    for k, v in scene.py().items():
        var = vm[k]
        unit = f" {var.unit}" if var.unit else ""
        parts.append(f"{var.label} = {v}{unit}")
    return "，".join(parts)


def _item_line(id_: str, spec: Spec) -> str:
    # 冲突子集中的一个条目 → “R1 [§2.1 L1]：原文” 或 “A1（领域假设）：原文”
    it = spec.item(id_)
    if isinstance(it, Requirement):
        loc = f" [{it.location}]" if it.location and str(it.location) else ""
        return f"{id_}{loc}：{it.text}"
    assert isinstance(it, Assumption)
    return f"{id_}（领域假设）：{it.text}"


def isolated_requirements(spec: Spec) -> list[tuple[Requirement, list[Assumption]]]:
    """找出“孤立需求”：它约束的输出没有被任何其他条目提到，因此不可能与任何条目冲突。

    这可能是正常的，也可能说明少了一条联系（如“忽略指令”与“施加紧急制动”各成一个变量，却没有说明两者的关系）。
    一并返回可能补上这条联系、但目前没有参与检测的假设。
    """
    outputs = {v.name for v in spec.outputs()}
    labels = {v.name: [*v.synonyms, v.name] for v in spec.variables}
    used = {r.id: free_vars(r.response) & outputs for r in spec.formalized()}
    used |= {a.id: free_vars(a.expr) & outputs for a in spec.usable_assumptions()}
    out = []
    for r in spec.formalized():
        mine = used[r.id]
        if any(mine & o for i, o in used.items() if i != r.id):
            continue
        related = [a for a in spec.assumptions if not a.usable and (
            free_vars(a.expr) & mine if a.expr is not None else r.id in a.text or any(s in a.text for v in mine for s in labels[v]))]
        out.append((r, related))
    return out


def render_report(report: Report, spec: Spec) -> str:
    # 报告分四段：背景一致性 → 各个冲突 → 搜索结论 → 未参与检测的条目
    out: list[str] = []
    bg = report.background
    if bg.status == Status.CONSISTENT:
        out.append("背景一致性：通过")
    else:
        title = {
            Status.ENV_EMPTY: "环境约束本身无解",
            Status.BACKGROUND_INCONSISTENT: "背景约束不一致",
            Status.UNKNOWN: "未能判定",
        }[bg.status]
        out.append(f"背景一致性：{title}。{bg.detail}")
        if bg.scene:
            out.append(f"  示例输入：{_scene_text(bg.scene, spec)}")
        out.append("  请先核对领域假设，修正后再进行冲突检测。")
        return "\n".join(out)  # 背景有问题时没有做冲突检测，报告到此为止

    for n, c in enumerate(report.conflicts, 1):
        out.append("")
        out.append(f"冲突 {n}")
        out.append(f"  场景：{_scene_text(c.scene, spec)}")
        for k, cs in enumerate(c.sets, 1):
            out.append(f"  最小冲突子集 {k}：{', '.join(cs.ids)}")
            for id_ in cs.ids:
                out.append(f"    - {_item_line(id_, spec)}")
            if cs.region.verified:
                out.append(f"    冲突区域（已证实）：{cs.region.text(spec)}")
            else:
                out.append(f"    冲突区域：未证实（{cs.region.reason}），仅报告上述具体场景")
            # 子集中含领域假设时加上提示：冲突依赖该假设，但不判定是假设错了还是需求错了
            assumptions = [i for i in cs.ids if isinstance(spec.item(i), Assumption)]
            if assumptions:
                a = "、".join(assumptions)
                out.append(f"    该冲突依赖领域假设 {a}，请结合领域知识核对 {a} 及相关需求；"
                           "工具提供候选修改方案，不自动判定错误责任。")
        if not c.mus_complete:
            out.append("  （该场景下的最小冲突子集未全部列出）")

    # 搜索结论。“无冲突”要说明范围；“未能判定”要明确不能当作无冲突
    out.append("")
    final = report.final
    if final is None:
        pass
    elif final.status == Status.NO_CONFLICT:
        if report.conflicts:
            out.append("搜索结束：在已排除的冲突区域之外未发现其他冲突（不保证已找出全部冲突）。")
        else:
            out.append("搜索结束：在已形式化的需求和已确认的背景约束范围内未发现冲突。")
    elif final.status == Status.UNKNOWN:
        out.append(f"未能判定：{final.detail}（不能视为无冲突）")
    for note in report.notes:
        out.append(note)

    # 列出没有参与检测的需求和假设，让用户知道检测结论覆盖了哪些内容
    skipped = [r for r in spec.requirements if r.status != "formalized"]
    unused = [a for a in spec.assumptions if not a.usable]
    if skipped or unused:
        out.append("")
        out.append("未参与检测的条目：")
        for r in skipped:
            why = "待澄清" if r.status == "needs_clarification" else "超出支持范围"
            extra = f" 问题：{'；'.join(r.issues)}" if r.issues else ""
            out.append(f"  - {r.id}（{why}）{r.text}{extra}")
        for a in unused:
            why = "未形式化" if a.expr is None else "推测假设，未经确认"
            extra = f" 问题：{'；'.join(a.issues)}" if a.issues else ""
            out.append(f"  - {a.id}（领域假设，{why}）{a.text}{extra}")
    isolated = isolated_requirements(spec)
    if isolated:
        out.append("")
        out.append("以下需求约束的输出没有被其他条目提到，不可能检测出与它们有关的冲突；如果它们与其他输出有关，请补充领域假设：")
        for r, related in isolated:
            extra = f"（可能相关、但未参与检测的假设：{'、'.join(a.id for a in related)}）" if related else ""
            out.append(f"  - {r.id} {r.text}{extra}")
    return "\n".join(out).strip()
