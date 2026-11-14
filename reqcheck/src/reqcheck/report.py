"""把检测结果渲染成中文文本报告。"""

from __future__ import annotations

from .model import Assumption, Requirement, Spec
from .solve import Report, Scene, Status


def _scene_text(scene: Scene, spec: Spec) -> str:
    vm = spec.var_map()
    parts = []
    for k, v in scene.py().items():
        var = vm[k]
        unit = f" {var.unit}" if var.unit else ""
        parts.append(f"{var.label} = {v}{unit}")
    return "，".join(parts)


def _item_line(id_: str, spec: Spec) -> str:
    it = spec.item(id_)
    if isinstance(it, Requirement):
        loc = f" [{it.location}]" if it.location and str(it.location) else ""
        return f"{id_}{loc}：{it.text}"
    assert isinstance(it, Assumption)
    return f"{id_}（领域假设）：{it.text}"


def render_report(report: Report, spec: Spec) -> str:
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
        return "\n".join(out)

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
            assumptions = [i for i in cs.ids if isinstance(spec.item(i), Assumption)]
            if assumptions:
                a = "、".join(assumptions)
                out.append(f"    该冲突依赖领域假设 {a}，请结合领域知识核对 {a} 及相关需求；"
                           "工具提供候选修改方案，不自动判定错误责任。")
        if not c.mus_complete:
            out.append("  （该场景下的最小冲突子集未全部列出）")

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
    return "\n".join(out).strip()
