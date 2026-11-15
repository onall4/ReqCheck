"""模板复述：把 IR 确定性地转成自然语言（选题报告 3.3 节第 2 步）。"""

from __future__ import annotations

from .model import Expr, Requirement, Spec

_OPS = {"<": "<", "<=": "≤", "==": "=", "!=": "≠", ">=": "≥", ">": ">"}


def _label(name: str, spec: Spec) -> str:
    v = spec.var_map().get(name)
    return v.label if v else name


def _const(value) -> str:
    if isinstance(value, bool):
        return "真" if value else "假"
    return str(value)


# 按 op 字段分派而不是 isinstance：Streamlit 热重载模块后，session 中的旧对象仍能正确复述
_TERM_OPS = {"var", "const", "+", "-", "*"}
_BOOL_OPS = {"not", "and", "or", "implies"} | set(_OPS)


def render_term(e: Expr, spec: Spec) -> str:
    op = e.op
    if op == "var":
        return _label(e.name, spec)
    if op == "const":
        return _const(e.value)
    if op == "+":
        return " + ".join(render_term(a, spec) for a in e.args)
    if op == "-":
        return f"{render_term(e.lhs, spec)} - {render_term(e.rhs, spec)}"
    if op == "*":
        return f"{e.coef}×{render_term(e.arg, spec)}"
    if op in _BOOL_OPS:
        return f"（{render_bool(e, spec)}）"
    raise ValueError(f"未知表达式节点 {op!r}")


def render_bool(e: Expr, spec: Spec) -> str:
    op = e.op
    if op == "var":
        return f"{_label(e.name, spec)}为真"
    if op == "const":
        return _const(e.value)
    if op == "not":
        if e.arg.op == "var":
            return f"{_label(e.arg.name, spec)}为假"
        return f"并非（{render_bool(e.arg, spec)}）"
    if op == "and":
        return " 且 ".join(_wrap(a, spec, "or") for a in e.args)
    if op == "or":
        return " 或 ".join(_wrap(a, spec, "and") for a in e.args)
    if op == "implies":
        return f"若{render_bool(e.lhs, spec)}，则{render_bool(e.rhs, spec)}"
    if op in _OPS:
        return f"{render_term(e.lhs, spec)} {_OPS[op]} {render_term(e.rhs, spec)}"
    if op in _TERM_OPS:
        return render_term(e, spec)
    raise ValueError(f"未知表达式节点 {op!r}")


def _wrap(e: Expr, spec: Spec, paren_for: str) -> str:
    s = render_bool(e, spec)
    return f"（{s}）" if e.op in (paren_for, "implies") else s


def paraphrase(r: Requirement, spec: Spec) -> str:
    """例：当 车速(speed) > 120 时，系统必须使「超速报警(overspeed_alarm)为真」成立。"""
    if r.response is None:
        return "（尚未形式化）"
    head = f"当 {render_bool(r.condition, spec)} 时" if r.condition is not None else "在任何情况下"
    modal = "必须使" if r.modality == "shall" else "不得使"
    return f"{head}，系统{modal}「{render_bool(r.response, spec)}」成立。"


_FLIP = {">": "<=", ">=": "<", "<": ">=", "<=": ">", "==": "!=", "!=": "=="}
_MIRROR = {">": "<", ">=": "<=", "<": ">", "<=": ">=", "==": "==", "!=": "!="}


def _comparisons(e: Expr, positive: bool = True):
    """收集触发条件中“变量 与 数值常量”的比较，并按所在的否定层数调整方向。"""
    if e.op == "not":
        yield from _comparisons(e.arg, not positive)
    elif e.op in ("and", "or"):
        for a in e.args:
            yield from _comparisons(a, positive)
    elif e.op in _OPS:
        var_, const_, op = None, None, e.op
        if e.lhs.op == "var" and e.rhs.op == "const":
            var_, const_ = e.lhs, e.rhs
        elif e.rhs.op == "var" and e.lhs.op == "const":
            var_, const_, op = e.rhs, e.lhs, _MIRROR[e.op]
        if var_ is not None and isinstance(const_.value, (int, float)) and not isinstance(const_.value, bool):
            yield var_.name, op if positive else _FLIP[op], const_.value


def boundary_notes(r: Requirement, spec: Spec) -> list[str]:
    """关键边界：阈值本身是否触发（选题报告 3.3 节第 2 步）。"""
    if r.condition is None:
        return []
    vm = spec.var_map()
    notes = []
    for name, op, value in _comparisons(r.condition):
        v = vm.get(name)
        label = v.label if v else name
        unit = f" {v.unit}" if v and v.unit else ""
        cmp_text = f"「{label} {_OPS[op]} {value}」"
        if op in (">", "<"):
            notes.append(f"{label} 恰好为 {value}{unit} 时，{cmp_text}不成立（不含边界）")
        elif op in (">=", "<="):
            notes.append(f"{label} 恰好为 {value}{unit} 时，{cmp_text}成立（含边界）")
        elif op == "==":
            notes.append(f"{label} 仅在恰好为 {value}{unit} 时满足{cmp_text}")
    return notes
