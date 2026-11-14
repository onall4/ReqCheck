"""模板复述：把 IR 确定性地转成自然语言（选题报告 3.3 节第 2 步）。"""

from __future__ import annotations

from .model import Add, And, Cmp, Const, Expr, Implies, MulConst, Not, Or, Requirement, Spec, Sub, Var

_OPS = {"<": "<", "<=": "≤", "==": "=", "!=": "≠", ">=": "≥", ">": ">"}


def _label(name: str, spec: Spec) -> str:
    v = spec.var_map().get(name)
    return v.label if v else name


def _const(value) -> str:
    if isinstance(value, bool):
        return "真" if value else "假"
    return str(value)


def render_term(e: Expr, spec: Spec) -> str:
    if isinstance(e, Var):
        return _label(e.name, spec)
    if isinstance(e, Const):
        return _const(e.value)
    if isinstance(e, Add):
        return " + ".join(render_term(a, spec) for a in e.args)
    if isinstance(e, Sub):
        return f"{render_term(e.lhs, spec)} - {render_term(e.rhs, spec)}"
    if isinstance(e, MulConst):
        return f"{e.coef}×{render_term(e.arg, spec)}"
    return f"（{render_bool(e, spec)}）"


def render_bool(e: Expr, spec: Spec) -> str:
    if isinstance(e, Var):
        return f"{_label(e.name, spec)}为真"
    if isinstance(e, Const):
        return _const(e.value)
    if isinstance(e, Not):
        if isinstance(e.arg, Var):
            return f"{_label(e.arg.name, spec)}为假"
        return f"并非（{render_bool(e.arg, spec)}）"
    if isinstance(e, And):
        return " 且 ".join(_wrap(a, spec, Or) for a in e.args)
    if isinstance(e, Or):
        return " 或 ".join(_wrap(a, spec, And) for a in e.args)
    if isinstance(e, Implies):
        return f"若{render_bool(e.lhs, spec)}，则{render_bool(e.rhs, spec)}"
    if isinstance(e, Cmp):
        return f"{render_term(e.lhs, spec)} {_OPS[e.op]} {render_term(e.rhs, spec)}"
    return render_term(e, spec)


def _wrap(e: Expr, spec: Spec, paren_for: type) -> str:
    s = render_bool(e, spec)
    return f"（{s}）" if isinstance(e, (paren_for, Implies)) else s


def paraphrase(r: Requirement, spec: Spec) -> str:
    """例：当 车速(speed) > 120 时，系统必须使「超速报警(overspeed_alarm)为真」成立。"""
    if r.response is None:
        return "（尚未形式化）"
    head = f"当 {render_bool(r.condition, spec)} 时" if r.condition is not None else "在任何情况下"
    modal = "必须使" if r.modality == "shall" else "不得使"
    return f"{head}，系统{modal}「{render_bool(r.response, spec)}」成立。"
