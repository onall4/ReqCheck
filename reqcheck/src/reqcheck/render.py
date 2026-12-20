"""模板复述：把 IR 确定性地转成自然语言（选题报告 3.3 节第 2 步）。"""

# 目的：让用户不看 JSON 也能核对翻译。复述由固定模板生成、不调用 LLM，
# 所以复述的内容一定与需求模型完全一致；如果复述读起来和原文意思不同，说明翻译错了。
# 例：R1 → “当 车速(speed) > 120 时，系统必须使「超速报警(overspeed_alarm)为真」成立。”
#
# 表达式分两类渲染：
#   render_term  数值类表达式（变量、常量、加减乘），结果是“名词”，如“车速(speed) - 10”
#   render_bool  布尔类表达式（比较、且或非、蕴含），结果是“一句判断”，如“车速(speed) > 120”

from __future__ import annotations

from .model import Expr, Requirement, Spec

# 比较符的展示形式（用数学符号 ≤ ≥ ≠）
_OPS = {"<": "<", "<=": "≤", "==": "=", "!=": "≠", ">=": "≥", ">": ">"}


def _label(name: str, spec: Spec) -> str:
    """变量的展示名，如“车速(speed)”；变量不存在时原样显示名字。"""
    v = spec.var_map().get(name)
    return v.label if v else name


def _const(value) -> str:
    if isinstance(value, bool):
        return "真" if value else "假"
    return str(value)


# 按 op 字段分派而不是 isinstance：Streamlit 热重载模块后，session 中的旧对象仍能正确复述
# （热重载会重新定义 Var 等类，旧对象属于旧类，isinstance 判断会失败；而 op 字段始终可用）
_TERM_OPS = {"var", "const", "+", "-", "*"}
_BOOL_OPS = {"not", "and", "or", "implies"} | set(_OPS)


def render_term(e: Expr, spec: Spec) -> str:
    """渲染数值类表达式。"""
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
    if op in _BOOL_OPS:  # 布尔表达式出现在数值位置（如 a == (b > 1)）时加括号
        return f"（{render_bool(e, spec)}）"
    raise ValueError(f"未知表达式节点 {op!r}")


def render_bool(e: Expr, spec: Spec) -> str:
    """渲染布尔类表达式。"""
    op = e.op
    if op == "var":  # 布尔变量单独出现，表示“它为真”
        return f"{_label(e.name, spec)}为真"
    if op == "const":
        return _const(e.value)
    if op == "not":
        if e.arg.op == "var":  # ¬变量 读作“变量为假”，比“并非（变量为真）”自然
            return f"{_label(e.arg.name, spec)}为假"
        return f"并非（{render_bool(e.arg, spec)}）"
    if op == "and":
        # 子项是“或”时加括号，避免“A 且 B 或 C”产生歧义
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
    """渲染且 / 或的一个子项；子项是 paren_for 指定的运算或蕴含时加括号。"""
    s = render_bool(e, spec)
    return f"（{s}）" if e.op in (paren_for, "implies") else s


def paraphrase(r: Requirement, spec: Spec) -> str:
    """例：当 车速(speed) > 120 时，系统必须使「超速报警(overspeed_alarm)为真」成立。"""
    if r.response is None:
        return "（尚未形式化）"
    head = f"当 {render_bool(r.condition, spec)} 时" if r.condition is not None else "在任何情况下"
    modal = "必须使" if r.modality == "shall" else "不得使"
    return f"{head}，系统{modal}「{render_bool(r.response, spec)}」成立。"


# 比较符取反（用于 ¬(x > 5) 即 x ≤ 5）和左右互换（用于 5 < x 即 x > 5）
_FLIP = {">": "<=", ">=": "<", "<": ">=", "<=": ">", "==": "!=", "!=": "=="}
_MIRROR = {">": "<", ">=": "<=", "<": ">", "<=": ">=", "==": "==", "!=": "!="}


def _comparisons(e: Expr, positive: bool = True):
    """收集触发条件中“变量 与 数值常量”的比较，并按所在的否定层数调整方向。"""
    # 这是一个生成器（用 yield 逐个产出结果）。每个结果是 (变量名, 比较符, 常量)，
    # 并统一成“变量在左、常量在右”的形式；positive=False 表示处在奇数层否定之下，比较符要取反
    if e.op == "not":
        yield from _comparisons(e.arg, not positive)
    elif e.op in ("and", "or"):
        for a in e.args:
            yield from _comparisons(a, positive)
    elif e.op in _OPS:
        var_, const_, op = None, None, e.op
        if e.lhs.op == "var" and e.rhs.op == "const":
            var_, const_ = e.lhs, e.rhs
        elif e.rhs.op == "var" and e.lhs.op == "const":  # 常量在左：左右互换
            var_, const_, op = e.rhs, e.lhs, _MIRROR[e.op]
        if var_ is not None and isinstance(const_.value, (int, float)) and not isinstance(const_.value, bool):
            yield var_.name, op if positive else _FLIP[op], const_.value


def boundary_notes(r: Requirement, spec: Spec) -> list[str]:
    """关键边界：阈值本身是否触发（选题报告 3.3 节第 2 步）。"""
    # “超过 120”应译为 > 还是 ≥？这类错误很常见，复述里不一定显眼，所以单独提示边界值的情况。
    # 例：“车速(speed) 恰好为 120 km/h 时，「车速(speed) > 120」不成立（不含边界）”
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
