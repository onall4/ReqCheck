"""静态校验（选题报告 3.3 节第 1 步）。

检查变量存在性、类型一致性和首版的范围限制。返回问题列表而不是抛异常，
便于把问题反馈给 LLM 重新生成，或展示给用户。
"""

from __future__ import annotations

from dataclasses import dataclass

from .model import Add, And, Cmp, Const, Expr, Implies, MulConst, Not, Or, Spec, Sub, Var, Variable, free_vars


@dataclass(frozen=True)
class Issue:
    target: str  # 变量名 / 假设或需求编号
    message: str

    def __str__(self) -> str:
        return f"[{self.target}] {self.message}"


class _TypeError(Exception):
    pass


# 类型记号："bool" | "num" | "enum:a|b|c" | "str:<value>"（仅出现在与枚举比较时）
def _enum_type(v: Variable) -> str:
    return "enum:" + "|".join(v.enum_values or [])


def _infer(e: Expr, vars_: dict[str, Variable]) -> str:
    if isinstance(e, Var):
        v = vars_.get(e.name)
        if v is None:
            raise _TypeError(f"未定义的变量 {e.name}")
        return {"bool": "bool", "int": "num", "real": "num"}.get(v.type) or _enum_type(v)
    if isinstance(e, Const):
        if isinstance(e.value, bool):
            return "bool"
        if isinstance(e.value, (int, float)):
            return "num"
        return f"str:{e.value}"
    if isinstance(e, Not):
        _expect(e.arg, "bool", vars_)
        return "bool"
    if isinstance(e, (And, Or)):
        for a in e.args:
            _expect(a, "bool", vars_)
        return "bool"
    if isinstance(e, Implies):
        _expect(e.lhs, "bool", vars_)
        _expect(e.rhs, "bool", vars_)
        return "bool"
    if isinstance(e, Add):
        for a in e.args:
            _expect(a, "num", vars_)
        return "num"
    if isinstance(e, Sub):
        _expect(e.lhs, "num", vars_)
        _expect(e.rhs, "num", vars_)
        return "num"
    if isinstance(e, MulConst):
        _expect(e.arg, "num", vars_)
        return "num"
    if isinstance(e, Cmp):
        lt, rt = _infer(e.lhs, vars_), _infer(e.rhs, vars_)
        if lt == rt == "num":
            return "bool"
        if e.op not in ("==", "!="):
            raise _TypeError(f"运算 {e.op} 只能用于数值，实际为 {lt} 与 {rt}")
        if lt == rt and (lt == "bool" or lt.startswith("enum:")):
            return "bool"
        for a, b in ((lt, rt), (rt, lt)):
            if a.startswith("enum:") and b.startswith("str:"):
                values = a[len("enum:"):].split("|")
                if b[len("str:"):] not in values:
                    raise _TypeError(f"枚举值 {b[len('str:'):]} 不在 {values} 中")
                return "bool"
        raise _TypeError(f"无法比较 {lt} 与 {rt}")
    raise _TypeError(f"未知表达式 {e!r}")


def _expect(e: Expr, want: str, vars_: dict[str, Variable]) -> None:
    got = _infer(e, vars_)
    if got != want:
        raise _TypeError(f"期望 {want}，实际为 {got}")


def check_spec(spec: Spec, first_version: bool = True) -> list[Issue]:
    """静态校验整个需求模型。first_version=True 时额外检查首版的范围限制。"""
    issues: list[Issue] = []
    vars_ = spec.var_map()
    inputs = {v.name for v in spec.inputs()}
    outputs = {v.name for v in spec.outputs()}

    # 术语模型
    if len(vars_) != len(spec.variables):
        issues.append(Issue("variables", "变量名重复"))
    seen_syn: dict[str, str] = {}
    for v in spec.variables:
        if v.type == "enum" and not v.enum_values:
            issues.append(Issue(v.name, "枚举变量缺少 enum_values"))
        if v.range is not None and v.range[0] > v.range[1]:
            issues.append(Issue(v.name, f"取值范围 {v.range} 下界大于上界"))
        if first_version and v.kind == "output" and v.type not in ("bool", "enum"):
            issues.append(Issue(v.name, "首版系统输出只支持 bool / enum"))
        for s in v.synonyms:
            if s in seen_syn and seen_syn[s] != v.name:
                issues.append(Issue(v.name, f"同义词“{s}”同时属于 {seen_syn[s]}"))
            seen_syn[s] = v.name

    ids = [x.id for x in [*spec.requirements, *spec.assumptions]]
    for dup in sorted({i for i in ids if ids.count(i) > 1}):
        issues.append(Issue(dup, "编号重复"))

    def typed(target: str, e: Expr, what: str) -> bool:
        try:
            _expect(e, "bool", vars_)
            return True
        except _TypeError as ex:
            issues.append(Issue(target, f"{what}类型错误：{ex}"))
            return False

    # 领域假设
    for a in spec.assumptions:
        if a.expr is None:
            continue
        if not typed(a.id, a.expr, "表达式"):
            continue
        used = free_vars(a.expr)
        if a.scope == "env" and used - inputs:
            issues.append(Issue(a.id, f"env 类假设引用了非输入变量 {sorted(used - inputs)}"))
        if a.scope == "output" and used - outputs:
            issues.append(Issue(a.id, f"output 类假设引用了非输出变量 {sorted(used - outputs)}"))

    # 需求
    for r in spec.formalized():
        if r.pattern == "conditional" and r.condition is None:
            issues.append(Issue(r.id, "conditional 模板缺少触发条件"))
        if r.condition is not None and typed(r.id, r.condition, "触发条件"):
            extra = free_vars(r.condition) - inputs
            if first_version and extra:
                issues.append(Issue(r.id, f"首版触发条件只能引用输入变量，实际引用了 {sorted(extra)}"))
        if r.response is None:
            issues.append(Issue(r.id, "已形式化的需求缺少响应"))
        elif typed(r.id, r.response, "响应"):
            extra = free_vars(r.response) - outputs
            if first_version and extra:
                issues.append(Issue(r.id, f"首版响应只能引用输出变量，实际引用了 {sorted(extra)}"))
    return issues
