"""静态校验（选题报告 3.3 节第 1 步）。

检查变量存在性、类型一致性和首版的范围限制。返回问题列表而不是抛异常，
便于把问题反馈给 LLM 重新生成，或展示给用户。
"""

# 静态校验只看“写法”是否合法，不求解、不判断语义是否正确。它能拦下的典型错误：
#   - 引用了术语表中没有的变量（LLM 自己编了一个变量名）；
#   - 类型不匹配，如 speed > true、alarm + 1、dashboard == "red"（枚举中没有 red）；
#   - 违反首版限制，如触发条件里引用了输出变量、系统输出是数值类型。
# 调用方：extract.py（不合格就让 LLM 重写）、pipeline.py（兜底）、explain.py（检查修改方案）、
#         __main__.py 的 lint 命令、app.py（界面上手改模型后检查）。

from __future__ import annotations

from dataclasses import dataclass

from .model import Add, And, Cmp, Const, Expr, Implies, MulConst, Not, Or, Spec, Sub, Var, Variable, free_vars


@dataclass(frozen=True)  # frozen：创建后不可修改，可以放进集合、做比较
class Issue:
    """一条校验问题，如 Issue("R1", "触发条件类型错误：未定义的变量 velocity")。"""

    target: str  # 变量名 / 假设或需求编号
    message: str

    def __str__(self) -> str:
        return f"[{self.target}] {self.message}"


class _TypeError(Exception):
    """类型推断中发现的错误；只在本文件内部使用，最终转成 Issue。"""

    pass


# 类型记号："bool" | "num" | "enum:a|b|c" | "str:<value>"（仅出现在与枚举比较时）
# int 和 real 都记为 num，允许互相比较和运算；
# 枚举类型带上取值列表，两个枚举只有取值列表完全相同才算同一类型；
# 字符串常量记为 str:值，只能与包含该值的枚举比较。
def _enum_type(v: Variable) -> str:
    return "enum:" + "|".join(v.enum_values or [])


def _infer(e: Expr, vars_: dict[str, Variable]) -> str:
    """推断表达式的类型，同时检查其子表达式的类型；发现错误时抛出 _TypeError。

    与 compile.Compiled.expr 一样按节点类型递归，只是这里算的是“类型”而不是 Z3 表达式。
    """
    if isinstance(e, Var):
        v = vars_.get(e.name)
        if v is None:
            raise _TypeError(f"未定义的变量 {e.name}")
        # bool → bool；int / real → num；其余（enum）→ enum:取值列表
        return {"bool": "bool", "int": "num", "real": "num"}.get(v.type) or _enum_type(v)
    if isinstance(e, Const):
        if isinstance(e.value, bool):  # 先判断 bool：Python 中 True 也是 int
            return "bool"
        if isinstance(e.value, (int, float)):
            return "num"
        return f"str:{e.value}"
    # 逻辑运算：子表达式必须都是 bool，结果也是 bool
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
    # 算术运算：子表达式必须都是 num，结果也是 num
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
    # 比较运算：结果是 bool，两侧的要求分情况讨论
    if isinstance(e, Cmp):
        lt, rt = _infer(e.lhs, vars_), _infer(e.rhs, vars_)
        if lt == rt == "num":  # 数值之间：六种比较都可以
            return "bool"
        if e.op not in ("==", "!="):  # 非数值只能判断相等 / 不等
            raise _TypeError(f"运算 {e.op} 只能用于数值，实际为 {lt} 与 {rt}")
        if lt == rt and (lt == "bool" or lt.startswith("enum:")):  # 同类型的布尔值或枚举
            return "bool"
        # 枚举变量与字符串常量比较（哪一侧在左都行）：常量必须是该枚举的取值之一
        for a, b in ((lt, rt), (rt, lt)):
            if a.startswith("enum:") and b.startswith("str:"):
                values = a[len("enum:"):].split("|")
                if b[len("str:"):] not in values:
                    raise _TypeError(f"枚举值 {b[len('str:'):]} 不在 {values} 中")
                return "bool"
        raise _TypeError(f"无法比较 {lt} 与 {rt}")
    raise _TypeError(f"未知表达式 {e!r}")


def _expect(e: Expr, want: str, vars_: dict[str, Variable]) -> None:
    """要求表达式 e 的类型为 want，否则抛出 _TypeError。"""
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
    if len(vars_) != len(spec.variables):  # 字典会合并同名变量，长度变小说明有重名
        issues.append(Issue("variables", "变量名重复"))
    seen_syn: dict[str, str] = {}  # 同义词 → 所属变量
    for v in spec.variables:
        if v.type == "enum" and not v.enum_values:
            issues.append(Issue(v.name, "枚举变量缺少 enum_values"))
        if v.range is not None and v.range[0] > v.range[1]:
            issues.append(Issue(v.name, f"取值范围 {v.range} 下界大于上界"))
        if first_version and v.kind == "output" and v.type not in ("bool", "enum"):
            issues.append(Issue(v.name, "首版系统输出只支持 bool / enum"))
        # 同一个叫法不能属于两个变量，否则说明术语表把同一事物拆成了两个变量
        for s in v.synonyms:
            if s in seen_syn and seen_syn[s] != v.name:
                issues.append(Issue(v.name, f"同义词“{s}”同时属于 {seen_syn[s]}"))
            seen_syn[s] = v.name

    # 需求和假设共用一套编号（冲突子集里两者混在一起），所以一起查重
    ids = [x.id for x in [*spec.requirements, *spec.assumptions]]
    for dup in sorted({i for i in ids if ids.count(i) > 1}):
        issues.append(Issue(dup, "编号重复"))

    def typed(target: str, e: Expr, what: str) -> bool:
        """检查 e 是否为 bool 类型的表达式；不是则记一条问题。返回是否通过。"""
        try:
            _expect(e, "bool", vars_)
            return True
        except _TypeError as ex:
            issues.append(Issue(target, f"{what}类型错误：{ex}"))
            return False

    # 领域假设
    for a in spec.assumptions:
        if a.expr is None:  # 未形式化的假设不参与求解，无需检查
            continue
        if not typed(a.id, a.expr, "表达式"):
            continue
        # scope 必须与实际引用的变量一致，否则在 compile.py 中会被并入错误的约束
        used = free_vars(a.expr)
        if a.scope == "env" and used - inputs:
            issues.append(Issue(a.id, f"env 类假设引用了非输入变量 {sorted(used - inputs)}"))
        if a.scope == "output" and used - outputs:
            issues.append(Issue(a.id, f"output 类假设引用了非输出变量 {sorted(used - outputs)}"))

    # 需求（只检查已形式化的；待澄清、超出范围的需求本来就不参与检测）
    for r in spec.formalized():
        if r.pattern == "conditional" and r.condition is None:
            issues.append(Issue(r.id, "conditional 模板缺少触发条件"))
        # 首版限制：触发条件只引用输入、响应只引用输出。
        # 这保证区域验证中的候选区域 C(x) 只依赖输入（solve.Checker.verify_region）
        if r.condition is not None and typed(r.id, r.condition, "触发条件"):
            extra = free_vars(r.condition) - inputs
            if first_version and extra:
                issues.append(Issue(r.id, f"首版触发条件只能引用输入变量，实际引用了 {sorted(extra)}"))
        # shall_not 对整个响应取反：不得（若 A 则 B）= A 成立且 B 不成立，等于强制 A 发生，几乎不会是原意。
        # 原文多为“A 时不得 B”，应写成 shall + A → ¬B
        if r.modality == "shall_not" and isinstance(r.response, Implies):
            issues.append(Issue(r.id, "modality 为 shall_not 时，response 不能是蕴含式：对“若 A 则 B”整体取反会变成"
                                      "“A 必须成立且 B 不成立”。若原意是“A 时不得 B”，请改为 modality = shall，"
                                      "response = A implies (not B)"))
        if r.response is None:
            issues.append(Issue(r.id, "已形式化的需求缺少响应"))
        elif typed(r.id, r.response, "响应"):
            extra = free_vars(r.response) - outputs
            if first_version and extra:
                issues.append(Issue(r.id, f"首版响应只能引用输出变量，实际引用了 {sorted(extra)}"))
    return issues
