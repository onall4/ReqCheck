"""消融实验（选题报告 5.3 节）。

- 去掉术语模型：每个条目由 LLM 自行定义变量并形式化，没有全局术语表；变量按名字合并。
- 直接输出 SMT-LIB：提供术语表，但让 LLM 直接写 SMT-LIB 断言，跳过结构化需求模型；
  解析后转换回 IR，以便复用同一套冲突检测与等价性比较。

两项都沿用 ReqCheck 流水线 M2 阶段的条目分类，只替换形式化方式。
"""

# 消融实验的目的：去掉 ReqCheck 的某个设计，看效果变差多少，从而说明该设计的必要性（RQ3）。
# 本文件的 Pydantic 类会导出为 schema 发给 LLM，所以只用 # 注释。

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Literal, Optional

import z3
from pydantic import BaseModel, ConfigDict, Field

from . import prompts
from .check import check_spec
from .compile import Compiled
from .extract import AssumptionDraft, RequirementDraft, TermModel, with_actual_scope, with_allowed_form
from .llm import LLMClient, LLMError, PendingLLM, ask_json
from .model import Assumption, Expr, Requirement, Spec, Variable
from .split import Item


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


@dataclass
class AblationResult:
    # 一次消融实验在一个用例上的结果：得到的需求模型，以及翻译过程的统计
    spec: Spec
    first_try_failures: int = 0  # 第一次输出未通过校验（语法 / 类型 / 变量引用）的条目数
    gave_up: list[str] = field(default_factory=list)  # 3 次尝试后仍不合法的条目
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- 去掉术语模型


# LLM 的输出：自己定义的变量 + 需求或假设的形式化
class NoTermsDraft(_M):
    variables: list[Variable] = Field(description="这条条目用到的变量，名字由你自行决定")
    requirement: Optional[RequirementDraft] = None
    assumption: Optional[AssumptionDraft] = None


# 在 JSON 字典上递归替换变量名（与 evaluation._rename 的 walk 相同的思路）
def _rename_expr(data, mapping: dict[str, str]):
    if isinstance(data, dict):
        if data.get("op") == "var" and data.get("name") in mapping:
            return {**data, "name": mapping[data["name"]]}
        return {k: _rename_expr(v, mapping) for k, v in data.items()}
    if isinstance(data, list):
        return [_rename_expr(x, mapping) for x in data]
    return data


def formalize_without_terms(client: LLMClient, case: str, items: list[Item], kinds: dict[str, str]) -> AblationResult:
    # 消融一：不建立全局术语表，每个条目单独形式化并自行起变量名，最后按名字把变量合并起来。
    # 预期问题：同一事物在不同条目里名字不同（speed / vehicle_speed），求解器认为它们无关，冲突漏报
    res = AblationResult(Spec(variables=[]))
    variables: dict[str, Variable] = {}
    reqs: list[Requirement] = []
    asms: list[Assumption] = []
    pending: list[str] = []
    for it in items:
        kind = kinds.get(it.id)
        if kind not in ("requirement", "assumption"):
            continue
        attempts = []  # 每次校验是否失败；attempts[0] 用来统计“第一次输出就不合法”的条目数

        # it=it, kind=kind：把当前循环变量的值绑定到默认参数上，避免闭包在循环中取到后来的值
        def validate(d: NoTermsDraft, it=it, kind=kind) -> list[str]:
            errs = []
            if kind == "requirement" and d.requirement is None:
                errs.append("这是一条需求，必须给出 requirement 字段")
            if kind == "assumption" and d.assumption is None:
                errs.append("这是一条领域假设，必须给出 assumption 字段")
            if not errs:
                mini = Spec(variables=d.variables,
                            requirements=[with_allowed_form(d.variables, d.requirement.to_requirement(it.id, it.text, None))]
                            if d.requirement else [],
                            assumptions=[d.assumption.to_assumption(it.id, it.text, "document")] if d.assumption else [])
                errs = [str(i) for i in check_spec(mini)]
            attempts.append(bool(errs))
            return errs

        try:
            d = ask_json(client, system=prompts.noterms_system(prompts.schema_block(NoTermsDraft)),
                         user=f"条目类别：{'需求' if kind == 'requirement' else '领域假设'}\n编号：{it.id}\n原文：{it.text}",
                         model=NoTermsDraft, tag=f"ablate-noterms:{case}:{it.id}", validate=validate)
        except PendingLLM as p:
            pending += p.keys
            continue
        except LLMError as ex:
            res.gave_up.append(it.id)
            res.notes.append(f"{it.id}：{ex}")
            continue
        if attempts and attempts[0]:
            res.first_try_failures += 1
        # 按名字合并变量；同名但定义不同（类别或类型不一致）的改名，避免错误共享
        mapping = {}
        for v in d.variables:
            old = variables.get(v.name)
            if old is None:
                variables[v.name] = v
            elif (old.kind, old.type, old.enum_values) != (v.kind, v.type, v.enum_values):
                new_name = f"{v.name}__{it.id.lower()}"
                mapping[v.name] = new_name
                variables[new_name] = v.model_copy(update={"name": new_name})
        if d.requirement is not None:
            data = _rename_expr(with_allowed_form(d.variables, d.requirement.to_requirement(it.id, it.text, None)).model_dump(), mapping)
            reqs.append(Requirement.model_validate(data))
        if d.assumption is not None:
            data = _rename_expr(d.assumption.to_assumption(it.id, it.text, "document").model_dump(), mapping)
            asms.append(with_actual_scope(list(variables.values()), Assumption.model_validate(data)))
    if pending:
        raise PendingLLM(pending)
    res.spec = Spec(variables=list(variables.values()), requirements=reqs, assumptions=asms)
    return res


# ---------------------------------------------------------------- 直接输出 SMT-LIB


# LLM 的输出：一条 SMT-LIB 断言（而不是结构化的需求模型）
class SmtDraft(_M):
    smt: Optional[str] = Field(default=None, description="一条 SMT-LIB 断言，如 (assert (=> (> speed 120) alarm))")
    status: Literal["formalized", "needs_clarification", "out_of_scope"] = "formalized"
    issues: list[str] = Field(default_factory=list)


# ---- 消融二：跳过结构化需求模型，让 LLM 直接写 SMT-LIB。
# 写出的公式解析后转换回 IR，以便复用同一套冲突检测和等价性比较。
# 因为整条需求被当作一个无条件的公式（pattern=universal，没有 condition），
# 区域验证无法得到触发条件，冲突区域无法证实，模板复述也退化成一整个逻辑式。

def smt_symbols(spec: Spec) -> tuple[str, dict]:
    """返回（给 LLM 看的符号表，传给 z3 解析器的声明）。"""
    c = Compiled(spec)
    decls: dict = {}
    lines = []
    for v in spec.variables:
        z = c.x.get(v.name) if v.kind == "input" else c.y.get(v.name)
        decls[v.name] = z
        if v.type == "enum":
            for val, k in c._sort_consts[z.sort().name()].items():
                decls[val] = k
            sort = f"枚举，取值 {' / '.join(v.enum_values or [])}"
        else:
            sort = {"bool": "Bool", "int": "Int", "real": "Real"}[v.type]
        lines.append(f"- {v.name}：{sort}，{v.kind}，叫法：{'、'.join(v.synonyms)}"
                     + (f"，单位 {v.unit}" if v.unit else "") + (f"，范围 {list(v.range)}" if v.range else ""))
    return "\n".join(lines), decls


# Z3 内部运算种类 → IR 的比较符
_CMP = {z3.Z3_OP_LT: "<", z3.Z3_OP_LE: "<=", z3.Z3_OP_GT: ">", z3.Z3_OP_GE: ">=", z3.Z3_OP_EQ: "=="}


def z3_to_ir(e: z3.ExprRef, names: set[str], enum_values: set[str]) -> dict:
    """把 z3 表达式转换回 IR（dict 形式）。不支持的构造抛 ValueError。"""
    # 与 compile.Compiled.expr 方向相反：那里是 IR → Z3，这里是 Z3 → IR。同样按节点种类递归
    k = e.decl().kind() if z3.is_app(e) else None  # 运算种类，如 Z3_OP_AND
    args = [z3_to_ir(a, names, enum_values) for a in e.children()] if k not in (z3.Z3_OP_UNINTERPRETED,) else []
    if z3.is_true(e) or z3.is_false(e):
        return {"op": "const", "value": z3.is_true(e)}
    if z3.is_int_value(e):
        return {"op": "const", "value": e.as_long()}
    if z3.is_rational_value(e):
        f = e.as_fraction()
        return {"op": "const", "value": int(f) if f.denominator == 1 else float(Fraction(f))}
    if k == z3.Z3_OP_TO_REAL:
        return args[0]
    if k == z3.Z3_OP_UNINTERPRETED or (z3.is_const(e) and str(e) in names | enum_values):
        n = str(e)
        if n in enum_values and n not in names:
            return {"op": "const", "value": n}
        if n not in names:
            raise ValueError(f"未知符号 {n}")
        return {"op": "var", "name": n}
    if k == z3.Z3_OP_AND:
        return {"op": "and", "args": args}
    if k == z3.Z3_OP_OR:
        return {"op": "or", "args": args}
    if k == z3.Z3_OP_NOT:
        return {"op": "not", "arg": args[0]}
    if k == z3.Z3_OP_IMPLIES:
        return {"op": "implies", "lhs": args[0], "rhs": args[1]}
    if k in _CMP and len(args) == 2:
        return {"op": _CMP[k], "lhs": args[0], "rhs": args[1]}
    if k == z3.Z3_OP_DISTINCT and len(args) == 2:
        return {"op": "!=", "lhs": args[0], "rhs": args[1]}
    if k == z3.Z3_OP_ADD:
        return {"op": "+", "args": args}
    if k == z3.Z3_OP_SUB and len(args) == 2:
        return {"op": "-", "lhs": args[0], "rhs": args[1]}
    if k == z3.Z3_OP_MUL and len(args) == 2 and args[0]["op"] == "const":
        return {"op": "*", "coef": args[0]["value"], "arg": args[1]}
    # if-then-else（布尔值）改写为 (c → t) ∧ (¬c → f)，因为 IR 中没有 ite 节点
    if k == z3.Z3_OP_ITE and z3.is_bool(e):
        c, t, f = args
        return {"op": "and", "args": [{"op": "implies", "lhs": c, "rhs": t},
                                      {"op": "implies", "lhs": {"op": "not", "arg": c}, "rhs": f}]}
    raise ValueError(f"不支持的构造 {e.decl().name()}")


# 解析 SMT-LIB 文本并转换为 IR 表达式。最后借 Requirement 的 Pydantic 校验把 dict 转成 Expr 对象
def parse_smt(text: str, spec: Spec, decls: dict) -> Expr:
    fs = z3.parse_smt2_string(text, decls=decls)
    if len(fs) == 0:
        raise ValueError("没有 assert 语句")
    f = z3.And(*fs) if len(fs) > 1 else fs[0]
    names = {v.name for v in spec.variables}
    enum_values = {val for v in spec.variables for val in (v.enum_values or [])}
    data = z3_to_ir(f, names, enum_values)
    return Requirement.model_validate({"id": "_", "text": "_", "pattern": "universal", "modality": "shall",
                                       "response": data}).response


def formalize_smt(client: LLMClient, case: str, items: list[Item], terms: TermModel,
                  base: Spec) -> AblationResult:
    """base：ReqCheck 流水线得到的需求模型（提供变量与领域假设，需求部分将被替换）。"""
    symbols, decls = smt_symbols(base)
    res = AblationResult(base)
    reqs: list[Requirement] = []
    pending: list[str] = []
    for it in items:
        if terms.kind_of(it.id) != "requirement":
            continue
        attempts = []

        def validate(d: SmtDraft) -> list[str]:
            errs = []
            if d.status == "formalized":
                if not d.smt:
                    errs.append("status 为 formalized 时必须给出 smt")
                else:
                    try:
                        parse_smt(d.smt, base, decls)
                    except (z3.Z3Exception, ValueError) as ex:
                        errs.append(f"SMT-LIB 无法解析或含不支持的构造：{ex}")
            elif not d.issues:
                errs.append("status 不是 formalized 时必须在 issues 中写出原因")
            attempts.append(bool(errs))
            return errs

        try:
            d = ask_json(client, system=prompts.smt_system(prompts.schema_block(SmtDraft), symbols),
                         user=f"编号：{it.id}\n原文：{it.text}", model=SmtDraft, tag=f"ablate-smt:{case}:{it.id}",
                         validate=validate)
        except PendingLLM as p:
            pending += p.keys
            continue
        except LLMError as ex:
            res.gave_up.append(it.id)
            res.notes.append(f"{it.id}：{ex}")
            reqs.append(Requirement(id=it.id, text=it.text, pattern="universal", modality="shall",
                                    status="needs_clarification", issues=[str(ex)]))
            continue
        if attempts and attempts[0]:
            res.first_try_failures += 1
        if d.status == "formalized":
            reqs.append(Requirement(id=it.id, text=it.text, pattern="universal", modality="shall",
                                    response=parse_smt(d.smt, base, decls)))
        else:
            reqs.append(Requirement(id=it.id, text=it.text, pattern="universal", modality="shall",
                                    status=d.status, issues=d.issues))
    if pending:
        raise PendingLLM(pending)
    res.spec = base.model_copy(update={"requirements": reqs})
    return res
