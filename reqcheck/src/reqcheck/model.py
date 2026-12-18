"""需求元模型（选题报告 3.2 节）。

术语模型（Variable）、领域假设（Assumption）、结构化需求（Requirement）
以及受限表达式 AST（Expr）。所有类型都是 Pydantic 模型，可导出 JSON Schema，
供 LLM 结构化输出使用。
"""

from __future__ import annotations

from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field


class _Node(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- 表达式 AST


class Var(_Node):
    op: Literal["var"] = "var"
    name: str


class Const(_Node):
    op: Literal["const"] = "const"
    value: Union[bool, int, float, str]


class Not(_Node):
    op: Literal["not"] = "not"
    arg: Expr


class And(_Node):
    op: Literal["and"] = "and"
    args: list[Expr] = Field(min_length=1)


class Or(_Node):
    op: Literal["or"] = "or"
    args: list[Expr] = Field(min_length=1)


class Implies(_Node):
    op: Literal["implies"] = "implies"
    lhs: Expr
    rhs: Expr


CmpOp = Literal["<", "<=", "==", "!=", ">=", ">"]


class Cmp(_Node):
    op: CmpOp
    lhs: Expr
    rhs: Expr


class Add(_Node):
    op: Literal["+"] = "+"
    args: list[Expr] = Field(min_length=2)


class Sub(_Node):
    op: Literal["-"] = "-"
    lhs: Expr
    rhs: Expr


class MulConst(_Node):
    op: Literal["*"] = "*"
    coef: Union[int, float] # coefficient
    arg: Expr


Expr = Annotated[
    Union[Var, Const, Not, And, Or, Implies, Cmp, Add, Sub, MulConst],
    Field(discriminator="op"),
]

for _m in (Var, Const, Not, And, Or, Implies, Cmp, Add, Sub, MulConst):
    _m.model_rebuild()


def free_vars(e: Expr) -> set[str]:
    """表达式中引用的变量名集合。"""
    if isinstance(e, Var):
        return {e.name}
    if isinstance(e, Const):
        return set()
    if isinstance(e, (Not, MulConst)):
        return free_vars(e.arg)
    if isinstance(e, (And, Or, Add)):
        return set().union(*(free_vars(a) for a in e.args))
    return free_vars(e.lhs) | free_vars(e.rhs)


# 便于在 Python 中手写 IR 的构造函数
def var(name: str) -> Var:
    return Var(name=name)


def const(value: Union[bool, int, float, str]) -> Const:
    return Const(value=value)


def not_(a: Expr) -> Not:
    return Not(arg=a)


def and_(*args: Expr) -> And:
    return And(args=list(args))


def or_(*args: Expr) -> Or:
    return Or(args=list(args))


def implies(lhs: Expr, rhs: Expr) -> Implies:
    return Implies(lhs=lhs, rhs=rhs)


def cmp(op: str, lhs: Expr, rhs: Expr) -> Cmp:
    return Cmp(op=op, lhs=lhs, rhs=rhs)


# ---------------------------------------------------------------- 术语与需求


class Variable(_Node):
    name: str = Field(description="规范变量名，如 speed")
    kind: Literal["input", "output"] = Field(description="环境输入 / 系统输出")
    type: Literal["bool", "int", "real", "enum"]
    unit: Optional[str] = None # 单位
    range: Optional[tuple[float, float]] = Field(default=None, description="数值变量的取值范围 [lo, hi]")
    enum_values: Optional[list[str]] = None
    synonyms: list[str] = Field(default_factory=list, description="文档中出现的叫法，第一个用于展示") # 同义词
    source: Literal["document", "inferred"] = "document"

    @property
    def label(self) -> str:
        return f"{self.synonyms[0]}({self.name})" if self.synonyms else self.name


class Assumption(_Node):
    id: str
    scope: Literal["env", "output", "mixed"] = Field(
        description="env 只涉及输入；output 只涉及输出；mixed 同时涉及两者"
    )
    expr: Optional[Expr] = Field(default=None, description="无法形式化时为 null，并在 issues 中说明原因")
    text: str = Field(description="原文或推测依据")
    source: Literal["document", "inferred"] = "document"
    confirmed: bool = False # 对于推测的假设，是否人为确认过
    issues: list[str] = Field(default_factory=list)

    @property
    def usable(self) -> bool:
        """已形式化，且为文档明确给出或推测后经用户确认的假设才参与求解。"""
        return self.expr is not None and (self.source == "document" or self.confirmed)


class Location(_Node):
    section: Optional[str] = None
    line: Optional[int] = None

    def __str__(self) -> str:
        parts = []
        if self.section:
            parts.append(f"§{self.section}")
        if self.line is not None:
            parts.append(f"L{self.line}")
        return " ".join(parts)


class Requirement(_Node):
    id: str
    text: str
    location: Optional[Location] = None
    pattern: Literal["universal", "conditional", "prohibition"]
    condition: Optional[Expr] = Field(default=None, description="触发条件；首版只允许引用 input 变量")
    modality: Literal["shall", "shall_not"]
    response: Optional[Expr] = Field(default=None, description="系统输出约束；首版只允许引用 output 变量")
    status: Literal["formalized", "needs_clarification", "out_of_scope"] = "formalized"
    issues: list[str] = Field(default_factory=list)


class Spec(_Node):
    variables: list[Variable]
    assumptions: list[Assumption] = Field(default_factory=list)
    requirements: list[Requirement] = Field(default_factory=list)

    def var_map(self) -> dict[str, Variable]:
        return {v.name: v for v in self.variables}

    def inputs(self) -> list[Variable]:
        return [v for v in self.variables if v.kind == "input"]

    def outputs(self) -> list[Variable]:
        return [v for v in self.variables if v.kind == "output"]

    def usable_assumptions(self) -> list[Assumption]:
        return [a for a in self.assumptions if a.usable]

    def formalized(self) -> list[Requirement]:
        return [r for r in self.requirements if r.status == "formalized"]

    def item(self, id_: str) -> Union[Requirement, Assumption]:
        for x in [*self.requirements, *self.assumptions]:
            if x.id == id_:
                return x
        raise KeyError(id_)
