"""需求元模型（选题报告 3.2 节）。

术语模型（Variable）、领域假设（Assumption）、结构化需求（Requirement）
以及受限表达式 AST（Expr）。所有类型都是 Pydantic 模型，可导出 JSON Schema，
供 LLM 结构化输出使用。
"""

# 本文件只有“数据格式的规定”，没有算法。可以把它理解为一份填表模板：
#   - LLM 按这份模板填写 JSON；
#   - Pydantic 负责检查填得对不对（类型不对、多填了栏目都会报错）；
#   - 后续所有模块（compile、solve、check……）都按这份模板读写数据。
#
# 文件分两部分：
#   1. 表达式 AST：用一棵树表示“speed > 120 且 提示关闭”这样的小公式；
#   2. 术语与需求：Variable（变量）、Assumption（领域假设）、Requirement（需求）、Spec（整份模型）。

# 让类型注解延迟求值：类定义里可以引用后面才定义的名字（如 Not 里引用 Expr）
from __future__ import annotations

from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Node(BaseModel):
    # 所有模型类的公共基类。
    # extra="forbid"：JSON 中出现模板之外的字段时直接报错，
    # 防止 LLM 自创字段（如把 "condition" 拼成 "conditon"）而被悄悄忽略
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- 表达式 AST
#
# 表达式用树表示。例如“speed > 120 且 alert_enabled 为假”：
#
#                 And
#               /     \
#           Cmp(>)     Not
#           /    \       |
#   Var(speed) Const(120) Var(alert_enabled)
#
# 每个类是一种树节点，都带一个 op 字段标明自己的种类。
# 写成 JSON 时，op 决定按哪个类解析（见下面 Expr 的 discriminator）。


class Var(_Node):
    # 变量引用，如 {"op": "var", "name": "speed"}。name 必须是术语表中的变量名
    op: Literal["var"] = "var"
    name: str


class _Nary(_Node):
    # 多元运算（and / or / +）的公共基类：LLM 有时写成 lhs、rhs 两个字段，含义明确，解析时转成 args
    @model_validator(mode="before")
    @classmethod
    def _accept_lhs_rhs(cls, data):
        if isinstance(data, dict) and "args" not in data and "lhs" in data and "rhs" in data:
            rest = {k: v for k, v in data.items() if k not in ("lhs", "rhs")}
            return {**rest, "args": [data["lhs"], data["rhs"]]}
        return data


class Const(_Node):
    # 常量：布尔、整数、实数，或枚举值（字符串，只能与枚举变量比较）
    op: Literal["const"] = "const"
    value: Union[bool, int, float, str]


class Not(_Node):
    # 逻辑非：¬arg
    op: Literal["not"] = "not"
    arg: Expr  # 子节点本身又是一个表达式，树由此一层套一层


class And(_Nary):
    # 逻辑与：args[0] ∧ args[1] ∧ ……
    op: Literal["and"] = "and"
    # 至少 1 项：空的 And 没有意义，多半是 LLM 填错；只有 1 项时等价于该项本身，允许
    args: list[Expr] = Field(min_length=1)


class Or(_Nary):
    # 逻辑或：args[0] ∨ args[1] ∨ ……
    op: Literal["or"] = "or"
    args: list[Expr] = Field(min_length=1)  # 理由同 And


class Implies(_Node):
    # 蕴含：lhs → rhs（如果 lhs 则 rhs）。领域假设常用，如 A1：overspeed_alarm → sound_light
    op: Literal["implies"] = "implies"
    lhs: Expr
    rhs: Expr


# 比较运算符。== / != 既可比较数值，也可比较布尔值和枚举值
CmpOp = Literal["<", "<=", "==", "!=", ">=", ">"]


class Cmp(_Node):
    # 比较：lhs op rhs，如 speed > 120、dashboard == "warning"
    op: CmpOp  # 这里 op 不是固定值，而是 6 个比较符之一
    lhs: Expr
    rhs: Expr


class Add(_Nary):
    # 加法：args[0] + args[1] + ……；至少 2 项，只有 1 项的“加法”没有意义
    op: Literal["+"] = "+"
    args: list[Expr] = Field(min_length=2)


class Sub(_Node):
    # 减法：lhs - rhs
    op: Literal["-"] = "-"
    lhs: Expr
    rhs: Expr


class MulConst(_Node):
    # 乘以常数：coef * arg。
    # 只允许“常数 × 表达式”，不允许“变量 × 变量”，这样所有算术都是线性的，
    # Z3 对线性算术的求解是可判定的（报告 4.1 节：环境输入只支持线性算术）
    op: Literal["*"] = "*"
    coef: Union[int, float] # coefficient（系数）
    arg: Expr


# Expr 是“任意一种表达式节点”的总称。
# discriminator="op"：Pydantic 解析 JSON 时先看 op 字段，再决定按哪个类解析，
# 例如 {"op": "var", ...} → Var，{"op": ">", ...} → Cmp。
# 没有它，Pydantic 只能逐个类去试，报错信息会很混乱，LLM 也更难据此修正。
Expr = Annotated[
    Union[Var, Const, Not, And, Or, Implies, Cmp, Add, Sub, MulConst],
    Field(discriminator="op"),
]

# 上面的类在定义时引用了当时还不存在的 Expr（循环引用：Not 里有 Expr，Expr 里有 Not）。
# 等 Expr 定义完后，让每个类重新解析一次类型注解，补全这些引用。
for _m in (Var, Const, Not, And, Or, Implies, Cmp, Add, Sub, MulConst):
    _m.model_rebuild()


def free_vars(e: Expr) -> set[str]:
    """表达式中引用的变量名集合。"""
    # 递归遍历表达式树：叶子是变量就记下名字，是常量就返回空集，其他节点对子节点取并集。
    # 例：speed > 120 且 ¬alert_enabled → {"speed", "alert_enabled"}
    # 用途：检查“触发条件只引用输入变量”等首版限制（check.py、solve.py 的区域验证）
    if isinstance(e, Var):
        return {e.name}
    if isinstance(e, Const):
        return set()
    if isinstance(e, (Not, MulConst)):  # 只有一个子节点 arg
        return free_vars(e.arg)
    if isinstance(e, (And, Or, Add)):  # 子节点在 args 列表中
        return set().union(*(free_vars(a) for a in e.args))
    return free_vars(e.lhs) | free_vars(e.rhs)  # 其余（Implies、Cmp、Sub）都有 lhs / rhs


# 便于在 Python 中手写 IR 的构造函数
# 例如 and_(cmp(">", var("speed"), const(120)), not_(var("alert_enabled")))
# 主要在测试和数据集脚本里使用，比直接写 And(args=[...]) 简洁。
def var(name: str) -> Var:
    return Var(name=name)


def const(value: Union[bool, int, float, str]) -> Const:
    return Const(value=value)


def not_(a: Expr) -> Not:  # 名字末尾带下划线，是为了避开 Python 关键字 not / and / or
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
    # 术语表中的一个变量。例：
    #   {"name": "speed", "kind": "input", "type": "real", "unit": "km/h",
    #    "range": [0, 300], "synonyms": ["车速", "行驶速度"]}
    name: str = Field(description="规范变量名，如 speed")
    # input：环境输入，由外界决定（车速、开关）；output：系统输出，由系统决定（报警、提示）。
    # 这一区分是冲突定义的基础：存在某个输入，使系统无论怎样输出都无法满足全部需求。
    kind: Literal["input", "output"] = Field(description="环境输入 / 系统输出")
    # enum 表示只能取有限几个值之一，取值列在 enum_values 中。
    # 首版的系统输出只允许 bool / enum（见 check.py 与 pipeline._restrict_first_version）
    type: Literal["bool", "int", "real", "enum"]
    unit: Optional[str] = None # 单位；仅用于展示和人工核对，不参与求解
    # 取值范围会编译为约束 lo ≤ x ≤ hi：输入的范围并入 D(x)，输出的范围作为硬约束
    range: Optional[tuple[float, float]] = Field(default=None, description="数值变量的取值范围 [lo, hi]")
    # 仅 type == "enum" 时填写，如 ["normal", "warning", "off"]
    enum_values: Optional[list[str]] = None
    # 同义词表解决“车速”“行驶速度”指同一个量、却被译成不同变量的问题（报告第 2 节第 1 个挑战）
    synonyms: list[str] = Field(default_factory=list, description="文档中出现的叫法，第一个用于展示") # 同义词
    source: Literal["document", "inferred"] = "document"  # 文档明确给出，还是 LLM 推测

    @property
    def label(self) -> str:
        # 展示用名称，如“车速(speed)”；没有同义词时只显示变量名
        return f"{self.synonyms[0]}({self.name})" if self.synonyms else self.name


class Assumption(_Node):
    # 领域假设 / 背景约束：对世界的描述，不是对系统的要求。
    # 例：A1“超速报警属于声光提示的一种”，expr 为 overspeed_alarm → sound_light。
    # 冲突子集中包含假设时，报告只说明“冲突依赖该假设”，不判定是谁错了。
    id: str
    # scope 决定假设在求解时并入哪个约束（见 compile.py）：
    #   env    只涉及输入 → 并入环境约束 D(x)，例如“车速不超过 300”
    #   output 只涉及输出 → 并入背景约束 B(y)，例如 A1
    #   mixed  同时涉及两者 → 并入 B(x,y)；含 mixed 时首版不做区域验证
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
        # 推测假设未经确认就使用，可能凭空制造或掩盖冲突（报告第 2 节“背景约束不完备”）
        return self.expr is not None and (self.source == "document" or self.confirmed)


class Location(_Node):
    # 需求在原文中的位置，用于在报告和界面中定位原文
    section: Optional[str] = None  # 章节号，如 "2.1"
    line: Optional[int] = None  # 行号，从 1 开始

    def __str__(self) -> str:
        # 展示为“§2.1 L1”；缺哪部分就省略哪部分
        parts = []
        if self.section:
            parts.append(f"§{self.section}")
        if self.line is not None:
            parts.append(f"L{self.line}")
        return " ".join(parts)


class Requirement(_Node):
    # 一条结构化需求，模板参考 EARS。语义（编译规则见 compile.Compiled.requirement）：
    #   shall     ：condition → response    条件成立时，response 必须成立
    #   shall_not ：condition → ¬response   条件成立时，response 不得成立
    #   没有 condition 时省去“condition →”，即任何情况下都要满足
    id: str
    text: str  # 原文，报告中高亮展示
    location: Optional[Location] = None
    # universal：无条件（如“报警时必须同时亮灯”）；conditional：“当……时必须……”；prohibition：“当……时不得……”
    pattern: Literal["universal", "conditional", "prohibition"]
    condition: Optional[Expr] = Field(default=None, description="触发条件；首版只允许引用 input 变量")
    modality: Literal["shall", "shall_not"]
    response: Optional[Expr] = Field(default=None, description="系统输出约束；首版只允许引用 output 变量")
    # 只有 formalized 的需求参与冲突检测；其余两种在报告中单独列出
    status: Literal["formalized", "needs_clarification", "out_of_scope"] = "formalized"
    issues: list[str] = Field(default_factory=list)  # 待澄清的问题，如“‘及时’缺少时间界限”


class Spec(_Node):
    # 整份需求模型：术语表 + 领域假设 + 需求。examples/car.json 就是一个 Spec。
    # 它是 LLM 部分（M1–M4）与求解部分（M5–M7）的分界：给定同一个 Spec，后续检测结论完全确定。
    variables: list[Variable]
    assumptions: list[Assumption] = Field(default_factory=list)
    requirements: list[Requirement] = Field(default_factory=list)

    # ---- 以下是方便取数据的小工具

    def var_map(self) -> dict[str, Variable]:
        # 变量名 → 变量定义
        return {v.name: v for v in self.variables}

    def inputs(self) -> list[Variable]:
        # 全部环境输入变量（x）
        return [v for v in self.variables if v.kind == "input"]

    def outputs(self) -> list[Variable]:
        # 全部系统输出变量（y）
        return [v for v in self.variables if v.kind == "output"]

    def usable_assumptions(self) -> list[Assumption]:
        # 参与求解的假设（见 Assumption.usable）
        return [a for a in self.assumptions if a.usable]

    def formalized(self) -> list[Requirement]:
        # 参与冲突检测的需求
        return [r for r in self.requirements if r.status == "formalized"]

    def item(self, id_: str) -> Union[Requirement, Assumption]:
        # 按编号查找需求或假设（冲突子集里两者混在一起，如 ["R1", "R2", "A1"]）
        for x in [*self.requirements, *self.assumptions]:
            if x.id == id_:
                return x
        raise KeyError(id_)
