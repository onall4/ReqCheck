"""IR → Z3 约束的确定性编译（选题报告 M5）。

记号与报告 3.4 节一致：
  x      环境输入变量
  y      系统输出变量（可用 fresh_outputs 复制出独立的一组，如 y0）
  D(x)   环境约束：输入取值范围 + env 类假设
  B(x,y) 背景约束：output / mixed 类假设（输出取值范围单独作为硬约束）
  R_i    需求：condition → response（shall_not 时对 response 取反）
"""

# 本文件把 model.py 定义的需求模型（Spec）翻译成 Z3 公式，是一次“模型转换”。
# 它是纯函数式的翻译，不调用 LLM，也不做求解；求解在 solve.py 中进行。
#
# 以 examples/car.json 为例，编译结果为：
#   x = {speed: Real, alert_enabled: Bool}
#   y = {overspeed_alarm: Bool, sound_light: Bool}
#   D(x) = 0 ≤ speed ≤ 300
#   B(y) = overspeed_alarm → sound_light                 （A1）
#   R1   = speed > 120 → overspeed_alarm
#   R2   = ¬alert_enabled → ¬sound_light

from __future__ import annotations

from fractions import Fraction
from typing import Union

import z3

from .model import Add, And, Assumption, Cmp, Const, Expr, Implies, MulConst, Not, Or, Requirement, Spec, Sub, Var, Variable

# Env：变量名 → Z3 变量。编译表达式时用它查“speed 对应哪个 Z3 变量”。
# 同一个变量名可以对应不同的 Z3 变量（如 y 与复制出的 y0），换一个 Env 就能把同一条需求编译到另一组输出上。
Env = dict[str, z3.ExprRef]

# 枚举类型的全局缓存：取值列表 → (Z3 枚举类型, {枚举值: Z3 常量})。
# Z3 中同名的枚举类型只能声明一次，而一个进程里会多次创建 Compiled（每次检测、每个修改方案都会），
# 所以把枚举类型放在模块级别共享，相同取值列表复用同一个类型。
_ENUM_SORTS: dict[tuple[str, ...], tuple[z3.SortRef, dict[str, z3.ExprRef]]] = {}


def conj(fs: list[z3.BoolRef]) -> z3.BoolRef:
    """合取（且）。空列表 → 真；1 项 → 该项本身；多项 → z3.And。"""
    # z3.And() 不接受空参数，单项时直接返回也让生成的公式更简洁
    return z3.BoolVal(True) if not fs else (fs[0] if len(fs) == 1 else z3.And(*fs))


def disj(fs: list[z3.BoolRef]) -> z3.BoolRef:
    """析取（或）。空列表 → 假；1 项 → 该项本身；多项 → z3.Or。"""
    return z3.BoolVal(False) if not fs else (fs[0] if len(fs) == 1 else z3.Or(*fs))


class Compiled:
    """一份 Spec 的编译结果：持有 Z3 变量，并提供生成 D、B、R_i 等约束的方法。

    用法（见 solve.Checker）：
        c = Compiled(spec)
        c.domain()            # D(x)
        c.background(c.y)     # B(x, y)
        c.requirements(c.y)   # ⋀ R_i(x, y)
    """

    def __init__(self, spec: Spec):
        self.spec = spec
        self.vars = spec.var_map()  # 变量名 → Variable 定义（查类型、范围用）
        # Z3 枚举类型名 → {枚举值字符串: Z3 常量}，编译 dashboard == "warning" 时用来查 "warning" 对应的常量
        self._sort_consts: dict[str, dict[str, z3.ExprRef]] = {}  # sort 名 → {枚举值: 常量}
        # 为每个输入、输出变量各创建一个同名的 Z3 变量
        self.x: Env = {v.name: self._mk(v, v.name) for v in spec.inputs()}
        self.y: Env = {v.name: self._mk(v, v.name) for v in spec.outputs()}

    # ------------------------------------------------------------ 变量
    def _enum_sort(self, values: list[str]) -> z3.SortRef:
        """取得（必要时创建）取值为 values 的 Z3 枚举类型。"""
        # Z3 的枚举类型名在全局上下文中只能声明一次，因此跨实例共享缓存
        key = tuple(values)
        if key not in _ENUM_SORTS:
            name = f"Enum{len(_ENUM_SORTS)}"  # 类型名只需唯一：Enum0、Enum1……
            sort, consts = z3.EnumSort(name, list(values))  # consts 是每个枚举值对应的 Z3 常量
            _ENUM_SORTS[key] = (sort, dict(zip(values, consts)))
        sort, table = _ENUM_SORTS[key]
        self._sort_consts[sort.name()] = table  # 登记到本实例，供 _side 查找
        return sort

    def _mk(self, v: Variable, name: str) -> z3.ExprRef:
        """按变量类型创建一个名为 name 的 Z3 变量。"""
        if v.type == "bool":
            return z3.Bool(name)
        if v.type == "int":
            return z3.Int(name)
        if v.type == "real":
            return z3.Real(name)
        # enum：创建一个属于该枚举类型的变量，它只能取 enum_values 中的某一个
        return z3.Const(name, self._enum_sort(v.enum_values or []))

    def fresh_outputs(self, suffix: str) -> Env:
        """复制一组独立的输出变量，名字加后缀，如 overspeed_alarm__0。

        冲突定义里出现两次 ∃y（“背景可行”和“加上需求后无解”），两处的 y 互不相关，
        需要两组不同的 Z3 变量：solve.py 用 y0 表示前者，用 self.y 表示后者。
        """
        return {v.name: self._mk(v, f"{v.name}__{suffix}") for v in self.spec.outputs()}

    # ------------------------------------------------------------ 表达式
    def expr(self, e: Expr, env: Env) -> z3.ExprRef:
        """把一棵表达式树翻译成 Z3 表达式；env 决定变量名对应哪组 Z3 变量。

        按节点类型递归：先翻译子节点，再用对应的 Z3 运算组合起来。
        """
        if isinstance(e, Var):
            return env[e.name]  # 变量：查表
        if isinstance(e, Const):
            return self._const(e.value)  # 常量：转成 Z3 常量
        if isinstance(e, Not):
            return z3.Not(self.expr(e.arg, env))
        if isinstance(e, And):
            return conj([self.expr(a, env) for a in e.args])
        if isinstance(e, Or):
            return disj([self.expr(a, env) for a in e.args])
        if isinstance(e, Implies):
            return z3.Implies(self.expr(e.lhs, env), self.expr(e.rhs, env))
        if isinstance(e, Add):
            return z3.Sum([self.expr(a, env) for a in e.args])
        if isinstance(e, Sub):
            # Z3 重载了 Python 运算符，a - b 直接生成 Z3 的减法表达式
            return self.expr(e.lhs, env) - self.expr(e.rhs, env)
        if isinstance(e, MulConst):
            return self._const(e.coef) * self.expr(e.arg, env)
        if isinstance(e, Cmp):
            return self._cmp(e, env)  # 比较要处理枚举值，单独处理
        raise TypeError(f"未知表达式 {e!r}")

    @staticmethod
    def _const(value: Union[bool, int, float, str]) -> z3.ExprRef:
        """Python 常量 → Z3 常量。字符串（枚举值）不能脱离上下文翻译，由 _side 处理。"""
        # 注意先判断 bool：Python 中 True 也是 int 的实例
        if isinstance(value, bool):
            return z3.BoolVal(value)
        if isinstance(value, int):
            return z3.IntVal(value)
        if isinstance(value, float):
            # 浮点数转成精确分数（如 0.1 → 1/10），避免二进制浮点误差进入求解；
            # limit_denominator 把 0.1 的二进制近似值还原成 1/10
            return z3.RealVal(Fraction(value).limit_denominator(10**9))
        raise TypeError(f"字符串常量 {value!r} 只能与枚举变量比较")

    def _side(self, e: Expr, other: Expr, env: Env) -> z3.ExprRef:
        """编译比较的一侧；若是字符串常量，则按另一侧的枚举类型解析。"""
        # 例：dashboard == "warning"。"warning" 单独看只是字符串，
        # 要先编译另一侧 dashboard、拿到它的枚举类型，再在该类型中查出 "warning" 对应的常量
        if isinstance(e, Const) and isinstance(e.value, str):
            sort = self.expr(other, env).sort()
            return self._sort_consts[sort.name()][e.value]
        return self.expr(e, env)

    def _cmp(self, e: Cmp, env: Env) -> z3.BoolRef:
        """比较节点：两侧分别编译，再按 op 组合。"""
        lhs, rhs = self._side(e.lhs, e.rhs, env), self._side(e.rhs, e.lhs, env)
        # 用字典把 op 字符串映射到对应运算；lambda 保证只执行选中的那一个
        # （例如枚举值不支持 <，如果提前全部算出来会报错）
        return {
            "<": lambda: lhs < rhs,
            "<=": lambda: lhs <= rhs,
            "==": lambda: lhs == rhs,
            "!=": lambda: lhs != rhs,
            ">=": lambda: lhs >= rhs,
            ">": lambda: lhs > rhs,
        }[e.op]()

    # ------------------------------------------------------------ 约束
    def _ranges(self, vars_: list[Variable], env: Env) -> list[z3.BoolRef]:
        """数值变量的取值范围约束：每个变量生成 lo ≤ v 和 v ≤ hi 两条。"""
        out = []
        for v in vars_:
            if v.range is not None and v.type in ("int", "real"):
                # range 在模型中存为浮点数；int 变量的边界先取整，以免与整数变量比较时类型不一致
                lo, hi = (self._const(b if v.type == "real" else int(b)) for b in v.range)
                out += [lo <= env[v.name], env[v.name] <= hi]
        return out

    def env_constraints(self) -> list[z3.BoolRef]:
        """D(x) 的组成部分。"""
        # = 输入变量的取值范围 + 所有可用的 env 类假设（只涉及输入）
        fs = self._ranges(self.spec.inputs(), self.x)
        fs += [self.expr(a.expr, self.x) for a in self.spec.usable_assumptions() if a.scope == "env"]
        return fs

    def domain(self) -> z3.BoolRef:
        """D(x)：合法环境输入的范围，所有组成部分的合取。"""
        return conj(self.env_constraints())

    def output_ranges(self, y: Env) -> list[z3.BoolRef]:
        """输出变量的取值范围，作为硬约束（不参与冲突子集）。"""
        return self._ranges(self.spec.outputs(), y)

    def background_items(self) -> list[Assumption]:
        """组成背景约束 B 的假设：可用的 output 类与 mixed 类假设（env 类已并入 D）。"""
        return [a for a in self.spec.usable_assumptions() if a.scope != "env"]

    def background_named(self, y: Env) -> list[tuple[str, z3.BoolRef]]:
        """逐条编译背景假设，保留编号，如 [("A1", overspeed_alarm → sound_light)]。

        保留编号是为了在 solve.py 中给每条假设加选择变量，从而能出现在最小冲突子集里。
        """
        env = {**self.x, **y}  # mixed 类假设会同时引用输入和输出
        return [(a.id, self.expr(a.expr, env)) for a in self.background_items()]

    def background(self, y: Env) -> z3.BoolRef:
        """B(x,y)，包含输出取值范围。"""
        return conj(self.output_ranges(y) + [f for _, f in self.background_named(y)])

    def requirement(self, r: Requirement, y: Env) -> z3.BoolRef:
        """编译一条需求 R_i(x, y)。

        shall     ：condition → response
        shall_not ：condition → ¬response
        无 condition 时只剩 response（或 ¬response）。
        例：R2（shall_not，condition = ¬alert_enabled，response = sound_light）
            → ¬alert_enabled → ¬sound_light
        """
        if r.response is None:
            raise ValueError(f"{r.id} 尚未形式化")
        env = {**self.x, **y}  # 条件引用输入、响应引用输出，两组变量合在一起查
        resp = self.expr(r.response, env)
        if r.modality == "shall_not":
            resp = z3.Not(resp)
        return resp if r.condition is None else z3.Implies(self.expr(r.condition, env), resp)

    def requirements_named(self, y: Env, ids: set[str] | None = None) -> list[tuple[str, z3.BoolRef]]:
        """逐条编译已形式化的需求，保留编号；ids 不为空时只编译其中的需求。"""
        return [(r.id, self.requirement(r, y)) for r in self.spec.formalized() if ids is None or r.id in ids]

    def requirements(self, y: Env, ids: set[str] | None = None) -> z3.BoolRef:
        """⋀ R_i(x, y)：（指定的）全部需求的合取。"""
        return conj([f for _, f in self.requirements_named(y, ids)])


def py_value(v: z3.ExprRef):
    """把 Z3 模型中的取值转成便于展示的 Python 值。"""
    # 求解器给出的场景（如 speed = 121）是 Z3 对象，展示和保存前要转成普通 Python 值
    if z3.is_true(v):
        return True
    if z3.is_false(v):
        return False
    if z3.is_int_value(v):
        return v.as_long()
    if z3.is_rational_value(v):  # 实数在 Z3 中是精确分数
        f = v.as_fraction()
        return int(f) if f.denominator == 1 else float(f)  # 121/1 显示为 121，241/2 显示为 120.5
    if z3.is_algebraic_value(v):  # 无理数（如 √2），取 10 位小数近似；Z3 的近似结果末尾带 "?"
        return float(v.approx(10).as_decimal(10).rstrip("?"))
    return str(v)  # 枚举值等，直接用名字，如 "warning"
