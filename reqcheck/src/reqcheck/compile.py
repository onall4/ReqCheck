"""IR → Z3 约束的确定性编译（选题报告 M5）。

记号与报告 3.4 节一致：
  x      环境输入变量
  y      系统输出变量（可用 fresh_outputs 复制出独立的一组，如 y0）
  D(x)   环境约束：输入取值范围 + env 类假设
  B(x,y) 背景约束：output / mixed 类假设（输出取值范围单独作为硬约束）
  R_i    需求：condition → response（shall_not 时对 response 取反）
"""

from __future__ import annotations

from fractions import Fraction
from typing import Union

import z3

from .model import Add, And, Assumption, Cmp, Const, Expr, Implies, MulConst, Not, Or, Requirement, Spec, Sub, Var, Variable

Env = dict[str, z3.ExprRef]

_ENUM_SORTS: dict[tuple[str, ...], tuple[z3.SortRef, dict[str, z3.ExprRef]]] = {}


def conj(fs: list[z3.BoolRef]) -> z3.BoolRef:
    return z3.BoolVal(True) if not fs else (fs[0] if len(fs) == 1 else z3.And(*fs))


def disj(fs: list[z3.BoolRef]) -> z3.BoolRef:
    return z3.BoolVal(False) if not fs else (fs[0] if len(fs) == 1 else z3.Or(*fs))


class Compiled:
    def __init__(self, spec: Spec):
        self.spec = spec
        self.vars = spec.var_map()
        self._sort_consts: dict[str, dict[str, z3.ExprRef]] = {}  # sort 名 → {枚举值: 常量}
        self.x: Env = {v.name: self._mk(v, v.name) for v in spec.inputs()}
        self.y: Env = {v.name: self._mk(v, v.name) for v in spec.outputs()}

    # ------------------------------------------------------------ 变量
    def _enum_sort(self, values: list[str]) -> z3.SortRef:
        # Z3 的枚举类型名在全局上下文中只能声明一次，因此跨实例共享缓存
        key = tuple(values)
        if key not in _ENUM_SORTS:
            name = f"Enum{len(_ENUM_SORTS)}"
            sort, consts = z3.EnumSort(name, list(values))
            _ENUM_SORTS[key] = (sort, dict(zip(values, consts)))
        sort, table = _ENUM_SORTS[key]
        self._sort_consts[sort.name()] = table
        return sort

    def _mk(self, v: Variable, name: str) -> z3.ExprRef:
        if v.type == "bool":
            return z3.Bool(name)
        if v.type == "int":
            return z3.Int(name)
        if v.type == "real":
            return z3.Real(name)
        return z3.Const(name, self._enum_sort(v.enum_values or []))

    def fresh_outputs(self, suffix: str) -> Env:
        return {v.name: self._mk(v, f"{v.name}__{suffix}") for v in self.spec.outputs()}

    # ------------------------------------------------------------ 表达式
    def expr(self, e: Expr, env: Env) -> z3.ExprRef:
        if isinstance(e, Var):
            return env[e.name]
        if isinstance(e, Const):
            return self._const(e.value)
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
            return self.expr(e.lhs, env) - self.expr(e.rhs, env)
        if isinstance(e, MulConst):
            return self._const(e.coef) * self.expr(e.arg, env)
        if isinstance(e, Cmp):
            return self._cmp(e, env)
        raise TypeError(f"未知表达式 {e!r}")

    @staticmethod
    def _const(value: Union[bool, int, float, str]) -> z3.ExprRef:
        if isinstance(value, bool):
            return z3.BoolVal(value)
        if isinstance(value, int):
            return z3.IntVal(value)
        if isinstance(value, float):
            return z3.RealVal(Fraction(value).limit_denominator(10**9))
        raise TypeError(f"字符串常量 {value!r} 只能与枚举变量比较")

    def _side(self, e: Expr, other: Expr, env: Env) -> z3.ExprRef:
        """编译比较的一侧；若是字符串常量，则按另一侧的枚举类型解析。"""
        if isinstance(e, Const) and isinstance(e.value, str):
            sort = self.expr(other, env).sort()
            return self._sort_consts[sort.name()][e.value]
        return self.expr(e, env)

    def _cmp(self, e: Cmp, env: Env) -> z3.BoolRef:
        lhs, rhs = self._side(e.lhs, e.rhs, env), self._side(e.rhs, e.lhs, env)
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
        out = []
        for v in vars_:
            if v.range is not None and v.type in ("int", "real"):
                lo, hi = (self._const(b if v.type == "real" else int(b)) for b in v.range)
                out += [lo <= env[v.name], env[v.name] <= hi]
        return out

    def env_constraints(self) -> list[z3.BoolRef]:
        """D(x) 的组成部分。"""
        fs = self._ranges(self.spec.inputs(), self.x)
        fs += [self.expr(a.expr, self.x) for a in self.spec.usable_assumptions() if a.scope == "env"]
        return fs

    def domain(self) -> z3.BoolRef:
        return conj(self.env_constraints())

    def output_ranges(self, y: Env) -> list[z3.BoolRef]:
        return self._ranges(self.spec.outputs(), y)

    def background_items(self) -> list[Assumption]:
        return [a for a in self.spec.usable_assumptions() if a.scope != "env"]

    def background_named(self, y: Env) -> list[tuple[str, z3.BoolRef]]:
        env = {**self.x, **y}
        return [(a.id, self.expr(a.expr, env)) for a in self.background_items()]

    def background(self, y: Env) -> z3.BoolRef:
        """B(x,y)，包含输出取值范围。"""
        return conj(self.output_ranges(y) + [f for _, f in self.background_named(y)])

    def requirement(self, r: Requirement, y: Env) -> z3.BoolRef:
        if r.response is None:
            raise ValueError(f"{r.id} 尚未形式化")
        env = {**self.x, **y}
        resp = self.expr(r.response, env)
        if r.modality == "shall_not":
            resp = z3.Not(resp)
        return resp if r.condition is None else z3.Implies(self.expr(r.condition, env), resp)

    def requirements_named(self, y: Env, ids: set[str] | None = None) -> list[tuple[str, z3.BoolRef]]:
        return [(r.id, self.requirement(r, y)) for r in self.spec.formalized() if ids is None or r.id in ids]

    def requirements(self, y: Env, ids: set[str] | None = None) -> z3.BoolRef:
        return conj([f for _, f in self.requirements_named(y, ids)])


def py_value(v: z3.ExprRef):
    """把 Z3 模型中的取值转成便于展示的 Python 值。"""
    if z3.is_true(v):
        return True
    if z3.is_false(v):
        return False
    if z3.is_int_value(v):
        return v.as_long()
    if z3.is_rational_value(v):
        f = v.as_fraction()
        return int(f) if f.denominator == 1 else float(f)
    if z3.is_algebraic_value(v):
        return float(v.approx(10).as_decimal(10).rstrip("?"))
    return str(v)
