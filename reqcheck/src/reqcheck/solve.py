"""冲突检测核心（选题报告 3.4、3.5 节）。

  1. 背景一致性检查：∃x. D(x) ∧ ¬∃y. B(x,y)
  2. 冲突场景搜索：  ∃x. D(x) ∧ (∃y. B(x,y)) ∧ ¬∃y. (B(x,y) ∧ ⋀R_i(x,y))
     —— 量词求解 或 CEGIS 循环
  3. 固定场景下的最小冲突子集（删除法 + MARCO 枚举）
  4. 区域验证与继续搜索

任何一次求解返回 unknown 或超时，都报告为“未能判定”，不当作“无冲突”。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal, Optional

import z3

from .compile import Compiled, Env, conj, disj, py_value
from .model import Expr, Requirement, Spec, free_vars
from .render import render_bool


class Status(str, Enum):
    CONSISTENT = "consistent"  # 背景约束一致
    ENV_EMPTY = "env_empty"  # 环境约束本身无解：不存在合法输入
    BACKGROUND_INCONSISTENT = "background_inconsistent"
    CONFLICT = "conflict"
    NO_CONFLICT = "no_conflict"
    UNKNOWN = "unknown"  # 未能判定


class Undetermined(Exception):
    """求解返回 unknown 或超时。"""


@dataclass
class Scene:
    """一个具体的环境输入取值。"""

    values: dict[str, z3.ExprRef]

    def py(self) -> dict:
        return {k: py_value(v) for k, v in self.values.items()}

    def fix(self, x: Env) -> list[z3.BoolRef]:
        return [x[k] == v for k, v in self.values.items()]


@dataclass
class SearchResult:
    status: Status
    scene: Optional[Scene] = None
    iterations: int = 0
    detail: str = ""


@dataclass
class Region:
    verified: bool
    reason: str
    conditions: list[Expr] = field(default_factory=list)  # 区域 C(x) 的各合取项（IR）
    formula: Optional[z3.BoolRef] = None

    def text(self, spec: Spec) -> str:
        if not self.conditions:
            return "任意合法输入"
        return " 且 ".join(render_bool(c, spec) for c in self.conditions)


@dataclass
class ConflictSet:
    ids: list[str]  # 最小冲突子集（需求编号 + 背景假设编号）
    region: Region


@dataclass
class Conflict:
    scene: Scene
    sets: list[ConflictSet]
    mus_complete: bool  # 该场景下的最小冲突子集是否已全部枚举


@dataclass
class Report:
    background: SearchResult
    conflicts: list[Conflict] = field(default_factory=list)
    final: Optional[SearchResult] = None  # 最后一次搜索的结果
    notes: list[str] = field(default_factory=list)


Method = Literal["quantifier", "cegis"]


class Checker:
    def __init__(self, spec: Spec, timeout_ms: int = 10_000, max_cegis_iter: int = 10_000):
        self.spec = spec
        self.c = Compiled(spec)
        self.timeout_ms = timeout_ms
        self.max_cegis_iter = max_cegis_iter
        self.blocked: list[z3.BoolRef] = []  # 继续搜索时排除的已证实区域
        self.has_mixed = any(a.scope == "mixed" for a in self.c.background_items())
        # 冲突子集按需求模型中的顺序排列（先需求、后假设），保证结果与提示词可复现
        self._order = {x.id: i for i, x in enumerate([*spec.requirements, *spec.assumptions])}

    # ------------------------------------------------------------ 工具
    def _solver(self) -> z3.Solver:
        s = z3.Solver()
        s.set("timeout", self.timeout_ms)
        return s

    @staticmethod
    def _check(s: z3.Solver, *assumptions) -> z3.CheckSatResult:
        r = s.check(*assumptions)
        if r == z3.unknown:
            raise Undetermined(s.reason_unknown())
        return r

    def _D(self) -> z3.BoolRef:
        return conj(self.c.env_constraints() + self.blocked)

    def _scene(self, m: z3.ModelRef) -> Scene:
        return Scene({k: m.eval(v, model_completion=True) for k, v in self.c.x.items()})

    @staticmethod
    def _forall(vs: list[z3.ExprRef], body: z3.BoolRef) -> z3.BoolRef:
        return z3.ForAll(vs, body) if vs else body

    # ------------------------------------------------------------ 1. 背景一致性
    def check_background(self) -> SearchResult:
        """∃x. D(x) ∧ ¬∃y. B(x,y)。有解时报告背景不一致，不算作需求冲突。"""
        try:
            s = self._solver()
            s.add(self._D())
            if self._check(s) == z3.unsat:
                return SearchResult(Status.ENV_EMPTY, detail="环境约束本身无解，不存在合法输入")
            y = self.c.y
            if not self.has_mixed:
                # B 只依赖 y：退化为检查 B(y) 是否可满足
                s2 = self._solver()
                s2.add(self.c.background(y))
                if self._check(s2) == z3.sat:
                    return SearchResult(Status.CONSISTENT)
                return SearchResult(Status.BACKGROUND_INCONSISTENT, scene=self._scene(s.model()),
                                    detail="背景约束在任何输入下都无可行输出")
            s.add(self._forall(list(y.values()), z3.Not(self.c.background(y))))
            if self._check(s) == z3.unsat:
                return SearchResult(Status.CONSISTENT)
            return SearchResult(Status.BACKGROUND_INCONSISTENT, scene=self._scene(s.model()),
                                detail="在该输入下背景约束没有可行输出")
        except Undetermined as ex:
            return SearchResult(Status.UNKNOWN, detail=f"背景一致性检查未能判定：{ex}")

    # ------------------------------------------------------------ 2. 冲突场景搜索
    def find_conflict(self, method: Method = "cegis") -> SearchResult:
        try:
            return self._find_quantifier() if method == "quantifier" else self._find_cegis()
        except Undetermined as ex:
            return SearchResult(Status.UNKNOWN, detail=f"冲突场景搜索未能判定：{ex}")

    def _find_quantifier(self) -> SearchResult:
        c, y = self.c, self.c.y
        y0 = c.fresh_outputs("0")
        s = self._solver()
        s.add(self._D(), c.background(y0))  # ∃y0. B(x,y0)：背景可行
        s.add(self._forall(list(y.values()), z3.Not(z3.And(c.background(y), c.requirements(y)))))
        if self._check(s) == z3.unsat:
            return SearchResult(Status.NO_CONFLICT, iterations=1)
        return SearchResult(Status.CONFLICT, scene=self._scene(s.model()), iterations=1)

    def _find_cegis(self) -> SearchResult:
        c, y = self.c, self.c.y
        y0 = c.fresh_outputs("0")
        cand = self._solver()
        cand.add(self._D(), c.background(y0))  # 候选必然背景可行
        body = z3.And(c.background(y), c.requirements(y))
        for it in range(1, self.max_cegis_iter + 1):
            if self._check(cand) == z3.unsat:
                return SearchResult(Status.NO_CONFLICT, iterations=it)
            scene = self._scene(cand.model())
            inner = self._solver()
            inner.add(*scene.fix(c.x), body)
            if self._check(inner) == z3.unsat:
                return SearchResult(Status.CONFLICT, scene=scene, iterations=it)
            m = inner.model()
            ystar = [(v, m.eval(v, model_completion=True)) for v in y.values()]
            # 排除所有能被 y* 满足的输入
            cand.add(z3.Not(z3.substitute(body, *ystar)) if ystar else z3.Not(body))
        raise Undetermined(f"CEGIS 超过 {self.max_cegis_iter} 次迭代")

    # ------------------------------------------------------------ 3. 最小冲突子集
    def _soft(self, scene: Scene) -> tuple[z3.Solver, dict[str, z3.BoolRef]]:
        """固定场景；输出取值范围为硬约束，需求与背景假设各带一个选择变量。"""
        c, y = self.c, self.c.y
        s = self._solver()
        s.add(*scene.fix(c.x), *c.output_ranges(y))
        sel: dict[str, z3.BoolRef] = {}
        for id_, f in [*c.requirements_named(y), *c.background_named(y)]:
            sel[id_] = z3.Bool(f"__sel_{id_}")
            s.add(z3.Implies(sel[id_], f))
        return s, sel

    def _shrink(self, s: z3.Solver, sel: dict[str, z3.BoolRef], seed: list[str]) -> list[str]:
        """从不可满足的子集出发：先取 unsat core，再逐条删除。"""
        if self._check(s, *[sel[i] for i in seed]) != z3.unsat:
            raise ValueError("种子子集可满足")
        names = {str(v): k for k, v in sel.items()}
        cur = [names[str(b)] for b in s.unsat_core()]
        for id_ in list(cur):
            trial = [i for i in cur if i != id_]
            if self._check(s, *[sel[i] for i in trial]) == z3.unsat:
                cur = trial
        return sorted(cur, key=self._order.__getitem__)

    def minimal_conflict(self, scene: Scene) -> list[str]:
        s, sel = self._soft(scene)
        return self._shrink(s, sel, list(sel))

    def enumerate_conflicts(self, scene: Scene, limit: int = 20) -> tuple[list[list[str]], bool]:
        """MARCO：枚举固定场景下的全部最小冲突子集。返回 (子集列表, 是否已枚举完)。"""
        s, sel = self._soft(scene)
        ids = list(sel)
        mp = z3.Solver()  # map solver，变量含义：该元素是否在种子中
        found: list[list[str]] = []
        while mp.check() == z3.sat:
            if len(found) >= limit:
                return found, False
            m = mp.model()
            seed = [i for i in ids if not z3.is_false(m.eval(sel[i]))]
            if self._check(s, *[sel[i] for i in seed]) == z3.sat:
                for i in ids:  # grow 成极大可满足子集
                    if i not in seed and self._check(s, *[sel[j] for j in seed + [i]]) == z3.sat:
                        seed.append(i)
                mp.add(disj([sel[i] for i in ids if i not in seed]))
            else:
                mus = self._shrink(s, sel, seed)
                found.append(mus)
                mp.add(disj([z3.Not(sel[i]) for i in mus]))
        return found, True

    # ------------------------------------------------------------ 4. 区域验证
    def verify_region(self, scene: Scene, ids: list[str]) -> Region:
        if self.has_mixed:
            return Region(False, "背景约束包含 mixed 类假设，首版不做区域验证")
        c, y = self.c, self.c.y
        inputs = set(c.x)
        reqs: list[Requirement] = [r for r in self.spec.formalized() if r.id in ids]
        conds = [r.condition for r in reqs if r.condition is not None]
        for r in reqs:
            if r.condition is not None and free_vars(r.condition) - inputs:
                return Region(False, f"{r.id} 的触发条件引用了输出变量")
        C = conj([c.expr(e, c.x) for e in conds])
        try:
            s = self._solver()
            s.add(*scene.fix(c.x), self._D(), C)
            if self._check(s) == z3.unsat:
                return Region(False, "候选区域不包含原冲突场景", conds, C)
            s = self._solver()
            s.add(c.background(y))
            if self._check(s) == z3.unsat:
                return Region(False, "背景约束不可满足", conds, C)
            s = self._solver()
            s.add(self._D(), C, c.background(y), c.requirements(y, set(ids)))
            if self._check(s) == z3.sat:
                return Region(False, "候选区域内存在可满足全部需求的输入", conds, C)
        except Undetermined as ex:
            return Region(False, f"区域验证未能判定：{ex}", conds, C)
        return Region(True, "已证实：区域非空、包含原场景、背景可行且区域内全部冲突", conds, C)

    # ------------------------------------------------------------ 完整流程
    def run(self, method: Method = "cegis", max_conflicts: int = 10, mus_limit: int = 20) -> Report:
        self.blocked = []
        report = Report(background=self.check_background())
        if report.background.status != Status.CONSISTENT:
            return report
        for _ in range(max_conflicts):
            res = self.find_conflict(method)
            report.final = res
            if res.status != Status.CONFLICT:
                break
            try:
                sets, complete = self.enumerate_conflicts(res.scene, mus_limit)
            except Undetermined as ex:
                report.notes.append(f"最小冲突子集定位未能判定：{ex}")
                report.final = SearchResult(Status.UNKNOWN, res.scene, detail=str(ex))
                break
            conflict = Conflict(res.scene, [ConflictSet(ids, self.verify_region(res.scene, ids)) for ids in sets],
                                complete)
            report.conflicts.append(conflict)
            verified = [cs.region for cs in conflict.sets if cs.region.verified]
            if not verified:
                report.notes.append("该场景下没有已证实的冲突区域，停止自动搜索；请修改需求后重新检测。")
                break
            self.blocked += [z3.Not(r.formula) for r in verified]
        else:
            report.notes.append(f"已达到冲突数上限 {max_conflicts}，停止搜索。")
        return report
