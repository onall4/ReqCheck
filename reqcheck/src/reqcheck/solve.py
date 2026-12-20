"""冲突检测核心（选题报告 3.4、3.5 节）。

  1. 背景一致性检查：∃x. D(x) ∧ ¬∃y. B(x,y)
  2. 冲突场景搜索：  ∃x. D(x) ∧ (∃y. B(x,y)) ∧ ¬∃y. (B(x,y) ∧ ⋀R_i(x,y))
     —— 量词求解 或 CEGIS 循环
  3. 固定场景下的最小冲突子集（删除法 + MARCO 枚举）
  4. 区域验证与继续搜索

任何一次求解返回 unknown 或超时，都报告为“未能判定”，不当作“无冲突”。
"""

# 阅读提示：
#   - Z3 的基本用法：s = z3.Solver(); s.add(公式); s.check() 返回 sat（有解）/ unsat（无解）/ unknown；
#     有解时 s.model() 给出一组使公式成立的取值。
#   - 本文件中“场景”指一组具体的环境输入取值，如 speed = 121、alert_enabled = False。
#   - 入口是文件末尾的 Checker.run()，它按 1 → 2 → 3 → 4 的顺序调用下面各节。

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal, Optional

import z3

from .compile import Compiled, Env, conj, disj, py_value
from .model import Expr, Requirement, Spec, free_vars
from .render import render_bool


class Status(str, Enum):
    """一次检查的结论。继承 str，便于直接序列化为 JSON 和比较。"""

    CONSISTENT = "consistent"  # 背景约束一致
    ENV_EMPTY = "env_empty"  # 环境约束本身无解：不存在合法输入
    BACKGROUND_INCONSISTENT = "background_inconsistent"
    CONFLICT = "conflict"
    NO_CONFLICT = "no_conflict"
    UNKNOWN = "unknown"  # 未能判定


class Undetermined(Exception):
    """求解返回 unknown 或超时。"""

    # 用异常把“未能判定”从层层调用中直接传到外层，外层统一转成 Status.UNKNOWN


@dataclass
class Scene:
    """一个具体的环境输入取值。"""

    values: dict[str, z3.ExprRef]  # 变量名 → Z3 中的值，如 {"speed": 121, "alert_enabled": False}

    def py(self) -> dict:
        """转成普通 Python 值，用于展示和保存。"""
        return {k: py_value(v) for k, v in self.values.items()}

    def fix(self, x: Env) -> list[z3.BoolRef]:
        """“固定该场景”的约束：[speed == 121, alert_enabled == False]。"""
        return [x[k] == v for k, v in self.values.items()]


@dataclass
class SearchResult:
    """背景一致性检查或冲突场景搜索的结果。"""

    status: Status
    scene: Optional[Scene] = None  # 找到的场景（冲突场景，或背景不一致的输入）
    iterations: int = 0  # CEGIS 迭代次数，评估开销时使用
    detail: str = ""  # 补充说明，如未能判定的原因


@dataclass
class Region:
    """冲突区域：由最小冲突子集中各需求的触发条件合取而成，如“speed > 120 且 提示关闭”。"""

    verified: bool  # 是否经求解器证实（区域内每个输入都冲突）
    reason: str  # 证实或未证实的原因，展示给用户
    conditions: list[Expr] = field(default_factory=list)  # 区域 C(x) 的各合取项（IR）
    formula: Optional[z3.BoolRef] = None  # C(x) 编译后的 Z3 公式，继续搜索时用来排除该区域

    def text(self, spec: Spec) -> str:
        """区域的自然语言描述。"""
        if not self.conditions:  # 子集中全是无条件需求：任何输入下都冲突
            return "任意合法输入"
        return " 且 ".join(render_bool(c, spec) for c in self.conditions)


@dataclass
class ConflictSet:
    """一个最小冲突子集及其区域验证结果。"""

    ids: list[str]  # 最小冲突子集（需求编号 + 背景假设编号）
    region: Region


@dataclass
class Conflict:
    """一个冲突场景，以及该场景下找到的全部最小冲突子集。"""

    scene: Scene
    sets: list[ConflictSet]
    mus_complete: bool  # 该场景下的最小冲突子集是否已全部枚举


@dataclass
class Report:
    """Checker.run() 的完整结果，由 report.py 渲染成文本、app.py 渲染成界面。"""

    background: SearchResult  # 第 1 步背景一致性检查的结果
    conflicts: list[Conflict] = field(default_factory=list)
    final: Optional[SearchResult] = None  # 最后一次搜索的结果
    notes: list[str] = field(default_factory=list)  # 给用户的提示，如“停止自动搜索”的原因


# 冲突场景搜索的两种方法，见第 2 节
Method = Literal["quantifier", "cegis"]


class Checker:
    """对一份需求模型做冲突检测。用法：Checker(spec).run() → Report。"""

    def __init__(self, spec: Spec, timeout_ms: int = 10_000, max_cegis_iter: int = 10_000):
        self.spec = spec
        self.c = Compiled(spec)  # 编译结果：提供 D、B、R_i
        self.timeout_ms = timeout_ms  # 单次求解的超时，超时视为“未能判定”
        self.max_cegis_iter = max_cegis_iter  # CEGIS 迭代上限（首版有限域输出下不会触及，属于保险）
        self.blocked: list[z3.BoolRef] = []  # 继续搜索时排除的已证实区域
        # 含 mixed 类假设时，B 同时依赖 x 和 y，背景检查和区域验证都要走更一般（也更慢）的路径
        self.has_mixed = any(a.scope == "mixed" for a in self.c.background_items())
        # 冲突子集按需求模型中的顺序排列（先需求、后假设），保证结果与提示词可复现
        self._order = {x.id: i for i, x in enumerate([*spec.requirements, *spec.assumptions])}

    # ------------------------------------------------------------ 工具
    def _solver(self) -> z3.Solver:
        """新建一个带超时设置的求解器。"""
        s = z3.Solver()
        s.set("timeout", self.timeout_ms)
        return s

    @staticmethod
    def _check(s: z3.Solver, *assumptions) -> z3.CheckSatResult:
        """调用 s.check()；结果为 unknown（含超时）时抛出 Undetermined，而不是当作 sat 或 unsat。

        assumptions 是本次求解临时附加的布尔变量（见第 3 节的选择变量），不会永久加入求解器。
        """
        r = s.check(*assumptions)
        if r == z3.unknown:
            raise Undetermined(s.reason_unknown())
        return r

    def _D(self) -> z3.BoolRef:
        """当前的环境约束：D(x) 再加上继续搜索时排除的区域 ¬C(x)。"""
        return conj(self.c.env_constraints() + self.blocked)

    def _scene(self, m: z3.ModelRef) -> Scene:
        """从求解器给出的模型中取出全部输入变量的取值，作为一个场景。"""
        # model_completion=True：公式中没有用到的变量，Z3 也给出一个任意的值，保证场景完整
        return Scene({k: m.eval(v, model_completion=True) for k, v in self.c.x.items()})

    @staticmethod
    def _forall(vs: list[z3.ExprRef], body: z3.BoolRef) -> z3.BoolRef:
        """∀vs. body；没有变量时 z3.ForAll 会报错，直接返回 body。"""
        return z3.ForAll(vs, body) if vs else body

    # ------------------------------------------------------------ 1. 背景一致性
    def check_background(self) -> SearchResult:
        """∃x. D(x) ∧ ¬∃y. B(x,y)。有解时报告背景不一致，不算作需求冲突。"""
        # 先确认背景约束本身没问题，再检测需求冲突。否则对某个输入，即使不加任何需求也没有可行输出，
        # 后面会把领域假设的问题误报成需求冲突（选题报告修改建议第 1 条）。
        try:
            s = self._solver()
            s.add(self._D())
            if self._check(s) == z3.unsat:
                # 连一个合法输入都没有（如取值范围写反、env 类假设互相矛盾）
                return SearchResult(Status.ENV_EMPTY, detail="环境约束本身无解，不存在合法输入")
            y = self.c.y
            if not self.has_mixed:
                # B 只依赖 y：退化为检查 B(y) 是否可满足
                # （B 与输入无关，所以要么对所有输入都有可行输出，要么对所有输入都没有）
                s2 = self._solver()
                s2.add(self.c.background(y))
                if self._check(s2) == z3.sat:
                    return SearchResult(Status.CONSISTENT)
                # 此时 s 在上面已经 check 过且为 sat，取它的模型作为示例输入
                return SearchResult(Status.BACKGROUND_INCONSISTENT, scene=self._scene(s.model()),
                                    detail="背景约束在任何输入下都无可行输出")
            # 一般情形：¬∃y. B(x,y) 等价于 ∀y. ¬B(x,y)，交给 Z3 的量词求解
            s.add(self._forall(list(y.values()), z3.Not(self.c.background(y))))
            if self._check(s) == z3.unsat:
                return SearchResult(Status.CONSISTENT)
            return SearchResult(Status.BACKGROUND_INCONSISTENT, scene=self._scene(s.model()),
                                detail="在该输入下背景约束没有可行输出")
        except Undetermined as ex:
            return SearchResult(Status.UNKNOWN, detail=f"背景一致性检查未能判定：{ex}")

    # ------------------------------------------------------------ 2. 冲突场景搜索
    #
    # 目标：找一个输入 x，满足
    #   D(x)                         —— 合法输入
    #   ∃y0. B(x, y0)                —— 背景约束本身可满足
    #   ¬∃y. (B(x,y) ∧ ⋀R_i(x,y))     —— 加上全部需求后无解
    # 难点在第三项的“不存在 y”。两种方法：
    #   量词求解：改写为 ∀y. ¬(B ∧ ⋀R_i)，直接交给 Z3；
    #   CEGIS：  反复“猜一个 x，再找 y 反驳它”，不需要量词。

    def find_conflict(self, method: Method = "cegis") -> SearchResult:
        """按指定方法搜索冲突场景；未能判定时返回 Status.UNKNOWN。"""
        try:
            return self._find_quantifier() if method == "quantifier" else self._find_cegis()
        except Undetermined as ex:
            return SearchResult(Status.UNKNOWN, detail=f"冲突场景搜索未能判定：{ex}")

    def _find_quantifier(self) -> SearchResult:
        """量词求解：一次性把整个冲突定义交给 Z3。"""
        c, y = self.c, self.c.y
        y0 = c.fresh_outputs("0")  # 第一个 ∃y 用独立的一组输出变量 y0
        s = self._solver()
        s.add(self._D(), c.background(y0))  # ∃y0. B(x,y0)：背景可行
        # ∀y. ¬(B(x,y) ∧ ⋀R_i(x,y))：任何输出都不能同时满足背景和全部需求
        s.add(self._forall(list(y.values()), z3.Not(z3.And(c.background(y), c.requirements(y)))))
        if self._check(s) == z3.unsat:
            return SearchResult(Status.NO_CONFLICT, iterations=1)
        return SearchResult(Status.CONFLICT, scene=self._scene(s.model()), iterations=1)

    def _find_cegis(self) -> SearchResult:
        """CEGIS（反例引导）循环，见选题报告 3.4 节。

        以 car.json 为例的一种可能过程：
          第 1 轮：猜 speed=0、提示开 → 找到输出（不报警、不提示）满足全部需求
                   → 排除所有能被这组输出满足的输入，即 speed ≤ 120 的全部输入
          第 2 轮：猜 speed=121、提示开 → 找到输出（报警、提示）→ 排除“speed > 120 且提示开”
          第 3 轮：猜 speed=121、提示关 → 找不到任何输出 → 这就是冲突场景
        输出只有有限种组合，每种至多被找到一次，所以循环必然结束。
        """
        c, y = self.c, self.c.y
        y0 = c.fresh_outputs("0")
        cand = self._solver()  # 候选求解器：负责“猜 x”，排除约束会不断累积在它里面
        cand.add(self._D(), c.background(y0))  # 候选必然背景可行
        body = z3.And(c.background(y), c.requirements(y))  # B ∧ ⋀R_i：一组输出是否“满足一切”
        for it in range(1, self.max_cegis_iter + 1):
            # 第 1 步：猜一个候选输入；猜不出来说明所有输入都已被排除，即没有冲突
            if self._check(cand) == z3.unsat:
                return SearchResult(Status.NO_CONFLICT, iterations=it)
            scene = self._scene(cand.model())
            # 第 2 步：固定该输入，找一组满足背景和全部需求的输出
            inner = self._solver()
            inner.add(*scene.fix(c.x), body)
            if self._check(inner) == z3.unsat:
                # 第 3 步：找不到 → 该输入下无论怎样输出都不行，是冲突场景
                return SearchResult(Status.CONFLICT, scene=scene, iterations=it)
            # 第 4 步：找到了输出 y*，取出它的具体取值
            m = inner.model()
            ystar = [(v, m.eval(v, model_completion=True)) for v in y.values()]
            # 排除所有能被 y* 满足的输入
            # 做法：把 body 中的 y 替换成 y* 的具体值，得到只含 x 的公式 body(x, y*)，
            # 再加入它的否定。这样一次排除的不只是当前这个输入，而是 y* 能满足的一整片输入。
            cand.add(z3.Not(z3.substitute(body, *ystar)) if ystar else z3.Not(body))
        raise Undetermined(f"CEGIS 超过 {self.max_cegis_iter} 次迭代")

    # ------------------------------------------------------------ 3. 最小冲突子集
    #
    # 已知场景 x* 下“全部需求 + 全部背景假设”无解，要找出其中真正互相矛盾的几条。
    # 最小冲突子集（MUS）：这几条放在一起无解，但删掉其中任意一条就有解。
    # 技巧：给每条需求 / 假设 f 配一个布尔“开关”（选择变量）sel，只加入 sel → f。
    #   check 时把某些 sel 作为 assumptions 传入，就相当于只打开这些条目；
    #   无解时 unsat_core() 返回导致无解的那部分开关。

    def _soft(self, scene: Scene) -> tuple[z3.Solver, dict[str, z3.BoolRef]]:
        """固定场景；输出取值范围为硬约束，需求与背景假设各带一个选择变量。"""
        c, y = self.c, self.c.y
        s = self._solver()
        s.add(*scene.fix(c.x), *c.output_ranges(y))  # 硬约束：始终生效，不会出现在冲突子集里
        sel: dict[str, z3.BoolRef] = {}  # 编号 → 选择变量，如 "R1" → __sel_R1
        for id_, f in [*c.requirements_named(y), *c.background_named(y)]:
            sel[id_] = z3.Bool(f"__sel_{id_}")
            s.add(z3.Implies(sel[id_], f))  # 开关打开时，该条目必须成立
        return s, sel

    def _shrink(self, s: z3.Solver, sel: dict[str, z3.BoolRef], seed: list[str]) -> list[str]:
        """从不可满足的子集出发：先取 unsat core，再逐条删除。"""
        if self._check(s, *[sel[i] for i in seed]) != z3.unsat:
            raise ValueError("种子子集可满足")
        names = {str(v): k for k, v in sel.items()}  # 选择变量名 → 条目编号
        # unsat core 已经比种子小，但 Z3 不保证它最小，所以还要逐条删除
        cur = [names[str(b)] for b in s.unsat_core()]
        # 删除法：逐条试着去掉；去掉后仍无解，说明这条不必要，正式删掉。
        # 遍历结束后，剩下的每一条都是必要的，即为最小冲突子集
        for id_ in list(cur):
            trial = [i for i in cur if i != id_]
            if self._check(s, *[sel[i] for i in trial]) == z3.unsat:
                cur = trial
        return sorted(cur, key=self._order.__getitem__)

    def minimal_conflict(self, scene: Scene) -> list[str]:
        """该场景下的一个最小冲突子集。"""
        s, sel = self._soft(scene)
        return self._shrink(s, sel, list(sel))  # 从“全部条目”出发缩减

    def enumerate_conflicts(self, scene: Scene, limit: int = 20) -> tuple[list[list[str]], bool]:
        """MARCO：枚举固定场景下的全部最小冲突子集。返回 (子集列表, 是否已枚举完)。"""
        # MARCO 的思路：用另一个求解器（map solver）记录“哪些条目组合还没探索过”，
        # 每轮从中取一个组合（种子）：
        #   - 种子可满足：把它扩充成极大可满足子集 MSS，然后排除 MSS 的所有子集
        #     （它们都可满足，不可能是冲突子集）→ 要求以后的种子至少包含一个 MSS 之外的条目；
        #   - 种子不可满足：缩减成一个 MUS 记下来，然后排除 MUS 的所有超集
        #     （它们都包含这个 MUS，不再是“最小”的）→ 要求以后的种子至少缺少 MUS 中的一条。
        # map solver 无解时，所有组合都已探索，枚举完成。
        s, sel = self._soft(scene)
        ids = list(sel)
        # map solver 直接复用 sel 中的布尔变量，变量含义：该元素是否在种子中
        mp = z3.Solver()  # map solver，变量含义：该元素是否在种子中
        found: list[list[str]] = []
        while mp.check() == z3.sat:
            if len(found) >= limit:
                return found, False  # 达到上限，未枚举完
            m = mp.model()
            # 种子取 map solver 模型中“没有被设为假”的条目，即尽量大的组合
            seed = [i for i in ids if not z3.is_false(m.eval(sel[i]))]
            if self._check(s, *[sel[i] for i in seed]) == z3.sat:
                for i in ids:  # grow 成极大可满足子集
                    if i not in seed and self._check(s, *[sel[j] for j in seed + [i]]) == z3.sat:
                        seed.append(i)
                # 以后的种子必须包含至少一个 MSS 之外的条目
                mp.add(disj([sel[i] for i in ids if i not in seed]))
            else:
                mus = self._shrink(s, sel, seed)
                found.append(mus)
                # 以后的种子必须至少缺少该 MUS 中的一条
                mp.add(disj([z3.Not(sel[i]) for i in mus]))
        return found, True

    # ------------------------------------------------------------ 4. 区域验证
    def verify_region(self, scene: Scene, ids: list[str]) -> Region:
        """把冲突从一个点 x* 推广到一片区域 C(x)，并用求解器证实（选题报告 3.5 节第 2 部分）。

        C(x) = 子集中各需求触发条件的合取。例如 {R1, R2, A1} → speed > 120 且 ¬alert_enabled。
        依次检查：前提成立 → 区域包含原场景 → 背景可行 → 区域内全部冲突。任何一项不过，返回未证实。
        """
        # 前提一：不含 mixed 类假设（否则 B 依赖 x，“背景可行”无法像下面这样简单判断）
        if self.has_mixed:
            return Region(False, "背景约束包含 mixed 类假设，首版不做区域验证")
        c, y = self.c, self.c.y
        inputs = set(c.x)
        reqs: list[Requirement] = [r for r in self.spec.formalized() if r.id in ids]
        conds = [r.condition for r in reqs if r.condition is not None]  # 无条件需求贡献 true，即不加条件
        # 前提二：触发条件只引用输入变量，C(x) 才只依赖 x
        for r in reqs:
            if r.condition is not None and free_vars(r.condition) - inputs:
                return Region(False, f"{r.id} 的触发条件引用了输出变量")
        C = conj([c.expr(e, c.x) for e in conds])
        try:
            # 检查一：区域非空且包含原冲突场景 x*（按 MUS 的最小性必然成立，这里防止实现错误）
            s = self._solver()
            s.add(*scene.fix(c.x), self._D(), C)
            if self._check(s) == z3.unsat:
                return Region(False, "候选区域不包含原冲突场景", conds, C)
            # 检查二：背景可行。B 只依赖 y，只需 B(y) 可满足，区域内任何输入就都有可行输出
            s = self._solver()
            s.add(c.background(y))
            if self._check(s) == z3.unsat:
                return Region(False, "背景约束不可满足", conds, C)
            # 检查三：区域内全部冲突。D ∧ C ∧ B ∧ ⋀_{i∈子集} R_i 必须无解；
            # 若有解，说明区域内存在某个输入能满足子集中的全部条目，区域推广得太大了
            s = self._solver()
            s.add(self._D(), C, c.background(y), c.requirements(y, set(ids)))
            if self._check(s) == z3.sat:
                return Region(False, "候选区域内存在可满足全部需求的输入", conds, C)
        except Undetermined as ex:
            return Region(False, f"区域验证未能判定：{ex}", conds, C)
        return Region(True, "已证实：区域非空、包含原场景、背景可行且区域内全部冲突", conds, C)

    # ------------------------------------------------------------ 完整流程
    def run(self, method: Method = "cegis", max_conflicts: int = 10, mus_limit: int = 20) -> Report:
        """完整检测：背景检查 → 循环（找场景 → 枚举子集 → 验证区域 → 排除区域）。

        max_conflicts：最多报告几个冲突场景；mus_limit：每个场景下最多枚举几个最小冲突子集。
        """
        self.blocked = []  # 每次运行都从头开始，不受上一次运行排除的区域影响
        report = Report(background=self.check_background())
        if report.background.status != Status.CONSISTENT:
            return report  # 背景有问题（或未能判定）时不检测需求冲突，先让用户修正背景
        for _ in range(max_conflicts):
            res = self.find_conflict(method)
            report.final = res
            if res.status != Status.CONFLICT:
                break  # 无冲突或未能判定，结束
            try:
                sets, complete = self.enumerate_conflicts(res.scene, mus_limit)
            except Undetermined as ex:
                report.notes.append(f"最小冲突子集定位未能判定：{ex}")
                report.final = SearchResult(Status.UNKNOWN, res.scene, detail=str(ex))
                break
            # 对每个最小冲突子集做区域验证
            conflict = Conflict(res.scene, [ConflictSet(ids, self.verify_region(res.scene, ids)) for ids in sets],
                                complete)
            report.conflicts.append(conflict)
            verified = [cs.region for cs in conflict.sets if cs.region.verified]
            if not verified:
                # 没有已证实的区域就无法排除：若只排除这一个点，下一轮很可能找到紧挨着的点，
                # 反复报告本质相同的冲突，所以停下来交给用户
                report.notes.append("该场景下没有已证实的冲突区域，停止自动搜索；请修改需求后重新检测。")
                break
            # 继续搜索：把已证实的区域从合法输入中排除，再找下一个冲突。
            # 局限：落在已排除区域内、由其他需求组合引起的冲突会被漏掉（见 examples/car_extended.json）
            self.blocked += [z3.Not(r.formula) for r in verified]
        else:
            # for 循环正常跑满（没有 break）才会进入这里
            report.notes.append(f"已达到冲突数上限 {max_conflicts}，停止搜索。")
        return report
