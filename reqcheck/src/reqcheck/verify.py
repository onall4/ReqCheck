"""M4 翻译核对的辅助检查（选题报告 3.3 节第 3、4 步）。

- 独立测试用例：LLM 只看原文和术语表生成用例，再用 Z3 检验译文。
- 多次采样等价性：对同一需求的多次翻译两两检查逻辑等价。

两者都只是辅助信号：同一模型在不同调用中可能犯同样的错误，用例一致不等于翻译正确。
"""

# 注意：TestCase、TestSuite 等 Pydantic 类会导出为 JSON Schema 发给 LLM，
# 类的文档字符串会进入 schema、改变提示词和缓存键，所以只用 # 注释说明。

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional, Union

import z3
from pydantic import BaseModel, ConfigDict, Field

from . import prompts
from .compile import Compiled, conj, py_value
from .llm import LLMClient, ask_json
from .model import Requirement, Spec, Variable
from .render import paraphrase
from .split import Item


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Assign(_M):
    # 一个变量的取值，如 {"name": "speed", "value": 120}
    name: str
    value: Union[bool, int, float, str]


class TestCase(_M):
    # LLM 根据原文生成的一个测试用例，例：
    #   description: "车速恰好 120，不要求报警"
    #   assignment:  [speed = 120, overspeed_alarm = false]
    #   verdict:     satisfies（这组取值满足该需求）
    __test__ = False  # 避免被 pytest 当成测试类
    description: str
    assignment: list[Assign]
    verdict: Literal["satisfies", "violates"]  # 按原文，这组取值是满足还是违反该需求


class TestSuite(_M):
    # 一条需求的全部用例
    __test__ = False
    cases: list[TestCase] = Field(min_length=1)


# undetermined：用例没有给全译文用到的变量；invalid：用例取值本身矛盾；unknown：求解未能判定
Verdict = Literal["satisfies", "violates", "undetermined", "invalid", "unknown"]

SOLVER_TIMEOUT_MS = 10_000


@dataclass
class TestResult:
    # 一个用例的检验结果：译文给出的判定（actual）与用例的期望（case.verdict）是否一致
    __test__ = False
    case: TestCase
    actual: Verdict

    @property
    def ok(self) -> bool:
        return self.actual == self.case.verdict


@dataclass
class Disagreement:
    # 两份翻译不等价的证据：一组取值，在这组取值下一份译文成立、另一份不成立
    samples: tuple[int, int]  # 第几次与第几次采样（从 0 开始）
    witness: dict  # 区分两份译文的取值
    paraphrases: tuple[str, str]


@dataclass
class RequirementCheck:
    # 一条需求的全部核对结果，在界面和 analysis.json 中展示
    req_id: str
    paraphrase: str
    tests: list[TestResult] = field(default_factory=list)
    disagreements: list[Disagreement] = field(default_factory=list)
    status_mismatch: Optional[str] = None  # 多次采样给出的 status 不一致
    undetermined_pairs: list[tuple[int, int]] = field(default_factory=list)  # 等价性未能判定的采样对
    errors: list[str] = field(default_factory=list)

    @property
    def flags(self) -> list[str]:
        # 把所有需要用户注意的问题整理成文字列表；为空表示各项辅助检查都没发现异常
        out = list(self.errors)
        for t in self.tests:
            if t.actual == "unknown":
                out.append(f"测试用例未能判定（求解超时或返回 unknown）：{t.case.description}")
            elif not t.ok:
                out.append(f"测试用例不一致：{t.case.description}（期望 {t.case.verdict}，译文给出 {t.actual}）")
        for d in self.disagreements:
            out.append(f"第 {d.samples[0] + 1} 次与第 {d.samples[1] + 1} 次翻译不等价，区分取值：{d.witness}")
        for i, j in self.undetermined_pairs:
            out.append(f"第 {i + 1} 次与第 {j + 1} 次翻译的等价性未能判定（求解超时或返回 unknown）")
        if self.status_mismatch:
            out.append(self.status_mismatch)
        return out


# ---------------------------------------------------------------- 测试用例


def _value_issue(v: Variable, value) -> Optional[str]:
    # 检查用例中的取值是否符合变量类型；不符合时返回问题描述，符合时返回 None
    if v.type == "bool":
        return None if isinstance(value, bool) else f"{v.name} 应为布尔值"
    if v.type == "enum":
        return None if value in (v.enum_values or []) else f"{v.name} 应取 {v.enum_values} 之一"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return f"{v.name} 应为数值"
    return None


def generate_tests(client: LLMClient, variables: list[Variable], item: Item, terms_json: str) -> TestSuite:
    # 第 3 步：让 LLM 只根据原文和术语表出题。关键在于“不给它看译文”：
    # 用户提示里只有编号和原文，这样用例不会受译文影响、去附和译文的错误（减少自我确认）
    vm = {v.name: v for v in variables}

    def validate(suite: TestSuite) -> list[str]:
        errs = []
        for k, c in enumerate(suite.cases, 1):
            for a in c.assignment:
                if a.name not in vm:
                    errs.append(f"用例 {k}：未定义的变量 {a.name}")
                elif issue := _value_issue(vm[a.name], a.value):
                    errs.append(f"用例 {k}：{issue}")
        return errs

    return ask_json(client, system=prompts.tests_system(prompts.schema_block(TestSuite), terms_json),
                    user=f"编号：{item.id}\n原文：{item.text}", model=TestSuite, tag=f"tests:{item.id}",
                    validate=validate)


def _z3_value(c: Compiled, name: str, value) -> z3.ExprRef:
    # 把用例中的 Python 取值转成 Z3 常量；枚举值要查对应枚举类型中的常量
    v = c.vars[name]
    if v.type == "enum":
        sort = (c.x.get(name) if name in c.x else c.y[name]).sort()
        return c._sort_consts[sort.name()][value]
    return c._const(float(value) if v.type == "real" and not isinstance(value, bool) else value)


def run_tests(spec: Spec, req: Requirement, suite: TestSuite) -> list[TestResult]:
    # 用 Z3 判定：在用例给定的取值下，译文（编译后的需求公式）是满足还是违反。
    # 用例可能没有给出全部变量，所以分别问两个问题：
    #   能否满足？固定取值 ∧ 公式 是否有解；能否违反？固定取值 ∧ ¬公式 是否有解。
    # 只能满足 → satisfies；只能违反 → violates；都可以 → undetermined（取值没给全）；
    # 都不行 → invalid（用例取值本身互相矛盾，如同一变量给了两个值）
    c = Compiled(spec)
    env = {**c.x, **c.y}
    formula = c.requirement(req, c.y)
    results = []
    for case in suite.cases:
        # 固定用例中的取值；不在术语表中的变量直接忽略（generate_tests 的校验已经拦过一次）
        fix = [env[a.name] == _z3_value(c, a.name, a.value) for a in case.assignment if a.name in env]
        can_sat, can_vio = (z3.Solver(), z3.Solver())
        for s in (can_sat, can_vio):
            s.set("timeout", SOLVER_TIMEOUT_MS)
        can_sat.add(*fix, formula)
        can_vio.add(*fix, z3.Not(formula))
        rs, rv = can_sat.check(), can_vio.check()
        if z3.unknown in (rs, rv):
            actual: Verdict = "unknown"  # 不当作一致或不一致
        elif rs == z3.sat and rv == z3.sat:
            actual = "undetermined"  # 用例没有给全译文用到的变量
        elif rs == z3.sat:
            actual = "satisfies"
        elif rv == z3.sat:
            actual = "violates"
        else:
            actual = "invalid"
        results.append(TestResult(case, actual))
    return results


# ---------------------------------------------------------------- 多次采样等价性


@dataclass
class SampleComparison:
    disagreements: list[Disagreement] = field(default_factory=list)
    status_mismatch: Optional[str] = None
    undetermined: list[tuple[int, int]] = field(default_factory=list)


def compare_samples(spec: Spec, samples: list[Requirement]) -> SampleComparison:
    # 第 4 步：同一条需求翻译了多次，两两检查是否逻辑等价。
    # 公式 f_i 与 f_j 等价 ⇔ 不存在取值使 f_i ≠ f_j（一个真一个假）。
    # 若存在，Z3 给出的取值就是区分两份译文的具体例子，作为待澄清问题展示给用户。
    # 多次翻译不一致，往往说明原文有多种合理解释（如“超过”是否含边界）
    statuses = {s.status for s in samples}
    # 有的采样认为可形式化、有的认为需澄清：本身就是需要用户关注的信号
    if len(statuses) > 1:
        return SampleComparison(status_mismatch=f"多次翻译给出的状态不一致：{[s.status for s in samples]}")
    if statuses != {"formalized"}:
        return SampleComparison()
    c = Compiled(spec)
    fs = [c.requirement(s, c.y) for s in samples]
    # 只在合法取值范围内比较：范围外的差异（如 speed = -5）没有实际意义
    base = conj(c.env_constraints() + c.output_ranges(c.y))
    out = SampleComparison()
    for i in range(len(fs)):
        for j in range(i + 1, len(fs)):
            s = z3.Solver()
            s.set("timeout", SOLVER_TIMEOUT_MS)
            s.add(base, fs[i] != fs[j])
            r = s.check()
            if r == z3.unknown:
                out.undetermined.append((i, j))  # 未能判定，不当作等价
            elif r == z3.sat:
                m = s.model()
                witness = {k: py_value(m.eval(v, model_completion=True)) for k, v in {**c.x, **c.y}.items()}
                out.disagreements.append(
                    Disagreement((i, j), witness, (paraphrase(samples[i], spec), paraphrase(samples[j], spec))))
    return out
