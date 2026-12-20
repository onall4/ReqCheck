"""评估（选题报告第 5 节）：数据集、被评估的系统、指标与报告。

数据集目录下每个用例一个子目录：
  doc.md         自然语言需求文档
  gold_spec.json 人工编写的标准需求模型
  gold.json      条目类别、冲突类型标注、干扰项；冲突列表须与标准模型穷举出的最小冲突子集一致（eval validate）

冲突以“文档条目编号的集合”表示，预测与真值按集合完全相等匹配。
"""

# 本文件不属于工具本身，而是用来回答“工具效果如何”（选题报告第 5 节的 RQ1–RQ4）。结构：
#   数据集   load_dataset：读入 datasets/ 下的用例；validate_case：用穷举核对标注是否正确
#   指标     Score（严格匹配）、LenientScore（宽松匹配）
#   被评估系统 predict_*：每个函数给出一个系统在一个用例上报告的冲突集合
#   翻译质量 classification_accuracy、translation_accuracy：把 LLM 的结果与人工标准模型比较
#   运行     run：对每个用例跑一遍选定的系统；render_markdown / save_results：输出报告
# 入口是 `reqcheck eval validate | run`（见 __main__._eval）。

from __future__ import annotations

import json
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Callable, Optional

import z3
from pydantic import BaseModel, ConfigDict, Field

from . import prompts
from .compile import Compiled, conj
from .groundtruth import minimal_conflicts
from .llm import LLMClient, PendingLLM, ask_json
from .model import Requirement, Spec, free_vars
from .pipeline import Analysis, analyze
from .solve import Checker, Status
from .split import split_document

# 一个冲突 = 涉及的条目编号集合，如 frozenset({"R1", "R2", "A1"})。
# 用 frozenset（不可变集合）是因为它可以放进 set 里、做字典键，且与顺序无关
Conflict = frozenset  # frozenset[str]


# ---------------------------------------------------------------- 数据集


@dataclass
class Case:
    # 一个评估用例（数据集中的一个子目录）
    name: str
    doc: str
    gold_spec: Spec
    items: dict[str, str]  # 条目编号 → requirement / assumption / unsupported
    conflicts: list[Conflict]  # 标准答案：全部冲突
    types: dict[Conflict, list[str]]  # 每个冲突的类型标签，如“边界值”“依赖领域假设”，用于按类型统计召回率
    distractors: list[Conflict]  # 干扰项：看起来像冲突、实际不冲突的组合（如条件互斥），用于观察误报
    disputed: list[Conflict] = field(default_factory=list)  # 需额外解释的潜在冲突，评分时忽略

    def scored(self, predicted: set[Conflict]) -> set[Conflict]:
        # 计分前去掉有争议的组合：报不报都不算对错
        return {p for p in predicted if p not in self.disputed}


def load_dataset(path: str | Path) -> list[Case]:
    # 数据集目录下每个含 gold.json 的子目录是一个用例
    cases = []
    for d in sorted(p for p in Path(path).iterdir() if (p / "gold.json").exists()):
        gold = json.loads((d / "gold.json").read_text(encoding="utf-8"))
        conflicts = [frozenset(c["ids"]) for c in gold["conflicts"]]
        cases.append(Case(
            name=d.name,
            doc=(d / "doc.md").read_text(encoding="utf-8"),
            gold_spec=Spec.model_validate_json((d / "gold_spec.json").read_text(encoding="utf-8")),
            items=gold["items"],
            conflicts=conflicts,
            types={frozenset(c["ids"]): c.get("types", []) for c in gold["conflicts"]},
            distractors=[frozenset(x["ids"]) for x in gold.get("distractors", [])],
            disputed=[frozenset(x["ids"]) for x in gold.get("disputed", [])],
        ))
    return cases


def validate_case(case: Case, max_size: int = 5) -> tuple[list[Conflict], list[Conflict]]:
    """返回（标注了但穷举没有的，穷举有但没标注的）。两者都为空表示真值正确。"""
    # 在人工编写的标准需求模型上穷举，确认人工标注的冲突列表既没有多标也没有漏标
    found = set(minimal_conflicts(case.gold_spec, max_size))
    gold = set(case.conflicts)
    return sorted(gold - found, key=sorted), sorted(found - gold, key=sorted)


# ---------------------------------------------------------------- 指标


@dataclass
class Score:
    # 严格匹配的计数：报告的冲突子集与标准答案完全相同才算命中
    tp: int  # 命中：报告了且正确
    fp: int  # 误报：报告了但不在标准答案中
    fn: int  # 漏报：标准答案中有但没报告

    # 精确率：报告的冲突中有多少是对的；没有报告任何冲突时按 1 计
    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 1.0

    # 召回率：真实冲突中有多少被找到
    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    # 支持 a + b，用于把各用例的计数加总（合计列）
    def __add__(self, other: "Score") -> "Score":
        return Score(self.tp + other.tp, self.fp + other.fp, self.fn + other.fn)


def score(pred: set[Conflict], gold: set[Conflict]) -> Score:
    return Score(len(pred & gold), len(pred - gold), len(gold - pred))


def jaccard(a: Conflict, b: Conflict) -> float:
    # Jaccard 相似度 = 交集大小 / 并集大小，衡量两个冲突子集的重合程度
    return len(a & b) / len(a | b) if a | b else 1.0


@dataclass
class LenientScore:
    """宽松匹配：预测子集与真值子集的 Jaccard 相似度不低于阈值即算命中（报出冲突的一部分也算找到）。"""

    pred_hit: int  # 能匹配到某个真值的预测数
    n_pred: int
    gold_hit: int  # 被某个预测匹配到的真值数
    n_gold: int

    @property
    def precision(self) -> float:
        return self.pred_hit / self.n_pred if self.n_pred else 1.0

    @property
    def recall(self) -> float:
        return self.gold_hit / self.n_gold if self.n_gold else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def __add__(self, o: "LenientScore") -> "LenientScore":
        return LenientScore(self.pred_hit + o.pred_hit, self.n_pred + o.n_pred, self.gold_hit + o.gold_hit,
                            self.n_gold + o.n_gold)


def score_lenient(pred: set[Conflict], gold: set[Conflict], threshold: float = 0.5) -> LenientScore:
    return LenientScore(sum(any(jaccard(p, g) >= threshold for g in gold) for p in pred), len(pred),
                        sum(any(jaccard(p, g) >= threshold for p in pred) for g in gold), len(gold))


# ---------------------------------------------------------------- 被评估的系统


@dataclass
class SystemResult:
    # 一个系统在一个用例上的结果
    system: str
    case: str
    predicted: set[Conflict] = field(default_factory=set)
    notes: list[str] = field(default_factory=list)
    extra: dict = field(default_factory=dict)


def _doc_ids(case: Case, ids) -> Conflict:
    return frozenset(i for i in ids if i in case.items)  # 去掉推测假设等文档之外的编号


# ---- 各系统的预测函数：输入用例（和需求模型），输出报告的冲突集合

# reqcheck：工具的默认流程（场景搜索 + 继续搜索）
def predict_scene_search(case: Case, spec: Spec) -> set[Conflict]:
    report = Checker(spec).run("cegis")
    return {_doc_ids(case, cs.ids) for c in report.conflicts for cs in c.sets}


# reqcheck-enum：穷举最小冲突子集（不会因继续搜索的排除区域而漏报）
def predict_enumeration(case: Case, spec: Spec) -> set[Conflict]:
    return {_doc_ids(case, s) for s in minimal_conflicts(spec)}


def predict_sat_only(case: Case, spec: Spec) -> set[Conflict]:
    """消融：用整体可满足性检查代替场景搜索——整组约束可满足就报告“无冲突”，否则报告整体的最小不可满足子集。"""
    # 这是“普通可满足性检查”的做法：把所有需求放在一起问一次“能否同时满足”。
    # 场景冲突只在部分输入下出现（如低车速时 R1、R2 都能满足），整体总是可满足的，所以几乎什么都报不出来，
    # 评估中它的召回率为 0，说明场景冲突定义是必要的
    c = Compiled(spec)
    s = z3.Solver()
    s.add(c.domain(), *c.output_ranges(c.y))
    sel = {}
    for id_, f in [*c.requirements_named(c.y), *c.background_named(c.y)]:
        sel[id_] = z3.Bool(f"__sat_{id_}")
        s.add(z3.Implies(sel[id_], f))
    if s.check(*sel.values()) == z3.sat:
        return set()
    core = [k for k, v in sel.items() if any(z3.eq(v, b) for b in s.unsat_core())]
    for k in list(core):
        trial = [i for i in core if i != k]
        if s.check(*[sel[i] for i in trial]) == z3.unsat:
            core = trial
    return {_doc_ids(case, core)}


# 对照组 LLM 的输出格式（Pydantic 类会导出为 schema 发给 LLM，所以只用 # 注释）
class DocConflict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ids: list[str] = Field(min_length=1)
    reason: str


class DocConflicts(BaseModel):
    model_config = ConfigDict(extra="forbid")
    conflicts: list[DocConflict]


class PairVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    conflict: bool
    reason: str


# llm-doc 对照组：LLM 一次读入整篇文档，列出冲突
def predict_llm_doc(case: Case, client: LLMClient) -> set[Conflict]:
    ids = {it.id for it in split_document(case.doc)}

    def validate(r: DocConflicts) -> list[str]:
        bad = sorted({i for c in r.conflicts for i in c.ids} - ids)
        return [f"不存在的条目编号：{bad}"] if bad else []

    r = ask_json(client, system=prompts.baseline_doc_system(prompts.schema_block(DocConflicts)),
                 user=f"需求文档：\n{case.doc}", model=DocConflicts, tag=f"baseline-doc:{case.name}", validate=validate)
    return {_doc_ids(case, c.ids) for c in r.conflicts}


# llm-pair 对照组：对每一对条目单独问 LLM 是否冲突。只能发现两两冲突，涉及三条及以上的冲突必然漏报
def predict_llm_pair(case: Case, client: LLMClient) -> set[Conflict]:
    items = split_document(case.doc)
    pred: set[Conflict] = set()
    pending: list[str] = []
    for a, b in combinations(items, 2):
        try:
            v = ask_json(client, system=prompts.baseline_pair_system(prompts.schema_block(PairVerdict)),
                         user=f"条目 {a.id}：{a.text}\n条目 {b.id}：{b.text}", model=PairVerdict,
                         tag=f"baseline-pair:{case.name}:{a.id},{b.id}")
        except PendingLLM as p:
            pending += p.keys
            continue
        if v.conflict:
            pred.add(_doc_ids(case, [a.id, b.id]))
    if pending:
        raise PendingLLM(pending)
    return pred


# ---------------------------------------------------------------- 流水线质量（RQ2）


# M2 条目分类的正确率：返回（正确数，总数，错误明细）
def classification_accuracy(case: Case, analysis: Analysis) -> tuple[int, int, list[str]]:
    got = {}
    for r in analysis.spec.requirements:
        got[r.id] = "requirement" if r.status == "formalized" else "unsupported"
    for a in analysis.spec.assumptions:
        if a.id in case.items:
            got[a.id] = "assumption"
    wrong = [f"{k}：标准为 {v}，实际为 {got.get(k, 'other')}" for k, v in case.items.items() if got.get(k, "other") != v]
    return len(case.items) - len(wrong), len(case.items), wrong


# ---- 变量对齐：LLM 起的变量名与标准模型不同（如 velocity 对 speed），比较翻译之前要先把它们对应起来

def _type_class(t: str) -> str:
    return "num" if t in ("int", "real") else t


# LLM 变量 v 与标准变量 g 的匹配得分：类别或类型不同为 0；同名 3 分；有相同叫法 2 分；否则按叫法的子串重合程度给 0–1 分
def _align_score(v, g) -> float:
    if v.kind != g.kind or _type_class(v.type) != _type_class(g.type):
        return 0.0
    if v.name == g.name:
        return 3.0
    if set(v.synonyms) & set(g.synonyms):
        return 2.0
    best = 0.0
    for a in v.synonyms:
        for b in g.synonyms:
            short, long_ = sorted((a, b), key=len)
            if len(short) >= 3 and short in long_:  # 过短的子串（如“模式”）不足以说明是同一个概念
                best = max(best, len(short) / len(long_))
    return best


def _align(llm: Spec, gold: Spec) -> dict[str, str]:
    """把 LLM 的变量对齐到标准模型中最匹配的变量：要求类别和类型类别（布尔 / 枚举 / 数值）一致，
    依次比较变量名、相同叫法、叫法的子串重合程度。"""
    out = {}
    for v in llm.variables:
        scored = [(_align_score(v, g), g.name) for g in gold.variables]
        score_, name = max(scored, default=(0.0, None))
        if score_ > 0:
            out[v.name] = name
    return out


def split_terms(llm: Spec, gold: Spec) -> dict[str, list[str]]:
    """标准模型中被 LLM 拆成多个变量的概念（术语拆分）：标准变量 → 对齐到它的 LLM 变量。"""
    inv: dict[str, list[str]] = {}
    for a, g in _align(llm, gold).items():
        inv.setdefault(g, []).append(a)
    return {g: vs for g, vs in inv.items() if len(vs) > 1}


# 把需求中的变量名按对齐结果换成标准模型的变量名；有变量对不上时返回 None
def _rename(r: Requirement, mapping: dict[str, str]) -> Optional[Requirement]:
    missing = []

    # 在需求的 JSON 字典上递归遍历，替换所有 {"op": "var"} 节点中的名字
    def walk(node):
        if isinstance(node, dict):
            if node.get("op") == "var":
                if node["name"] not in mapping:
                    missing.append(node["name"])
                    return node
                return {**node, "name": mapping[node["name"]]}
            return {k: walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [walk(x) for x in node]
        return node

    data = walk(r.model_dump())
    return None if missing else Requirement.model_validate(data)


def translation_accuracy(case: Case, analysis: Analysis) -> dict:
    """LLM 的形式化与标准形式化是否逻辑等价（在标准模型的环境约束和取值范围下）。"""
    mapping = _align(analysis.spec, case.gold_spec)
    gc = Compiled(case.gold_spec)
    base = conj(gc.env_constraints() + gc.output_ranges(gc.y))
    res = {"equivalent": [], "different": [], "unaligned": [], "status_mismatch": [], "flipped": [],
           "split_terms": split_terms(analysis.spec, case.gold_spec)}
    gvars = {**gc.x, **gc.y}
    bools = {v.name for v in case.gold_spec.variables if v.type == "bool"}

    # 与 verify.compare_samples 相同的思路：不存在取值使两个公式真假不同，即为等价
    def equivalent(f) -> bool:
        s = z3.Solver()
        s.set("timeout", 10_000)
        s.add(base, f != gc.requirement(g, gc.y))
        return s.check() == z3.unsat
    gold_reqs = {r.id: r for r in case.gold_spec.requirements}
    for r in analysis.spec.requirements:
        g = gold_reqs.get(r.id)
        if g is None:
            continue
        if (r.status == "formalized") != (g.status == "formalized"):
            res["status_mismatch"].append(r.id)
            continue
        if g.status != "formalized":
            continue
        renamed = _rename(r, mapping)
        if renamed is None:
            res["unaligned"].append(r.id)
            continue
        try:
            fr = gc.requirement(renamed, gc.y)
        except (KeyError, ValueError, z3.Z3Exception):
            res["unaligned"].append(r.id)
            continue
        if equivalent(fr):
            res["equivalent"].append(r.id)
            continue
        # 布尔变量可能与标准模型极性相反（如“电源断开”对“电源接通”）：逐一尝试翻转其中若干个变量
        used = sorted(free_vars(renamed.condition) | free_vars(renamed.response) if renamed.condition
                      else free_vars(renamed.response)) if renamed.response else []
        flippable = [n for n in used if n in bools]
        found = False
        for k in range(1, len(flippable) + 1):
            for combo in combinations(flippable, k):
                f = z3.substitute(fr, *[(gvars[n], z3.Not(gvars[n])) for n in combo])
                if equivalent(f):
                    found = True
                    break
            if found:
                break
        if found:
            res["equivalent"].append(r.id)
            res["flipped"].append(r.id)
        else:
            res["different"].append(r.id)
    return res


# ---------------------------------------------------------------- 运行与报告

# 全部可评估的系统：命令行 --systems 参数中的名字 → 报告中显示的名称
SYSTEMS = {
    "reqcheck": "ReqCheck（场景搜索 + 继续搜索）",
    "reqcheck-enum": "ReqCheck + 穷举最小冲突子集",
    "sat-only": "消融：整体可满足性检查",
    "solver-on-gold": "参考：标准需求模型 + 场景搜索",
    "llm-doc": "对照：LLM 整篇判断",
    "llm-pair": "对照：LLM 逐对判断",
    "ablate-noterms": "消融：去掉术语模型（+ 穷举）",
    "ablate-smt": "消融：直接输出 SMT-LIB（+ 穷举）",
}

# 这些系统要先跑一遍 ReqCheck 流水线（M1–M4）得到需求模型
NEEDS_ANALYSIS = ("reqcheck", "reqcheck-enum", "sat-only", "ablate-noterms", "ablate-smt")


# translation_accuracy 只用到 analysis.spec；消融实验没有完整的 Analysis，用这个小类包一下
@dataclass
class _SpecOnly:
    spec: Spec


def run(cases: list[Case], systems: list[str], client: Optional[LLMClient], samples: int = 3,
        progress: Optional[Callable[[str], None]] = None, tests: bool = True) -> tuple[list[SystemResult], list[str]]:
    """返回（结果，待回答请求）。有待回答请求时，依赖它们的系统不出结果，其余照常。"""
    say = progress or (lambda _m: None)
    results: list[SystemResult] = []
    pending: list[str] = []
    for case in cases:
        analysis = None
        if any(s in systems for s in NEEDS_ANALYSIS):
            say(f"{case.name}：ReqCheck 流水线")
            try:
                analysis = analyze(case.doc, client, samples=samples, tests=tests)
            except PendingLLM as p:
                pending += p.keys
        for system in systems:
            r = SystemResult(system, case.name)
            try:
                if system in ("reqcheck", "reqcheck-enum", "sat-only"):
                    if analysis is None:
                        continue
                    fn = {"reqcheck": predict_scene_search, "reqcheck-enum": predict_enumeration,
                          "sat-only": predict_sat_only}[system]
                    r.predicted = fn(case, analysis.spec)
                    if system == "reqcheck":
                        ok, total, wrong = classification_accuracy(case, analysis)
                        r.extra = {"classification": [ok, total, wrong],
                                   "translation": translation_accuracy(case, analysis),
                                   "flags": {k: c.flags for k, c in analysis.checks.items() if c.flags},
                                   "notes": analysis.notes}
                elif system in ("ablate-noterms", "ablate-smt"):
                    if analysis is None:
                        continue
                    from .ablation import formalize_smt, formalize_without_terms

                    say(f"{case.name}：{SYSTEMS[system]}")
                    items = split_document(case.doc)
                    if system == "ablate-noterms":
                        kinds = {it.id: analysis.terms.kind_of(it.id) for it in items}
                        ab = formalize_without_terms(client, case.name, items, kinds)
                    else:
                        ab = formalize_smt(client, case.name, items, analysis.terms, analysis.spec)
                    r.predicted = predict_enumeration(case, ab.spec)
                    r.extra = {"translation": translation_accuracy(case, _SpecOnly(ab.spec)),
                               "first_try_failures": ab.first_try_failures, "gave_up": ab.gave_up,
                               "variables": len(ab.spec.variables), "notes": ab.notes}
                elif system == "solver-on-gold":
                    r.predicted = predict_scene_search(case, case.gold_spec)
                elif system == "llm-doc":
                    say(f"{case.name}：LLM 整篇判断")
                    r.predicted = predict_llm_doc(case, client)
                elif system == "llm-pair":
                    say(f"{case.name}：LLM 逐对判断")
                    r.predicted = predict_llm_pair(case, client)
                else:
                    raise ValueError(f"未知系统 {system}")
            except PendingLLM as p:
                pending += p.keys
                continue
            results.append(r)
    return results, pending


def _fmt(s: Score) -> str:
    return f"{s.precision:.2f} / {s.recall:.2f} / {s.f1:.2f}"


# 生成 Markdown 评估报告：严格匹配、宽松匹配、按冲突类型的召回率、干扰项误报、流水线质量、逐用例明细
def render_markdown(cases: list[Case], results: list[SystemResult]) -> str:
    by_case = {c.name: c for c in cases}
    systems = [s for s in SYSTEMS if any(r.system == s for r in results)]
    lines = ["## 冲突检测（精确率 / 召回率 / F1，按冲突子集完全匹配）", "",
             "| 系统 | " + " | ".join(c.name for c in cases) + " | 合计 | TP / FP / FN |",
             "| --- | " + " | ".join("---" for _ in cases) + " | --- | --- |"]
    for s in systems:
        total = Score(0, 0, 0)
        cells = []
        for c in cases:
            r = next((x for x in results if x.system == s and x.case == c.name), None)
            if r is None:
                cells.append("—")
                continue
            sc = score(c.scored(r.predicted), set(c.conflicts))
            total = total + sc
            cells.append(_fmt(sc))
        lines.append(f"| {SYSTEMS[s]} | " + " | ".join(cells) + f" | {_fmt(total)} | {total.tp} / {total.fp} / {total.fn} |")

    lines += ["", "## 冲突检测（宽松匹配：Jaccard ≥ 0.5，报出冲突的一部分也算找到）", "",
              "| 系统 | " + " | ".join(c.name for c in cases) + " | 合计 |",
              "| --- | " + " | ".join("---" for _ in cases) + " | --- |"]
    for s in systems:
        total_l = LenientScore(0, 0, 0, 0)
        cells = []
        for c in cases:
            r = next((x for x in results if x.system == s and x.case == c.name), None)
            if r is None:
                cells.append("—")
                continue
            sl = score_lenient(c.scored(r.predicted), set(c.conflicts))
            total_l = total_l + sl
            cells.append(_fmt(sl))
        lines.append(f"| {SYSTEMS[s]} | " + " | ".join(cells) + f" | {_fmt(total_l)} |")

    types = sorted({t for c in cases for ts in c.types.values() for t in ts})
    lines += ["", "## 按冲突类型的召回率", "", "| 系统 | " + " | ".join(types) + " |",
              "| --- | " + " | ".join("---" for _ in types) + " |"]
    for s in systems:
        cells = []
        for t in types:
            hit = tot = 0
            for c in cases:
                r = next((x for x in results if x.system == s and x.case == c.name), None)
                if r is None:
                    continue
                for g, ts in c.types.items():
                    if t in ts:
                        tot += 1
                        hit += g in r.predicted
            cells.append(f"{hit}/{tot}" if tot else "—")
        lines.append(f"| {SYSTEMS[s]} | " + " | ".join(cells) + " |")

    lines += ["", "## 误报的干扰项（条件互斥或被约束排除、实际不冲突的组合）", ""]
    for s in systems:
        hits = [f"{c.name}:{','.join(sorted(d))}" for c in cases for d in c.distractors
                for r in results if r.system == s and r.case == c.name and d in r.predicted]
        lines.append(f"- {SYSTEMS[s]}：{'、'.join(hits) if hits else '无'}")

    rq = [r for r in results if r.system == "reqcheck"]
    if rq:
        lines += ["", "## ReqCheck 流水线质量", "",
                  "形式化等价包括变量极性相反、翻转后等价的情况；未对齐多为建模方式不同（如一个枚举对应多个布尔变量）。", "",
                  "| 用例 | 条目分类 | 形式化等价 / 不等价 / 未对齐 / 状态不一致 | 术语拆分 | M4 警告 |",
                  "| --- | --- | --- | --- | --- |"]
        for r in rq:
            ok, total, _ = r.extra["classification"]
            t = r.extra["translation"]
            split = "；".join(f"{g} → {'、'.join(vs)}" for g, vs in t.get("split_terms", {}).items()) or "无"
            lines.append(f"| {r.case} | {ok}/{total} | {len(t['equivalent'])} / {len(t['different'])} / "
                         f"{len(t['unaligned'])} / {len(t['status_mismatch'])} | {split} | "
                         f"{sum(len(v) for v in r.extra['flags'].values())} |")
    ab = [r for r in results if r.system in ("ablate-noterms", "ablate-smt")]
    if ab:
        lines += ["", "## 消融实验的翻译质量", "",
                  "| 系统 | 用例 | 形式化等价 / 不等价 / 未对齐 / 状态不一致 | 第一次输出未通过校验 | 放弃 | 变量数 |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for r in ab:
            t = r.extra["translation"]
            lines.append(f"| {SYSTEMS[r.system]} | {r.case} | {len(t['equivalent'])} / {len(t['different'])} / "
                         f"{len(t['unaligned'])} / {len(t['status_mismatch'])} | {r.extra['first_try_failures']} | "
                         f"{len(r.extra['gave_up'])} | {r.extra['variables']} |")
    lines += ["", "## 逐用例明细", ""]
    for c in cases:
        lines.append(f"### {c.name}")
        lines.append(f"- 真值：{'；'.join(','.join(sorted(g, key=_idkey)) for g in c.conflicts)}")
        for s in systems:
            r = next((x for x in results if x.system == s and x.case == c.name), None)
            if r is None:
                continue
            fp = [','.join(sorted(p, key=_idkey)) for p in c.scored(r.predicted) - set(c.conflicts)]
            dis = [','.join(sorted(p, key=_idkey)) for p in r.predicted if p in c.disputed]
            fn = [','.join(sorted(g, key=_idkey)) for g in set(c.conflicts) - r.predicted]
            lines.append(f"- {SYSTEMS[s]}：漏报 {fn or '无'}；误报 {fp or '无'}" + (f"；报出有争议的组合 {dis}" if dis else ""))
            if s == "reqcheck":
                _, _, wrong = r.extra["classification"]
                t = r.extra["translation"]
                if wrong:
                    lines.append(f"  - 分类错误：{wrong}")
                if t["different"] or t["unaligned"] or t["status_mismatch"]:
                    lines.append(f"  - 形式化不等价 {t['different']}，未对齐 {t['unaligned']}，状态不一致 {t['status_mismatch']}")
        lines.append("")
    return "\n".join(lines)


# 条目编号的排序键：R2 排在 R10 前面（按“字母前缀 + 数字大小”排序，而不是按字符串排序）
def _idkey(i: str):
    digits = "".join(ch for ch in i if ch.isdigit())
    return (i.rstrip("0123456789"), int(digits) if digits else 0)


# 保存 results.json（原始结果）和 report.md（报告）
def save_results(results: list[SystemResult], cases: list[Case], out: str | Path) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data = [{"system": r.system, "case": r.case, "predicted": [sorted(p, key=_idkey) for p in r.predicted],
             "extra": r.extra} for r in results]
    (out / "results.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "report.md").write_text("# 评估结果\n\n" + render_markdown(cases, results) + "\n", encoding="utf-8")
