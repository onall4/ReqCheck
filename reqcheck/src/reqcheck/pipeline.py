"""端到端流水线：M1 拆分 → M2 术语 → M3 形式化 → M4 核对 → 需求模型。

冲突检测（M6）与修改方案（M7）在用户核对需求模型之后进行，见 solve.py 与 explain.py。
"""

# 本文件只负责“串起来”：按顺序调用 split → extract → check → render / verify，
# 本身几乎没有算法。入口是 analyze()，由 __main__.py 的 analyze 命令和 app.py 的界面调用。

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Callable, Optional

from .check import check_spec
from .extract import (TermModel, apply_merges, apply_repair, extract_terms, formalize_assumption, formalize_requirement,
                      is_tautology, repair_terms, review_terms, supported_repair)
from .llm import LLMClient, LLMError, PendingLLM
from .model import Assumption, Requirement, Spec, free_vars
from .render import paraphrase
from .split import Item, split_document
from .verify import RequirementCheck, compare_samples, generate_tests, run_tests

# 进度回调：每进入一个阶段调用一次，命令行打印到终端，界面显示在进度条上
Progress = Callable[[str], None]


@dataclass
class Analysis:
    # analyze() 的结果
    items: list[Item]  # M1 拆分出的条目
    terms: TermModel  # M2 术语表与条目分类
    spec: Spec  # M3 得到的需求模型，交给用户核对后用于冲突检测
    checks: dict[str, RequirementCheck] = field(default_factory=dict)  # M4 每条需求的核对结果
    notes: list[str] = field(default_factory=list)  # 过程中的提示（如某次采样失败）

    def save(self, out_dir: str | Path) -> None:
        # 保存两个文件：spec.json（需求模型，可手改后用 `reqcheck check` 重新检测）
        # 和 analysis.json（条目、术语、核对结果等完整记录，便于复查）
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "spec.json").write_text(self.spec.model_dump_json(indent=2, exclude_none=True), encoding="utf-8")
        record = {
            "items": [it.to_dict() for it in self.items],
            "terms": self.terms.model_dump(mode="json"),
            "checks": {k: {"paraphrase": c.paraphrase, "flags": c.flags,
                           "tests": [{"case": t.case.model_dump(), "actual": t.actual} for t in c.tests],
                           "disagreements": [asdict(d) for d in c.disagreements],
                           "undetermined_pairs": c.undetermined_pairs}
                       for k, c in self.checks.items()},
            "notes": self.notes,
        }
        (out / "analysis.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")


def _restrict_first_version(spec: Spec) -> Spec:
    """首版不支持数值型系统输出：引用它们的需求与假设标为超出范围，并从求解模型中去掉这些变量。"""
    # M2 抽取术语时允许数值型输出（如“输液速率”），因为文档里确实有这种量；
    # 到这里再统一处理，保证进入求解的模型满足首版限制，CEGIS 循环一定能结束
    bad = {v.name for v in spec.outputs() if v.type not in ("bool", "enum")}
    if not bad:
        return spec
    reqs = []
    for r in spec.requirements:
        used = (free_vars(r.condition) if r.condition else set()) | (free_vars(r.response) if r.response else set())
        if used & bad and r.status == "formalized":
            r = r.model_copy(update={"status": "out_of_scope",
                                     "issues": [*r.issues, f"引用了数值型系统输出 {sorted(used & bad)}，首版不支持"]})
        reqs.append(r)
    asms = []
    for a in spec.assumptions:
        if a.expr is not None and free_vars(a.expr) & bad:
            a = a.model_copy(update={"expr": None,
                                     "issues": [*a.issues, f"引用了数值型系统输出 {sorted(free_vars(a.expr) & bad)}，首版不支持"]})
        asms.append(a)
    return Spec(variables=[v for v in spec.variables if v.name not in bad], assumptions=asms, requirements=reqs)


def _glossary_problems(terms: TermModel, reqs: list[Requirement], asms: list[Assumption]) -> list[str]:
    """形式化时暴露的、可能由术语表缺陷造成的问题，交给 repair_terms 判断。"""
    out = [f"{r.id} 待澄清：{'；'.join(r.issues)}" for r in reqs if r.status == "needs_clarification"]
    for a in asms:
        # 只看文档原文中的假设。为推测假设拆分变量，会让原本相连的条目只能靠未确认的假设联系，反而丢失冲突
        if a.source != "document":
            continue
        if a.expr is None:
            out.append(f"{a.id}（领域假设“{a.text}”）无法形式化：{'；'.join(a.issues)}")
        elif is_tautology(terms.variables, a.expr):
            out.append(f"{a.id}（领域假设“{a.text}”）译成了恒真式，不起作用，可能是两个概念用了同一个变量")
        elif a.issues:
            out.append(f"{a.id}（领域假设“{a.text}”）译文存疑：{'；'.join(a.issues)}")
    return out


def _n_usable(result) -> int:
    reqs, asms = result[:2]
    return sum(r.status == "formalized" for r in reqs) + sum(a.expr is not None for a in asms)


def _used_vars(result) -> dict[str, set[str]]:
    # 参与检测的条目 → 它引用的变量
    reqs, asms = result[:2]
    used = {r.id: free_vars(r.response) | (free_vars(r.condition) if r.condition else set())
            for r in reqs if r.status == "formalized"}
    return used | {a.id: free_vars(a.expr) for a in asms if a.usable}


def _linked_pairs(result) -> set[frozenset[str]]:
    """通过共享变量（直接或经其他条目）相互联系的条目对。没有联系的条目不可能出现在同一个冲突中。"""
    used = _used_vars(result)
    groups: list[tuple[set[str], set[str]]] = []  # （条目，变量）
    for i, vs in used.items():
        ids, names = {i}, set(vs)
        rest = []
        for g in groups:
            if g[1] & names:
                ids, names = ids | g[0], names | g[1]
            else:
                rest.append(g)
        groups = [*rest, (ids, names)]
    return {frozenset(p) for ids, _ in groups for p in combinations(sorted(ids), 2)}


def analyze(text: str, client: LLMClient, samples: int = 3, tests: bool = True, term_review: bool = True,
            progress: Optional[Progress] = None, term_repair: bool = True) -> Analysis:
    # samples：每条需求翻译几次（≥2 时做多次采样等价性检查）
    # tests：是否生成独立测试用例；term_review：是否做术语复核；term_repair：形式化暴露术语表缺陷时是否修补一次
    say = progress or (lambda _m: None)  # 没有传进度回调时，用一个什么都不做的函数

    say("M1 拆分需求")
    items = split_document(text)
    if not items:
        raise ValueError("文档中没有识别出需求条目")

    say(f"M2 抽取术语（{len(items)} 个条目）")
    terms = extract_terms(client, items)
    notes: list[str] = []
    if term_review:
        say("M2 术语复核")
        try:
            review = review_terms(client, terms, items)
        except LLMError as ex:
            notes.append(f"术语复核失败，沿用原术语表：{ex}")
        else:
            for m in review.merges:
                notes.append(f"术语复核：{'、'.join(m.merge)} 并入 {m.keep}（{m.reason}）")
            terms = apply_merges(terms, review)

    pending: list[str] = []  # 待回答队列模式下，同一阶段的请求先全部收集，再一起交给外部作答

    def attempt(fn, *args, **kwargs):
        # 调用 fn；若请求进入了待回答队列，记下请求并返回 None，继续处理下一条，
        # 而不是在第一条就中断。这样一轮就能把本阶段的所有请求都登记到队列里
        try:
            return fn(*args, **kwargs)
        except PendingLLM as p:
            pending.extend(p.keys)
            return None

    def formalize_all(terms: TermModel):
        # ---- M3：逐条形式化。需求 → Requirement；领域假设 → Assumption；其他条目跳过
        reqs: list[Requirement] = []
        asms: list[Assumption] = []
        sample_sets: dict[str, list[Requirement]] = {}  # 需求编号 → 多次采样得到的全部翻译
        msgs: list[str] = []
        for it in items:
            kind = terms.kind_of(it.id)
            try:
                if kind == "requirement":
                    say(f"M3 形式化 {it.id}")
                    first = attempt(formalize_requirement, client, terms, it, sample=0)
                    runs = [first]
                    for k in range(1, samples):
                        try:
                            runs.append(attempt(formalize_requirement, client, terms, it, sample=k))
                        except LLMError as ex:
                            msgs.append(f"{it.id} 第 {k + 1} 次采样失败：{ex}")
                    if first is not None:
                        sample_sets[it.id] = [r for r in runs if r is not None]
                        reqs.append(first)  # 以第 1 次翻译作为正式结果，其余只用于等价性比较
                elif kind == "assumption":
                    say(f"M3 形式化领域假设 {it.id}")
                    a = attempt(formalize_assumption, client, terms, it.id, it.text, "document")
                    if a is not None:
                        asms.append(a)
            except LLMError as ex:
                # 多次重试仍得不到合法输出：不中断整个流程，把这条需求标为待澄清
                msgs.append(f"{it.id}：{ex}")
                if kind == "requirement":
                    reqs.append(Requirement(id=it.id, text=it.text, pattern="universal", modality="shall",
                                            status="needs_clarification", issues=[f"未能得到合法的形式化：{ex}"]))
        # 推测假设编号为 H1、H2……，source 为 inferred，需用户确认后才参与求解
        for k, h in enumerate(terms.inferred_assumptions, 1):
            say(f"M3 形式化推测假设 H{k}")
            try:
                a = attempt(formalize_assumption, client, terms, f"H{k}", f"{h.text}（推测依据：{h.reason}）", "inferred")
                if a is not None:
                    asms.append(a)
            except LLMError as ex:
                msgs.append(f"H{k}：{ex}")
        if pending:  # 本阶段有未作答的请求：一起抛出，等外部作答后重新运行
            raise PendingLLM(pending)
        return reqs, asms, sample_sets, msgs

    result = formalize_all(terms)
    if term_repair:
        problems = _glossary_problems(terms, *result[:2])
        if problems:
            say("M2 术语表修补")
            try:
                rep = supported_repair(terms, repair_terms(client, terms, items, problems))
                if rep.add or rep.set_kind:
                    fixed = apply_repair(terms, rep)
                    again = formalize_all(fixed)
                    what = "、".join([f"新增 {v.name}" for v in rep.add] + [f"{c.name} 改为 {c.kind}" for c in rep.set_kind])
                    # 以下情况沿用原术语表：能参与检测的条目变少；原来有联系的条目断开；
                    # 或只是新增了变量，但没有一个被两个以上条目用到（不可能带来新的冲突，重新翻译只会增加波动）
                    uses = list(_used_vars(again).values())
                    if _n_usable(again) < _n_usable(result):
                        notes.append(f"术语表修补后可用条目变少，未采用：{what}")
                    elif lost := _linked_pairs(result) - _linked_pairs(again):
                        pairs = "、".join("-".join(sorted(p)) for p in sorted(lost, key=sorted)[:5])
                        notes.append(f"术语表修补会断开条目之间的联系（{pairs}），未采用：{what}")
                    elif not rep.set_kind and not any(sum(v.name in u for u in uses) > 1 for v in rep.add):
                        notes.append(f"术语表修补新增的变量没有被两个以上条目用到，未采用：{what}")
                    else:
                        terms, result = fixed, again
                        notes.append(f"术语表修补：{what}（{rep.reason}）")
            except LLMError as ex:
                notes.append(f"术语表修补失败，沿用原术语表：{ex}")
    reqs, asms, sample_sets, msgs = result
    notes += msgs

    spec = _restrict_first_version(Spec(variables=terms.variables, assumptions=asms, requirements=reqs))
    for issue in check_spec(spec):  # 兜底：仍有问题的条目不参与检测
        notes.append(str(issue))

    # ---- M4：翻译核对。模板复述（确定性）+ 独立测试用例、多次采样等价性（LLM 辅助）
    checks: dict[str, RequirementCheck] = {}
    terms_json = terms.variables_json()
    for r in spec.requirements:
        chk = RequirementCheck(r.id, paraphrase(r, spec))
        checks[r.id] = chk
        if r.status != "formalized":
            continue
        item = next(it for it in items if it.id == r.id)  # 找回原始条目（生成用例只给原文，不给译文）
        if tests:
            say(f"M4 生成独立测试用例 {r.id}")
            try:
                # 用完整术语表校验：提示词列出了全部变量，包括求解时去掉的数值型输出（run_tests 会忽略它们）
                suite = attempt(generate_tests, client, terms.variables, item, terms_json)
                if suite is not None:
                    chk.tests = run_tests(spec, r, suite)
            except LLMError as ex:
                chk.errors.append(f"测试用例生成失败：{ex}")
        if len(sample_sets.get(r.id, [])) > 1:
            try:
                cmp = compare_samples(spec, sample_sets[r.id])
                chk.disagreements, chk.status_mismatch, chk.undetermined_pairs = (
                    cmp.disagreements, cmp.status_mismatch, cmp.undetermined)
            except (KeyError, ValueError) as ex:
                chk.status_mismatch = f"多次翻译无法比较：{ex}"
    if pending:
        raise PendingLLM(pending)
    say("完成")
    return Analysis(items, terms, spec, checks, notes)
