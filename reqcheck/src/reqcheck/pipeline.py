"""端到端流水线：M1 拆分 → M2 术语 → M3 形式化 → M4 核对 → 需求模型。

冲突检测（M6）与修改方案（M7）在用户核对需求模型之后进行，见 solve.py 与 explain.py。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

from .check import check_spec
from .extract import TermModel, apply_merges, extract_terms, formalize_assumption, formalize_requirement, review_terms
from .llm import LLMClient, LLMError, PendingLLM
from .model import Assumption, Requirement, Spec, free_vars
from .render import paraphrase
from .split import Item, split_document
from .verify import RequirementCheck, compare_samples, generate_tests, run_tests

Progress = Callable[[str], None]


@dataclass
class Analysis:
    items: list[Item]
    terms: TermModel
    spec: Spec
    checks: dict[str, RequirementCheck] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def save(self, out_dir: str | Path) -> None:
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


def analyze(text: str, client: LLMClient, samples: int = 3, tests: bool = True, term_review: bool = True,
            progress: Optional[Progress] = None) -> Analysis:
    say = progress or (lambda _m: None)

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

    reqs: list[Requirement] = []
    asms: list[Assumption] = []
    sample_sets: dict[str, list[Requirement]] = {}
    pending: list[str] = []  # 待回答队列模式下，同一阶段的请求先全部收集，再一起交给外部作答

    def attempt(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except PendingLLM as p:
            pending.extend(p.keys)
            return None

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
                        notes.append(f"{it.id} 第 {k + 1} 次采样失败：{ex}")
                if first is not None:
                    sample_sets[it.id] = [r for r in runs if r is not None]
                    reqs.append(first)
            elif kind == "assumption":
                say(f"M3 形式化领域假设 {it.id}")
                a = attempt(formalize_assumption, client, terms, it.id, it.text, "document")
                if a is not None:
                    asms.append(a)
        except LLMError as ex:
            notes.append(f"{it.id}：{ex}")
            if kind == "requirement":
                reqs.append(Requirement(id=it.id, text=it.text, pattern="universal", modality="shall",
                                        status="needs_clarification", issues=[f"未能得到合法的形式化：{ex}"]))
    for k, h in enumerate(terms.inferred_assumptions, 1):
        say(f"M3 形式化推测假设 H{k}")
        try:
            a = attempt(formalize_assumption, client, terms, f"H{k}", f"{h.text}（推测依据：{h.reason}）", "inferred")
            if a is not None:
                asms.append(a)
        except LLMError as ex:
            notes.append(f"H{k}：{ex}")
    if pending:
        raise PendingLLM(pending)

    spec = _restrict_first_version(Spec(variables=terms.variables, assumptions=asms, requirements=reqs))
    for issue in check_spec(spec):  # 兜底：仍有问题的条目不参与检测
        notes.append(str(issue))

    checks: dict[str, RequirementCheck] = {}
    terms_json = terms.variables_json()
    for r in spec.requirements:
        chk = RequirementCheck(r.id, paraphrase(r, spec))
        checks[r.id] = chk
        if r.status != "formalized":
            continue
        item = next(it for it in items if it.id == r.id)
        if tests:
            say(f"M4 生成独立测试用例 {r.id}")
            try:
                suite = attempt(generate_tests, client, spec.variables, item, terms_json)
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
