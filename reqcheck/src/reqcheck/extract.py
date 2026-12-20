"""M2 术语与假设抽取、M3 需求形式化（LLM，受 schema 约束并经静态校验）。"""

# 本文件中所有 LLM 请求都走 llm.ask_json：给定输出格式（Pydantic 类）和校验函数，
# 不合格就带着错误信息重新生成。每个函数的模式都一样：
#   1. 定义一个 validate(结果) -> 错误列表；
#   2. 用 prompts.py 中的系统提示词 + 本次的输入调用 ask_json；
#   3. 把 LLM 交回的“草稿”补上编号、原文、位置等信息，变成 model.py 中的正式对象。
#
# 注意：本文件中的 Pydantic 类会被导出为 JSON Schema 发给 LLM。
# 类的文档字符串会变成 schema 中的 description，从而改变提示词和缓存键，
# 所以这里的类只用 # 注释说明，不加文档字符串。

from __future__ import annotations

import json
import re
from typing import Literal, Optional

import z3
from pydantic import BaseModel, ConfigDict, Field

from . import prompts
from .check import check_spec
from .compile import Compiled
from .llm import LLMClient, ask_json
from .model import Assumption, Expr, Implies, Location, Not, Or, And, Requirement, Spec, Variable, free_vars
from .split import Item

# 合法的变量名：小写字母开头的 snake_case，如 speed、alert_enabled
_NAME = re.compile(r"^[a-z][a-z0-9_]*$")


class _Draft(BaseModel):
    # LLM 输出“草稿”的公共基类；禁止多余字段，与 model._Node 相同
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- M2


class ItemKind(_Draft):
    # LLM 对一个条目的分类：需求 / 领域假设 / 其他（标题、说明文字等）
    # 例：car.md 中的 R3“超速报警属于声光提示的一种”应分为 assumption
    id: str
    kind: Literal["requirement", "assumption", "other"]
    reason: str = ""


class InferredAssumption(_Draft):
    # LLM 推测出的、文档中没有写明的领域假设（如“车速不会为负”）。
    # 推测假设需用户确认后才参与求解（model.Assumption.usable）
    text: str
    reason: str  # 推测依据，展示给用户以便判断是否确认


class TermModel(_Draft):
    # M2 的输出：术语表 + 每个条目的分类 + 推测假设
    variables: list[Variable]
    items: list[ItemKind]
    inferred_assumptions: list[InferredAssumption] = Field(default_factory=list)

    def kind_of(self, item_id: str) -> str:
        # 查条目的分类；没找到时当作 other（不参与后续处理）
        return next((k.kind for k in self.items if k.id == item_id), "other")

    def variables_json(self) -> str:
        # 术语表的 JSON 文本，嵌入后续提示词，让 LLM 形式化时只能使用这些变量
        return json.dumps([v.model_dump(exclude_none=True) for v in self.variables], ensure_ascii=False, indent=1)


def _items_text(items: list[Item]) -> str:
    # 把条目列表排成“编号：原文”的多行文本，作为提示词的一部分
    return "\n".join(f"{it.id}：{it.text}" for it in items)


def extract_terms(client: LLMClient, items: list[Item]) -> TermModel:
    # M2：一次读入全部条目，建立全局术语表并给条目分类。
    # 一次看全部条目（而不是逐条处理）是为了让同一事物在全文中只对应一个变量
    ids = [it.id for it in items]

    def validate(tm: TermModel) -> list[str]:
        errs = []
        got = [k.id for k in tm.items]
        # 每个条目都必须分类，且只分类一次
        if sorted(got) != sorted(ids):
            errs.append(f"items 必须恰好覆盖这些编号各一次：{ids}，实际为 {got}")
        for v in tm.variables:
            if not _NAME.match(v.name):
                errs.append(f"变量名 {v.name} 不是 snake_case")
        # 变量定义本身的静态校验（如 enum 缺少 enum_values）。
        # first_version=False：这里还不限制输出类型，数值型输出留到 pipeline 中再标为超出范围
        errs += [str(i) for i in check_spec(Spec(variables=tm.variables), first_version=False)]
        return errs

    return ask_json(client, system=prompts.terms_system(prompts.schema_block(TermModel)),
                    user=f"需求条目：\n{_items_text(items)}", model=TermModel, tag="terms", validate=validate)


# ---------------------------------------------------------------- M2 术语复核


class TermMerge(_Draft):
    # 一次合并：把 merge 中的变量并入 keep，例如 keep="speed"、merge=["velocity"]
    keep: str = Field(description="保留的变量名")
    merge: list[str] = Field(min_length=1, description="并入 keep 的变量名")
    reason: str = Field(description="依据原文说明它们为何指同一事物")


class TermReview(_Draft):
    # 术语复核的输出；没有需要合并的变量时为空列表
    merges: list[TermMerge] = Field(default_factory=list)


def review_terms(client: LLMClient, terms: TermModel, items: list[Item]) -> TermReview:
    """复核术语表：找出指同一事物、却被定义成不同变量的情况（选题报告第 2 节“跨需求术语不一致”）。"""
    # 另起一次 LLM 调用专门做这件事。若“车速”和“行驶速度”成了两个变量，
    # 涉及它们的需求在求解器看来互不相关，冲突就会漏报（评估中去掉术语模型后召回率明显下降）
    vm = {v.name: v for v in terms.variables}

    def validate(r: TermReview) -> list[str]:
        errs, used = [], set()
        for m in r.merges:
            for n in [m.keep, *m.merge]:
                if n not in vm:
                    errs.append(f"变量 {n} 不存在")
                elif n in used:  # 同一个变量不能出现在两组合并里，否则合并结果有歧义
                    errs.append(f"变量 {n} 出现在多个合并中")
                used.add(n)
            if m.keep in m.merge:
                errs.append(f"{m.keep} 不能同时是 keep 和 merge")
            # 只允许合并“类别和类型都相同”的变量，例如不能把输入变量并入输出变量
            for n in m.merge:
                if m.keep in vm and n in vm:
                    a, b = vm[m.keep], vm[n]
                    if (a.kind, a.type, a.enum_values) != (b.kind, b.type, b.enum_values):
                        errs.append(f"{n} 与 {m.keep} 的类别或类型不同，不能合并")
        return errs

    return ask_json(client, system=prompts.terms_review_system(prompts.schema_block(TermReview)),
                    user=f"需求条目：\n{_items_text(items)}\n\n术语表：\n{terms.variables_json()}",
                    model=TermReview, tag="glossary-review", validate=validate)


def apply_merges(terms: TermModel, review: TermReview) -> TermModel:
    # 执行合并：被并入变量的同义词加到保留变量上，然后从术语表中删除被并入的变量。
    # 此时还没有形式化需求，所以只需改术语表；之后形式化时 LLM 只会看到合并后的变量
    vm = {v.name: v for v in terms.variables}
    dropped = set()
    for m in review.merges:
        keep = vm[m.keep]
        # dict.fromkeys 去重并保持原有顺序（第一个同义词用于展示，顺序有意义）
        syn = list(dict.fromkeys([*keep.synonyms, *(s for n in m.merge for s in vm[n].synonyms)]))
        vm[m.keep] = keep.model_copy(update={"synonyms": syn})  # Pydantic 对象不直接修改，而是复制出新对象
        dropped |= set(m.merge)
    return terms.model_copy(update={"variables": [vm[v.name] for v in terms.variables if v.name not in dropped]})


# ---------------------------------------------------------------- M2 术语表修补


class KindChange(_Draft):
    name: str
    kind: Literal["input", "output"]


class TermRepair(_Draft):
    # 对术语表的修改；没有需要修改的地方时两个列表都为空
    set_kind: list[KindChange] = Field(default_factory=list, description="需要更正类别的变量")
    add: list[Variable] = Field(default_factory=list, description="需要新增的变量")
    reason: str = Field(default="", description="依据原文说明修改的理由")


def supported_repair(terms: TermModel, rep: TermRepair) -> TermRepair:
    # 首版不支持数值型系统输出：把数值变量改成（或新增为）输出，只会让引用它的需求全部退出检测，所以去掉这类修改
    numeric = {v.name for v in terms.variables if v.type in ("int", "real")}
    return rep.model_copy(update={
        "set_kind": [c for c in rep.set_kind if not (c.kind == "output" and c.name in numeric)
                     and any(v.name == c.name and v.kind != c.kind for v in terms.variables)],
        "add": [v for v in rep.add if not (v.kind == "output" and v.type in ("int", "real"))]})


def apply_repair(terms: TermModel, rep: TermRepair) -> TermModel:
    kinds = {c.name: c.kind for c in rep.set_kind}
    taken = {s for v in rep.add for s in v.synonyms}  # 新变量的叫法不再属于原来的变量
    old = [v.model_copy(update={"kind": kinds.get(v.name, v.kind), "synonyms": [s for s in v.synonyms if s not in taken]})
           for v in terms.variables]
    return terms.model_copy(update={"variables": [*old, *rep.add]})


def repair_terms(client: LLMClient, terms: TermModel, items: list[Item], problems: list[str]) -> TermRepair:
    """把形式化时报告的问题交回 LLM，对术语表做一次最小修改。"""
    names = {v.name for v in terms.variables}

    def validate(rep: TermRepair) -> list[str]:
        errs = [f"变量 {c.name} 不存在" for c in rep.set_kind if c.name not in names]
        errs += [f"变量名 {v.name} 不是 snake_case" for v in rep.add if not _NAME.match(v.name)]
        return errs or [str(i) for i in check_spec(Spec(variables=apply_repair(terms, rep).variables), first_version=False)]

    return ask_json(client, system=prompts.terms_repair_system(prompts.schema_block(TermRepair)),
                    user=f"需求条目：\n{_items_text(items)}\n\n术语表：\n{terms.variables_json()}\n\n形式化时报告的问题：\n"
                         + "\n".join(f"- {p}" for p in problems),
                    model=TermRepair, tag="glossary-repair", validate=validate)


def is_tautology(variables: list[Variable], e: Expr) -> bool:
    # 恒真的假设（如 A → A）不起任何作用，多半是两个概念被建成了同一个变量
    c = Compiled(Spec(variables=variables))
    s = z3.Solver()
    s.set("timeout", 5_000)
    s.add(z3.Not(c.expr(e, {**c.x, **c.y})))
    return s.check() == z3.unsat


# ---------------------------------------------------------------- M3


class RequirementDraft(_Draft):
    # LLM 形式化一条需求时填写的内容。
    # 与 model.Requirement 相比少了 id、text、location：这些由程序填入，不让 LLM 改动
    pattern: Literal["universal", "conditional", "prohibition"]
    condition: Optional[Expr] = None
    modality: Literal["shall", "shall_not"]
    response: Optional[Expr] = None
    status: Literal["formalized", "needs_clarification", "out_of_scope"] = "formalized"
    issues: list[str] = Field(default_factory=list)

    def to_requirement(self, item_id: str, text: str, location: Optional[Location]) -> Requirement:
        # 草稿 + 编号、原文、位置 → 正式的 Requirement
        return Requirement(id=item_id, text=text, location=location, **self.model_dump())


class AssumptionDraft(_Draft):
    # LLM 形式化一条领域假设时填写的内容；id、text、source 由程序填入
    scope: Literal["env", "output", "mixed"]
    expr: Optional[Expr] = None
    issues: list[str] = Field(default_factory=list)

    def to_assumption(self, id_: str, text: str, source: str, confirmed: bool = False) -> Assumption:
        return Assumption(id=id_, text=text, source=source, confirmed=confirmed, **self.model_dump())


def requirement_issues(variables: list[Variable], r: Requirement) -> list[str]:
    """静态校验单条需求，返回反馈给 LLM 的问题列表。"""
    if r.status != "formalized":
        # LLM 可以把需求标为待澄清，但必须说明原因，否则用户不知道该澄清什么
        return [] if r.issues else ["status 不是 formalized 时必须在 issues 中写出原因或待澄清的问题"]
    # 只取与这条需求有关的问题（check_spec 也会检查变量定义本身）
    return [i.message for i in check_spec(Spec(variables=variables, requirements=[r])) if i.target == r.id]


def assumption_issues(variables: list[Variable], a: Assumption) -> list[str]:
    # 与 requirement_issues 相同，针对领域假设
    if a.expr is None:
        return [] if a.issues else ["expr 为 null 时必须在 issues 中说明原因"]
    return [i.message for i in check_spec(Spec(variables=variables, assumptions=[a])) if i.target == a.id]


def with_actual_scope(variables: list[Variable], a: Assumption) -> Assumption:
    # 按实际引用的变量确定 scope，不采信 LLM 填的 mixed。
    # 只涉及输入的假设若被标为 mixed，会并入 B(x,y) 而不是 D(x)，
    # 使“假设不成立的输入”被误报为背景不一致，冲突检测随之中止
    used = free_vars(a.expr) if a.expr is not None else set()
    kinds = {v.kind for v in variables if v.name in used}
    scope = {frozenset({"input"}): "env", frozenset({"output"}): "output"}.get(frozenset(kinds), a.scope)
    return a.model_copy(update={"scope": scope})


def _negate(e: Expr) -> Expr:
    return e.arg if isinstance(e, Not) else Not(arg=e)


def _join(es: list[Expr]) -> Expr:
    return es[0] if len(es) == 1 else And(args=es)


def with_allowed_form(variables: list[Variable], r: Requirement) -> Requirement:
    """把“意思对、位置不对”的需求等价改写为首版允许的形式：condition 只含输入，response 只含输出。

    例：condition = 车门打开（输出）、shall_not 施加牵引 → 无条件，shall「车门打开 → 不施加牵引」。
    做法是把需求看作“若干前提 → 结论”，再按变量类别重新分配；无法分开时原样返回，由静态校验退回 LLM。
    """
    if r.status != "formalized" or r.response is None or (r.modality == "shall_not" and isinstance(r.response, Implies)):
        return r
    inputs = {v.name for v in variables if v.kind == "input"}
    outputs = {v.name for v in variables if v.kind == "output"}
    is_in = lambda e: free_vars(e) <= inputs
    is_out = lambda e: free_vars(e) <= outputs
    if (r.condition is None or is_in(r.condition)) and is_out(r.response):
        return r  # 已符合要求，保持 LLM 的原样

    premises: list[Expr] = [r.condition] if r.condition is not None else []
    goals: list[Expr] = [_negate(r.response) if r.modality == "shall_not" else r.response]  # 结论为 goals 的析取
    # 把结论中的前提拆出来：A→B 的 A、¬(A∧B) 的各项、A∨B 中只含输入的项
    queue, goals = goals, []
    while queue:
        g = queue.pop(0)
        if isinstance(g, Implies):
            premises.append(g.lhs)
            queue.append(g.rhs)
        elif isinstance(g, Or):
            queue += g.args
        elif isinstance(g, Not) and isinstance(g.arg, And):
            premises += g.arg.args
        elif is_in(g):
            premises.append(_negate(g))
        else:
            goals.append(g)
    flat: list[Expr] = []
    while premises:
        p = premises.pop(0)
        if isinstance(p, And):
            premises = list(p.args) + premises
        else:
            flat.append(p)
    ins, outs = [p for p in flat if is_in(p)], [p for p in flat if not is_in(p)]
    if not all(is_out(e) for e in outs + goals) or not outs + goals:
        return r  # 有的项同时含输入和输出，或只约束输入：不能改写
    names = lambda es: set().union(*(free_vars(e) for e in es))
    if outs and goals and names(outs) & names(goals):
        return r  # 如“有提示时不得有提示”：前提与结论是同一个输出，多半是选错了变量，退回 LLM
    if goals:
        goal = goals[0] if len(goals) == 1 else Or(args=goals)
        response = Implies(lhs=_join(outs), rhs=goal) if outs else goal
    else:
        response = _negate(_join(outs))
    return r.model_copy(update={"condition": _join(ins) if ins else None, "modality": "shall", "response": response,
                                "pattern": "conditional" if ins else "universal"})


def _location(item: Item) -> Location:
    return Location(section=item.section, line=item.line)


def formalize_requirement(client: LLMClient, terms: TermModel, item: Item, sample: int = 0) -> Requirement:
    # M3：把一条需求翻译成结构化需求模型。
    # sample 是采样序号：同一条需求用不同的 sample 调用多次，得到多份独立的翻译，
    # 供 verify.compare_samples 检查是否等价（选题报告 3.3 节第 4 步）
    loc = _location(item)

    def validate(d: RequirementDraft) -> list[str]:
        return requirement_issues(terms.variables, with_allowed_form(terms.variables, d.to_requirement(item.id, item.text, loc)))

    # 系统提示词里嵌入术语表：LLM 只能引用其中的变量，违反时静态校验会报“变量不存在”并要求重写
    draft = ask_json(client, system=prompts.formalize_system(prompts.schema_block(RequirementDraft),
                                                             terms.variables_json()),
                     user=f"编号：{item.id}\n原文：{item.text}", model=RequirementDraft,
                     tag=f"formalize:{item.id}", sample=sample, validate=validate)
    return with_allowed_form(terms.variables, draft.to_requirement(item.id, item.text, loc))


def formalize_assumption(client: LLMClient, terms: TermModel, id_: str, text: str, source: str) -> Assumption:
    # M3：把一条领域假设翻译成公式。source 为 document（文档原文）或 inferred（LLM 推测）
    def validate(d: AssumptionDraft) -> list[str]:
        return assumption_issues(terms.variables, d.to_assumption(id_, text, source))

    draft = ask_json(client, system=prompts.assumption_system(prompts.schema_block(AssumptionDraft),
                                                              terms.variables_json()),
                     user=f"编号：{id_}\n原文：{text}", model=AssumptionDraft, tag=f"assumption:{id_}",
                     validate=validate)
    return with_actual_scope(terms.variables, draft.to_assumption(id_, text, source))
