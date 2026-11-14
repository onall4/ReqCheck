"""M2 术语与假设抽取、M3 需求形式化（LLM，受 schema 约束并经静态校验）。"""

from __future__ import annotations

import json
import re
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from . import prompts
from .check import check_spec
from .llm import LLMClient, ask_json
from .model import Assumption, Expr, Location, Requirement, Spec, Variable
from .split import Item

_NAME = re.compile(r"^[a-z][a-z0-9_]*$")


class _Draft(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- M2


class ItemKind(_Draft):
    id: str
    kind: Literal["requirement", "assumption", "other"]
    reason: str = ""


class InferredAssumption(_Draft):
    text: str
    reason: str


class TermModel(_Draft):
    variables: list[Variable]
    items: list[ItemKind]
    inferred_assumptions: list[InferredAssumption] = Field(default_factory=list)

    def kind_of(self, item_id: str) -> str:
        return next((k.kind for k in self.items if k.id == item_id), "other")

    def variables_json(self) -> str:
        return json.dumps([v.model_dump(exclude_none=True) for v in self.variables], ensure_ascii=False, indent=1)


def _items_text(items: list[Item]) -> str:
    return "\n".join(f"{it.id}：{it.text}" for it in items)


def extract_terms(client: LLMClient, items: list[Item]) -> TermModel:
    ids = [it.id for it in items]

    def validate(tm: TermModel) -> list[str]:
        errs = []
        got = [k.id for k in tm.items]
        if sorted(got) != sorted(ids):
            errs.append(f"items 必须恰好覆盖这些编号各一次：{ids}，实际为 {got}")
        for v in tm.variables:
            if not _NAME.match(v.name):
                errs.append(f"变量名 {v.name} 不是 snake_case")
        errs += [str(i) for i in check_spec(Spec(variables=tm.variables), first_version=False)]
        return errs

    return ask_json(client, system=prompts.terms_system(prompts.schema_block(TermModel)),
                    user=f"需求条目：\n{_items_text(items)}", model=TermModel, tag="terms", validate=validate)


# ---------------------------------------------------------------- M3


class RequirementDraft(_Draft):
    pattern: Literal["universal", "conditional", "prohibition"]
    condition: Optional[Expr] = None
    modality: Literal["shall", "shall_not"]
    response: Optional[Expr] = None
    status: Literal["formalized", "needs_clarification", "out_of_scope"] = "formalized"
    issues: list[str] = Field(default_factory=list)

    def to_requirement(self, item_id: str, text: str, location: Optional[Location]) -> Requirement:
        return Requirement(id=item_id, text=text, location=location, **self.model_dump())


class AssumptionDraft(_Draft):
    scope: Literal["env", "output", "mixed"]
    expr: Optional[Expr] = None
    issues: list[str] = Field(default_factory=list)

    def to_assumption(self, id_: str, text: str, source: str, confirmed: bool = False) -> Assumption:
        return Assumption(id=id_, text=text, source=source, confirmed=confirmed, **self.model_dump())


def requirement_issues(variables: list[Variable], r: Requirement) -> list[str]:
    """静态校验单条需求，返回反馈给 LLM 的问题列表。"""
    if r.status != "formalized":
        return [] if r.issues else ["status 不是 formalized 时必须在 issues 中写出原因或待澄清的问题"]
    return [i.message for i in check_spec(Spec(variables=variables, requirements=[r])) if i.target == r.id]


def assumption_issues(variables: list[Variable], a: Assumption) -> list[str]:
    if a.expr is None:
        return [] if a.issues else ["expr 为 null 时必须在 issues 中说明原因"]
    return [i.message for i in check_spec(Spec(variables=variables, assumptions=[a])) if i.target == a.id]


def _location(item: Item) -> Location:
    return Location(section=item.section, line=item.line)


def formalize_requirement(client: LLMClient, terms: TermModel, item: Item, sample: int = 0) -> Requirement:
    loc = _location(item)

    def validate(d: RequirementDraft) -> list[str]:
        return requirement_issues(terms.variables, d.to_requirement(item.id, item.text, loc))

    draft = ask_json(client, system=prompts.formalize_system(prompts.schema_block(RequirementDraft),
                                                             terms.variables_json()),
                     user=f"编号：{item.id}\n原文：{item.text}", model=RequirementDraft,
                     tag=f"formalize:{item.id}", sample=sample, validate=validate)
    return draft.to_requirement(item.id, item.text, loc)


def formalize_assumption(client: LLMClient, terms: TermModel, id_: str, text: str, source: str) -> Assumption:
    def validate(d: AssumptionDraft) -> list[str]:
        return assumption_issues(terms.variables, d.to_assumption(id_, text, source))

    draft = ask_json(client, system=prompts.assumption_system(prompts.schema_block(AssumptionDraft),
                                                              terms.variables_json()),
                     user=f"编号：{id_}\n原文：{text}", model=AssumptionDraft, tag=f"assumption:{id_}",
                     validate=validate)
    return draft.to_assumption(id_, text, source)
