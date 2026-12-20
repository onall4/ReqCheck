"""M7 冲突解释与候选修改方案（选题报告 3.6 节）。

LLM 生成方案后，每个方案都会回到求解器重新验证：原冲突场景是否消除，以及在已形式化的需求、
已确认的背景约束和支持的表达范围内是否还有其他冲突。结果连同检查范围一起展示，由用户决定是否采用。
"""

# 流程：explain_conflict（LLM 给出解释和 1–3 个方案）→ 对每个方案调用 verify_fix（求解器重新验证）。
# FixDraft、Explanation 会导出为 JSON Schema 发给 LLM，所以只用 # 注释，不加文档字符串。

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Literal, Optional

import z3
from pydantic import BaseModel, ConfigDict, Field

from . import prompts
from .check import check_spec
from .extract import AssumptionDraft, RequirementDraft
from .llm import LLMClient, ask_json
from .model import Spec
from .render import paraphrase
from .solve import Checker, ConflictSet, Scene, Status, Undetermined


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FixDraft(_M):
    # 一个候选修改方案，例如“R2 增加例外：超速报警除外”：
    #   kind="modify_requirement"，target_id="R2"，new_text=修改后的原文，
    #   requirement=修改后的形式化（与 M3 形式化的格式相同）
    description: str  # 给用户看的方案说明
    kind: Literal["modify_requirement", "remove_requirement", "modify_assumption"]
    target_id: str  # 要修改或删除的需求 / 假设编号
    new_text: Optional[str] = None  # 修改后的原文；不填则沿用旧原文
    requirement: Optional[RequirementDraft] = None  # kind 为 modify_requirement 时必填
    assumption: Optional[AssumptionDraft] = None  # kind 为 modify_assumption 时必填


class Explanation(_M):
    # LLM 对一个冲突的输出：一段解释 + 1–3 个候选方案
    explanation: str
    fixes: list[FixDraft] = Field(min_length=1, max_length=3)


def apply_fix(spec: Spec, fix: FixDraft) -> Spec:
    # 把方案应用到需求模型上，返回一份新的 Spec（不修改原 Spec，方便逐个方案独立验证）
    reqs, asms = list(spec.requirements), list(spec.assumptions)
    if fix.kind == "remove_requirement":
        reqs = [r for r in reqs if r.id != fix.target_id]
    elif fix.kind == "modify_requirement":
        old = spec.item(fix.target_id)
        if fix.requirement is None:
            raise ValueError("modify_requirement 缺少 requirement")
        new = fix.requirement.to_requirement(old.id, fix.new_text or old.text, getattr(old, "location", None))
        reqs = [new if r.id == old.id else r for r in reqs]
    else:
        old = spec.item(fix.target_id)
        if fix.assumption is None:
            raise ValueError("modify_assumption 缺少 assumption")
        new = fix.assumption.to_assumption(old.id, fix.new_text or old.text, old.source, old.confirmed)
        asms = [new if a.id == old.id else a for a in asms]
    return spec.model_copy(update={"requirements": reqs, "assumptions": asms})


def _fix_issues(spec: Spec, fix: FixDraft) -> list[str]:
    # 方案本身是否合法：目标存在、种类与目标匹配、改完后能通过静态校验。
    # 返回的问题会反馈给 LLM 重新生成（作为 ask_json 的 validate）
    try:
        target = spec.item(fix.target_id)
    except KeyError:
        return [f"target_id {fix.target_id} 不存在"]
    want = "assumption" if fix.kind == "modify_assumption" else "requirement"
    if (want == "assumption") != (target in spec.assumptions):
        return [f"{fix.kind} 的 target_id 必须是一条{'领域假设' if want == 'assumption' else '需求'}"]
    try:
        new = apply_fix(spec, fix)
    except ValueError as ex:
        return [str(ex)]
    return [str(i) for i in check_spec(new) if i.target == fix.target_id]


def explain_conflict(client: LLMClient, spec: Spec, scene: Scene, cs: ConflictSet) -> Explanation:
    # 把求解器的结论（场景、最小冲突子集、区域）整理成提示词交给 LLM。
    # LLM 只负责“解释”和“提方案”，是否真的冲突已由求解器确定
    lines = []
    for id_ in cs.ids:
        it = spec.item(id_)
        if id_ in {a.id for a in spec.assumptions}:
            lines.append(f"- {id_}（领域假设）原文：{it.text}\n  形式化：{json.dumps(it.expr.model_dump(), ensure_ascii=False)}")
        else:
            lines.append(f"- {id_}（需求）原文：{it.text}\n  复述：{paraphrase(it, spec)}")
    vm = spec.var_map()
    scene_text = "，".join(f"{vm[k].label} = {v}" for k, v in scene.py().items())
    region = f"已证实的冲突区域：{cs.region.text(spec)}" if cs.region.verified else "冲突区域未证实"
    terms = json.dumps([v.model_dump(exclude_none=True) for v in spec.variables], ensure_ascii=False)
    user = f"术语表：{terms}\n\n冲突场景：{scene_text}\n{region}\n\n最小冲突子集：\n" + "\n".join(lines)

    def validate(e: Explanation) -> list[str]:
        errs = []
        for k, f in enumerate(e.fixes, 1):
            errs += [f"方案 {k}：{m}" for m in _fix_issues(spec, f)]
        return errs

    return ask_json(client, system=prompts.explain_system(prompts.schema_block(Explanation)), user=user,
                    model=Explanation, tag="explain:" + ",".join(sorted(cs.ids)), validate=validate)


@dataclass
class FixVerification:
    # 一个方案的验证结果
    resolves_scene: Optional[bool]  # None 表示未能判定
    status: Status  # 修改后重新检测的结论
    remaining_conflicts: int
    scope: str
    detail: str = ""

    def summary(self) -> str:
        # 一句话总结，如“原冲突场景已消除；检查范围内未发现其他冲突。检查范围：……”
        scene ={True: "原冲突场景已消除", False: "原冲突场景仍然冲突", None: "原冲突场景未能判定"}[self.resolves_scene]
        if self.status == Status.NO_CONFLICT and self.remaining_conflicts == 0:
            rest = "检查范围内未发现其他冲突"
        elif self.status == Status.UNKNOWN:
            rest = f"重新检测未能判定：{self.detail}"
        elif self.status == Status.BACKGROUND_INCONSISTENT:
            rest = "修改后背景约束不一致"
        else:
            rest = f"仍发现 {self.remaining_conflicts} 处冲突"
        return f"{scene}；{rest}。{self.scope}"


def verify_fix(spec: Spec, fix: FixDraft, scene: Scene, method: str = "cegis") -> FixVerification:
    # 验证一个方案，分两部分：
    new = apply_fix(spec, fix)
    ch = Checker(new)
    try:
        # 1. 原冲突场景是否消除：固定原场景，修改后的需求 + 背景能否同时满足
        s = ch._solver()
        s.add(*scene.fix(ch.c.x), ch.c.background(ch.c.y), ch.c.requirements(ch.c.y))
        resolves: Optional[bool] = ch._check(s) == z3.sat
    except Undetermined:
        resolves = None
    # 2. 有没有引入或残留其他冲突：对修改后的模型完整重跑一遍检测
    report = ch.run(method, max_conflicts=5)
    # 检查范围：明确告诉用户哪些条目没有参与验证（待澄清的需求、未确认的假设），
    # 不能笼统地说“修改后没有冲突”（选题报告修改建议第 5 条）
    skipped = [r.id for r in new.requirements if r.status != "formalized"]
    skipped += [a.id for a in new.assumptions if not a.usable]
    scope = (f"检查范围：{len(new.formalized())} 条已形式化需求、{len(ch.c.background_items())} 条已确认背景约束"
             + (f"；未参与：{', '.join(skipped)}" if skipped else "") + "。")
    if report.background.status != Status.CONSISTENT:
        return FixVerification(resolves, report.background.status, 0, scope, report.background.detail)
    final = report.final.status if report.final else Status.NO_CONFLICT
    return FixVerification(resolves, final, len(report.conflicts), scope, report.final.detail if report.final else "")
