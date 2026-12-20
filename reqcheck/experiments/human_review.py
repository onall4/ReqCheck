"""模拟人工核验（NASA 状态机）：导出界面上可见的内容供核验者修改，再用核验后的模型重新检测。

核验者是没有看过标准答案的 Claude 子代理，不是真人。
没有给纯 LLM 设置同样的核验，因此核验前后的提升包含核验者本身的贡献。
用法：python experiments/human_review.py export WORKDIR | score WORKDIR
"""

import importlib
import json
import sys
from pathlib import Path

import legacy_rules  # noqa: F401
from inspect_round import ClaudeCache
from miss_analysis import ROOT, RoundCache
from reqcheck import prompts
from reqcheck.check import check_spec
from reqcheck.evaluation import load_dataset, predict_enumeration, score
from reqcheck.model import Spec
from reqcheck.pipeline import analyze
from reqcheck.render import boundary_notes, paraphrase, render_bool

importlib.reload(prompts)
CASE = load_dataset(ROOT / "datasets" / "fret")[0]
RUNS = {"tool-1": RoundCache("deepseek-flash+thinking", 1), "tool-2": RoundCache("deepseek-flash+thinking", 2),
        "tool-3": RoundCache("deepseek-flash+thinking", 3), "tool-4": ClaudeCache(5)}


def analysis(name):
    return analyze(CASE.doc, RUNS[name], samples=1 if name == "tool-4" else 3)


def export(work):
    for name in RUNS:
        a = analysis(name)
        d = work / name
        d.mkdir(parents=True, exist_ok=True)
        lines = ["# 需求文档原文", "", CASE.doc, "", "# 工具的分析结果", "", "## 术语表", "",
                 "| 变量 | 类别 | 类型 / 取值 | 文档中的叫法 |", "| --- | --- | --- | --- |"]
        lines += [f"| {v.name} | {'输入' if v.kind == 'input' else '输出'} | {'、'.join(v.enum_values) if v.enum_values else v.type} | {'、'.join(v.synonyms)} |" for v in a.spec.variables]
        lines += ["", "## 领域假设（推测的假设需确认后才会使用）", ""]
        lines += [f"- {x.id}（{'推测' if x.source == 'inferred' else '文档'}，{'已确认' if x.usable else '未确认或未形式化'}）{x.text}\n  - 译文：{render_bool(x.expr, a.spec) if x.expr else '未能形式化'}" + "".join(f"\n  - 备注：{i}" for i in x.issues) for x in a.spec.assumptions] or ["无"]
        lines += ["", "## 逐条核对", ""]
        for r in a.spec.requirements:
            st = {"formalized": "已形式化", "needs_clarification": "待澄清", "out_of_scope": "超出范围"}[r.status]
            lines += [f"### {r.id}（{st}）", f"- 原文：{r.text}", f"- 中文复述：{paraphrase(r, a.spec)}"]
            lines += [f"- 边界：{b}" for b in boundary_notes(r, a.spec)] + [f"- 备注 / 澄清问题：{i}" for i in r.issues]
            lines += [f"- ⚠ {f}" for f in a.checks[r.id].flags] + [""]
        (d / "review.md").write_text("\n".join(lines), encoding="utf-8")
        (d / "spec.json").write_text(a.spec.model_dump_json(indent=1, exclude_none=True), encoding="utf-8")
        (d / "schema.json").write_text(json.dumps(Spec.model_json_schema(), ensure_ascii=False), encoding="utf-8")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    work, gold = Path(sys.argv[2]), set(CASE.conflicts)
    if sys.argv[1] == "export":
        return export(work)
    show = lambda p: f"{(s := score(p, gold)).tp}/{s.fp}/{s.fn} F1={s.f1:.2f} 漏 {[sorted(g) for g in gold - p]} 误 {[sorted(x) for x in p - gold]}"
    for name in RUNS:
        before = predict_enumeration(CASE, analysis(name).spec)
        f = work / name / "spec_reviewed.json"
        if not f.exists():
            print(name, "尚未核验")
            continue
        try:
            spec = Spec.model_validate_json(f.read_text(encoding="utf-8"))
        except ValueError as ex:
            print(name, "格式错误", str(ex)[:800])
            continue
        if issues := check_spec(spec):
            print(name, "静态校验未通过：", [str(i) for i in issues])
            continue
        print(name, "\n  核验前", show(before), "\n  核验后", show(predict_enumeration(CASE, spec)))


if __name__ == "__main__":
    main()
