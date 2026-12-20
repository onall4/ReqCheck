"""漏报分析：对 ReqCheck 每个没有找到的真值冲突，列出各条目在流水线中的状态，供人工判定原因。只读缓存。

运行：PYTHONPATH="src;experiments" python experiments/miss_analysis.py [轮次 ...]
"""

import json
import sys
from pathlib import Path

from natural_errors import Cache
from reqcheck.evaluation import load_dataset, predict_enumeration, predict_scene_search, translation_accuracy
from reqcheck.llm import LLMError, cache_key
from reqcheck.pipeline import analyze
from reqcheck.render import render_bool
from reqcheck.solve import Checker, Status

ROOT = Path(__file__).resolve().parents[1]


class RoundCache(Cache):
    def __init__(self, model_id, rnd):
        super().__init__(model_id)
        self.dir = ROOT / ".cache" / ("llm-deepseek" if rnd == 1 else f"llm-deepseek-r{rnd}")

    def complete(self, *, system, user, schema=None, tag="", sample=0):
        p = self.dir / f"{cache_key(self.model_id, system, user, schema, sample)}.json"
        if not p.exists():
            raise LLMError(f"缓存中没有 {tag}")
        return json.loads(p.read_text(encoding="utf-8"))["text"]


def state(i, case, a, tr):
    kind = a.terms.kind_of(i)
    r = next((r for r in a.spec.requirements if r.id == i), None)
    if r is not None:
        cmpr = next((k for k in ("equivalent", "different", "unaligned", "status_mismatch") if i in tr[k]), "-")
        return f"[{kind}/{r.status}/{cmpr}] {a.checks[i].paraphrase}" + (f" 问题：{r.issues}" if r.issues else "") + (
            f" ⚠{len(a.checks[i].flags)}" if a.checks[i].flags else "")
    x = next((x for x in a.spec.assumptions if x.id == i), None)
    if x is not None:
        return f"[{kind}/假设 {x.scope}] {render_bool(x.expr, a.spec) if x.expr else '未形式化'}" + (f" 问题：{x.issues}" if x.issues else "")
    return f"[{kind}] 未参与"


def recover(g, case, spec, base):
    """逐条确认推测假设（相当于用户点“确认”），返回能找回漏报 g 的假设及其带来的新误报。"""
    out = []
    for h in spec.assumptions:
        if h.source != "inferred" or h.expr is None:
            continue
        trial = spec.model_copy(update={"assumptions": [x.model_copy(update={"confirmed": True}) if x.id == h.id else x
                                                        for x in spec.assumptions]})
        if Checker(trial).check_background().status != Status.CONSISTENT:
            continue
        pred = predict_enumeration(case, trial)
        if g in pred:
            out.append((h.id, h.text[:90], [sorted(p) for p in case.scored(pred - base) - set(case.conflicts)]))
    return out


def category(g, a, enum):
    """按流水线状态给出初步归类；同时满足多项时都列出。"""
    tags = []
    off = [i for i in g if not any(r.id == i for r in a.spec.formalized())
           and not any(x.id == i and x.usable for x in a.spec.assumptions)]
    if off:
        tags.append("条目未形式化：" + "、".join(sorted(off)))
    if any(p < g for p in enum):
        tags.append("只报出其中一部分")
    return tags or ["条目都已形式化，但没有连成冲突"]


def main():
    records = []
    sys.stdout.reconfigure(encoding="utf-8")
    for rnd in [int(x) for x in sys.argv[1:]] or [1]:
        for model in ("deepseek-flash", "deepseek-flash+thinking"):
            for ds in ("v1", "v2", "pure"):
                for case in load_dataset(ROOT / "datasets" / ds):
                    a = analyze(case.doc, RoundCache(model, rnd))
                    enum, scene = predict_enumeration(case, a.spec), predict_scene_search(case, a.spec)
                    missed = [g for g in case.conflicts if g not in enum]
                    only = [sorted(g) for g in case.conflicts if g in enum and g not in scene]
                    if not missed and not only:
                        continue
                    print(f"\n=== 第 {rnd} 轮 {model} {ds}/{case.name}；误报 {[sorted(p) for p in case.scored(enum) - set(case.conflicts)]}")
                    records += [{"round": rnd, "model": model, "case": case.name, "conflict": g,
                                 "tags": ["仅场景搜索漏报"], "recovered_by": []} for g in only]
                    if only:
                        print("  仅场景搜索漏报（穷举已找到）：", only)
                    tr = translation_accuracy(case, a)
                    for i in sorted({i for g in missed for i in g}):
                        print(f"  {i}「{next(x.text for x in a.items if x.id == i)}」\n      {state(i, case, a, tr)}")
                    for g in missed:
                        tags, rec = category(g, a, enum), recover(g, case, a.spec, enum)
                        print("  漏报", sorted(g), "；报出的子集：", [sorted(p) for p in enum if p < g], "；", tags)
                        for h in rec:
                            print("     确认后可找回：", *h)
                        records.append({"round": rnd, "model": model, "case": case.name, "conflict": sorted(g),
                                        "tags": tags, "recovered_by": rec})
                    print("  未确认的推测假设：", [h.text[:60] for h in a.spec.assumptions if h.source == "inferred"])
    (ROOT / "results" / "rounds" / "misses.json").write_text(json.dumps(records, ensure_ascii=False, indent=1),
                                                             encoding="utf-8")
    groups = {}
    for r in records:
        key = (r["case"], ",".join(sorted(r["conflict"], key=lambda i: int(i[1:]))), r["tags"][0].split("：")[0])
        groups.setdefault(key, []).append(f"{'思考' if 'thinking' in r['model'] else '非思考'}{r['round']}{'*' if r['recovered_by'] else ''}")
    print("\n| 用例 | 冲突 | 归类 | 出现在（* 为确认推测假设后可找回） |\n| --- | --- | --- | --- |")
    for (c, g, t), v in sorted(groups.items()):
        print(f"| {c} | {g} | {t} | {'、'.join(v)} |")


if __name__ == "__main__":
    main()
