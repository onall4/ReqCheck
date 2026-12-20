"""反事实检验：shall_not + 蕴含式响应（不得「若 A 则 B」）按字面编译为 ¬(A→B)，即 A 必须成立且 B 不成立。
把它改读为 A → ¬B 后重新计分，衡量这一类误译对结果的影响；并统计 M4 对真实误译的警告情况。只读缓存。"""

import sys
from collections import Counter

from natural_errors import ROOT, Cache, analyze, load_dataset, translation_accuracy

from reqcheck.evaluation import Score, predict_enumeration, predict_scene_search, score
from reqcheck.model import Implies, not_

sys.stdout.reconfigure(encoding="utf-8")
for model in ("deepseek-flash", "deepseek-flash+thinking"):
    tab, hit = Counter(), []
    for ds in ("v1", "v2", "pure"):
        tot = {k: Score(0, 0, 0) for k in ("场景搜索 原", "场景搜索 改读", "穷举 原", "穷举 改读")}
        for case in load_dataset(ROOT / "datasets" / ds):
            a = analyze(case.doc, Cache(model))
            tr = translation_accuracy(case, a)
            for r in a.spec.formalized():
                k = next((k for k in ("equivalent", "different", "unaligned", "status_mismatch") if r.id in tr[k]), "other")
                tab[(k, "有警告" if a.checks[r.id].flags else "无警告")] += 1
            reqs = []
            for r in a.spec.requirements:
                if r.status == "formalized" and r.modality == "shall_not" and isinstance(r.response, Implies):
                    hit.append(f"{case.name}:{r.id}{'（有警告）' if a.checks[r.id].flags else ''}")
                    r = r.model_copy(update={"modality": "shall", "response": r.response.model_copy(
                        update={"rhs": not_(r.response.rhs)})})
                reqs.append(r)
            for tag, spec in (("原", a.spec), ("改读", a.spec.model_copy(update={"requirements": reqs}))):
                for name, fn in (("场景搜索", predict_scene_search), ("穷举", predict_enumeration)):
                    tot[f"{name} {tag}"] += score(case.scored(fn(case, spec)), set(case.conflicts))
        print(model, ds, {k: f"{s.tp}/{s.fp}/{s.fn} F1={s.f1:.2f}" for k, s in tot.items()})
    print("  涉及：", hit, "\n  译文对照 × 警告：", dict(tab))
