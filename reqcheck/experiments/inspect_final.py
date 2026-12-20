"""最终 DeepSeek 轮次的漏报、误报与真实误译的警告情况（只读缓存，当前规则）。"""

import importlib
import sys
from collections import Counter

import legacy_rules
from miss_analysis import ROOT, RoundCache, recover, state
from reqcheck import prompts
from reqcheck.evaluation import load_dataset, predict_enumeration, translation_accuracy
from reqcheck.pipeline import analyze
from reqcheck.report import isolated_requirements

importlib.reload(prompts)
sys.stdout.reconfigure(encoding="utf-8")
tab = Counter()
for model in ("deepseek-flash", "deepseek-flash+thinking"):
    for rnd in (1, 2, 3):
        for ds in ("v1", "v2", "pure"):
            for case in load_dataset(ROOT / "datasets" / ds):
                a = analyze(case.doc, RoundCache(model, rnd), tests=rnd == 1)
                tr, gold = translation_accuracy(case, a), set(case.conflicts)
                enum = predict_enumeration(case, a.spec)
                missed, fp = gold - enum, case.scored(enum) - gold
                if rnd == 1:
                    for r in a.spec.formalized():
                        k = next((k for k in ("equivalent", "different", "unaligned", "status_mismatch") if r.id in tr[k]), "other")
                        bad_test = any(not t.ok for t in a.checks[r.id].tests)
                        tab[(model, k, "用例报警" if bad_test else "其他警告" if a.checks[r.id].flags else "无警告")] += 1
                        if k == "different" or (k == "equivalent" and bad_test):
                            print(f"  [{model}] {case.name} {r.id} {k} 用例报警={bad_test}：{r.text[:90]} → {a.checks[r.id].paraphrase[:150]}")
                errs = [c.errors for c in a.checks.values() if c.errors]
                if missed or fp or errs:
                    print(f"\n== {model} r{rnd} {case.name} 漏 {[sorted(g) for g in missed]} 误 {[sorted(p) for p in fp]} 孤立 {[(r.id, [h.id for h in x]) for r, x in isolated_requirements(a.spec)]} 用例错误 {str(errs)[:150] if errs else ''}")
                    for i in sorted({i for g in missed | fp for i in g}):
                        print("   ", i, state(i, case, a, tr)[:330])
                    for g in missed:
                        print("    漏", sorted(g), "确认后可找回：", [(h, fpn) for h, _, fpn in recover(g, case, a.spec, enum)])
print()
for k, v in sorted(tab.items()):
    print(k, v)
