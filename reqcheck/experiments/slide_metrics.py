"""汇报用指标（只读缓存）：冲突区域证实比例、长推理链命中、各系统三轮平均 F1。"""

import importlib
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from statistics import mean

import legacy_rules
from miss_analysis import ROOT, RoundCache
from reqcheck import prompts
from reqcheck.ablation import formalize_smt
from reqcheck.evaluation import Score, load_dataset, predict_enumeration, score
from reqcheck.pipeline import analyze
from reqcheck.solve import Checker
from reqcheck.split import split_document

importlib.reload(prompts)


def regions(spec):
    sets = {}
    for c in Checker(spec).run("cegis", max_conflicts=1000).conflicts:
        for s in c.sets:
            sets[frozenset(s.ids)] = sets.get(frozenset(s.ids), False) or s.region.verified
    return sum(sets.values()), len(sets)


def job(a):
    ds, name, model, rnd = a
    case = next(c for c in load_dataset(ROOT / "datasets" / ds) if c.name == name)
    cache = RoundCache(model, rnd)
    full = analyze(case.doc, cache, tests=False)
    enum = predict_enumeration(case, full.spec)
    s = score(case.scored(enum), set(case.conflicts))
    long_ = [g for g, t in case.types.items() if "long-chain" in t]
    base = analyze(case.doc, cache, tests=False, term_repair=False)
    smt = formalize_smt(cache, case.name, split_document(case.doc), base.terms, base.spec)
    return ds, model, rnd, regions(full.spec), regions(smt.spec), (sum(g in enum for g in long_), len(long_)), (s.tp, s.fp, s.fn), smt.gave_up


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    jobs = [(ds, c.name, m, r) for ds in ("v1", "v2") for c in load_dataset(ROOT / "datasets" / ds)
            for m in ("deepseek-flash", "deepseek-flash+thinking") for r in (1, 2, 3)]
    agg = defaultdict(lambda: [0] * 9)
    with ProcessPoolExecutor(max_workers=8) as ex:
        for ds, m, r, a, b, l, s, gave in ex.map(job, jobs):
            for i, v in enumerate((*a, *b, *l, *s)):
                agg[(ds, m, r)][i] += v
            assert not gave, gave
    for k, v in sorted(agg.items()):
        print(k, f"区域 ReqCheck {v[0]}/{v[1]}，直接写公式 {v[2]}/{v[3]}；长链 {v[4]}/{v[5]}；TP/FP/FN {v[6]}/{v[7]}/{v[8]}")
    tot = [sum(v[i] for v in agg.values()) for i in range(6)]
    print("合计", tot)

    def f1(d, ds, t, sysname):
        cases, out = {c.name: c for c in load_dataset(ROOT / "datasets" / ds)}, []
        for r in (1, 2, 3):
            p, s, n = ROOT / "results" / d / f"{ds}-deepseek-flash{t}-r{r}" / "results.json", Score(0, 0, 0), 0
            for x in json.loads(p.read_text(encoding="utf-8")) if p.exists() else []:
                if x["system"] == sysname:
                    c, n = cases[x["case"]], n + 1
                    s += score(c.scored({frozenset(i) for i in x["predicted"]}), set(c.conflicts))
            if n == len(cases):
                out.append(s)
        return f"{mean(s.f1 for s in out):.2f} {[(s.tp, s.fp, s.fn) for s in out]}" if len(out) == 3 else "—"

    src = {"reqcheck-enum": "rounds-repair", "llm-doc": "rounds-final", "llm-pair": "rounds", "ablate-noterms": "rounds-final",
           "ablate-smt": "rounds-final", "sat-only": "rounds"}
    for s, d in src.items():
        for ds in ("v1", "v2", "pure", "fret"):
            for t in ("", "-thinking"):
                print(s, ds, t or "非思考", f1("rounds-fret" if ds == "fret" else d, ds, t, s))
