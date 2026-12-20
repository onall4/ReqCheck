"""验证漏报归因：(1) 放宽穷举上限后，确认推测假设能否找回漏报；(2) 场景搜索的漏报来自冲突数上限还是区域排除。只读缓存。"""

import sys
from concurrent.futures import ProcessPoolExecutor

from miss_analysis import ROOT, RoundCache
from reqcheck.evaluation import _doc_ids, load_dataset
from reqcheck.groundtruth import minimal_conflicts
from reqcheck.pipeline import analyze
from reqcheck.solve import Checker, Status


def check(job):
    ds, name, model, rnd = job
    case = next(c for c in load_dataset(ROOT / "datasets" / ds) if c.name == name)
    spec = analyze(case.doc, RoundCache(model, rnd)).spec
    gold, out = set(case.conflicts), []
    docs = lambda sets: {_doc_ids(case, s) for s in sets}
    enum = docs(minimal_conflicts(spec, 4))
    for h in spec.assumptions:
        if h.source != "inferred" or h.expr is None or not gold - enum:
            continue
        trial = spec.model_copy(update={"assumptions": [
            x.model_copy(update={"confirmed": True}) if x.id == h.id else x for x in spec.assumptions]})
        if Checker(trial).check_background().status != Status.CONSISTENT:
            continue
        pred = docs(minimal_conflicts(trial, 5))
        if (pred - enum) & gold:
            out.append(f"  确认 {h.id}（{h.text[:40]}…），上限 5：找回 {[sorted(g) for g in (pred - enum) & gold]}，"
                       f"新误报 {[sorted(p) for p in case.scored(pred - enum) - gold]}")
    for cap in (10, 1000):
        rep = Checker(spec).run("cegis", max_conflicts=cap)
        found = docs(cs.ids for c in rep.conflicts for cs in c.sets)
        out.append(f"  场景搜索上限 {cap}：{len(rep.conflicts)} 个场景，结束于 {rep.final.status.value}，"
                   f"穷举有而它没有的真值 {[sorted(g) for g in (enum & gold) - found]}，备注 {rep.notes}")
    return f"第 {rnd} 轮 {model} {name}\n" + "\n".join(out)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    jobs = [(ds, n, m, r) for ds, n in (("v1", "elevator"), ("v1", "vehicle"), ("v2", "infusion"), ("v2", "train_door"), ("pure", "ertms"))
            for m in ("deepseek-flash", "deepseek-flash+thinking") for r in (1, 2, 3)]
    with ProcessPoolExecutor(max_workers=8) as ex:
        for s in ex.map(check, jobs):
            print(s, flush=True)
