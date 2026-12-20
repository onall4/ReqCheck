"""旧数据集回归：新旧形式化规则下 ReqCheck 三轮结果对比（同一轮共用术语表）。"""

import json
import sys
from pathlib import Path
from statistics import mean

from reqcheck.evaluation import Score, load_dataset, score

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8")
print("| 数据集 | 模式 | 系统 | 旧规则 F1（TP/FP/FN） | 新规则 F1（TP/FP/FN） |\n| --- | --- | --- | --- | --- |")
for ds in ("v1", "v2", "pure"):
    cases = {c.name: c for c in load_dataset(ROOT / "datasets" / ds)}
    for t in ("", "-thinking"):
        preds = {}
        for s in ("reqcheck-enum", "reqcheck"):
            cells = []
            for d in ("rounds", "rounds-newrule"):
                f, tx = [], []
                for r in (1, 2, 3):
                    a = Score(0, 0, 0)
                    for x in json.loads((ROOT / "results" / d / f"{ds}-deepseek-flash{t}-r{r}" / "results.json").read_text(encoding="utf-8")):
                        if x["system"] == s:
                            p = {frozenset(i) for i in x["predicted"]}
                            preds[(s, d, r, x["case"])] = p
                            a += score(cases[x["case"]].scored(p), set(cases[x["case"]].conflicts))
                    f.append(a.f1), tx.append(f"{a.tp}/{a.fp}/{a.fn}")
                cells.append(f"{mean(f):.2f}（{'，'.join(tx)}）")
            print(f"| {ds} | {'思考' if t else '非思考'} | {s} | {cells[0]} | {cells[1]} |")
        for r in (1, 2, 3):
            for c in cases:
                o, n = preds[("reqcheck-enum", "rounds", r, c)], preds[("reqcheck-enum", "rounds-newrule", r, c)]
                if o != n:
                    g = set(cases[c].conflicts)
                    show = lambda s: [("✓" if x in g else "争议" if x in cases[c].disputed else "✗") + ",".join(sorted(x)) for x in s]
                    print(f"<!-- {ds}{t} r{r} {c}：新增 {show(n - o)}；消失 {show(o - n)} -->")
