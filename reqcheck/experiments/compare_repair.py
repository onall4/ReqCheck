"""有无术语表修补的对比（ReqCheck + 穷举，三轮）：总分、逐文档变化与修补内容。"""

import json
import sys
from pathlib import Path
from statistics import mean

from reqcheck.evaluation import Score, load_dataset, score

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8")
table, detail = [], []
for ds in ("v1", "v2", "pure"):
    cases = {c.name: c for c in load_dataset(ROOT / "datasets" / ds)}
    for t in ("", "-thinking"):
        cells, res = [], {}
        for d in ("rounds", "rounds-final", "rounds-repair"):
            f, tx = [], []
            for r in (1, 2, 3):
                tot = Score(0, 0, 0)
                for x in json.loads((ROOT / "results" / d / f"{ds}-deepseek-flash{t}-r{r}" / "results.json").read_text(encoding="utf-8")):
                    if x["system"] == "reqcheck":
                        res[(d, r, x["case"], "notes")] = x["extra"]["notes"]
                    if x["system"] == "reqcheck-enum":
                        c = cases[x["case"]]
                        p = c.scored({frozenset(i) for i in x["predicted"]})
                        res[(d, r, x["case"])] = p
                        tot += score(p, set(c.conflicts))
                f.append(tot.f1), tx.append(f"{tot.tp}/{tot.fp}/{tot.fn}")
            cells.append(f"{mean(f):.2f}（{'，'.join(tx)}）")
        table.append(f"| {ds} | {'思考' if t else '非思考'} | " + " | ".join(cells) + " |")
        for r in (1, 2, 3):
            for c, case in cases.items():
                a, b, g = res[("rounds-final", r, c)], res[("rounds-repair", r, c)], set(case.conflicts)
                show = lambda s: [("✓" if x in g else "✗") + ",".join(sorted(x)) for x in sorted(s, key=sorted)]
                notes = [n for n in res[("rounds-repair", r, c, "notes")] if "修补" in n]
                if a != b or notes:
                    detail.append(f"- {c} {'思考' if t else '非思考'} r{r}：新增 {show(b - a)}；消失 {show(a - b)}\n" + "\n".join(f"  - {n[:420]}" for n in notes))
print("| 数据集 | 模式 | 最初 | 加规则与自动改写 | 再加术语表修补 |\n| --- | --- | --- | --- | --- |")
print("\n".join(table + ["", *detail]))
