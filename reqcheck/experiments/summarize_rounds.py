"""汇总 results/rounds/ 中各轮结果：严格 / 宽松 F1 的均值与范围、长推理链召回。"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

from reqcheck.evaluation import SYSTEMS, LenientScore, Score, load_dataset, score, score_lenient

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / (sys.argv[1] if len(sys.argv) > 1 else "rounds")
sys.stdout.reconfigure(encoding="utf-8")
runs = defaultdict(dict)  # (数据集, 模式) → 轮次 → results
for p in sorted(BASE.glob("*-r*/results.json")):
    ds, think, r = re.fullmatch(r"(\w+)-deepseek-flash(-thinking)?-r(\d+)", p.parent.name).groups()
    runs[(ds, "思考" if think else "非思考")][int(r)] = json.loads(p.read_text(encoding="utf-8"))
lines = ["# DeepSeek 多轮结果", "", "F1 为均值（最小–最大），TP/FP/FN 按轮次列出。"]
for (ds, mode), rs in sorted(runs.items()):
    cases = {c.name: c for c in load_dataset(ROOT / "datasets" / ds)}
    lines += ["", f"## {ds}，{mode}模式（{len(rs)} 轮）", "", "| 系统 | 严格 F1 | 宽松 F1 | TP/FP/FN | 长推理链 |", "| --- | --- | --- | --- | --- |"]
    for s in SYSTEMS:
        f, fl, t, chain = [], [], [], []
        for r in sorted(rs):
            rows = [x for x in rs[r] if x["system"] == s]
            if len(rows) != len(cases):
                continue
            a, b, hit, tot = Score(0, 0, 0), LenientScore(0, 0, 0, 0), 0, 0
            for x in rows:
                c = cases[x["case"]]
                pred = {frozenset(i) for i in x["predicted"]}
                a += score(c.scored(pred), set(c.conflicts))
                b += score_lenient(c.scored(pred), set(c.conflicts))
                for g, ty in c.types.items():
                    if "long-chain" in ty:
                        tot, hit = tot + 1, hit + (g in pred)
            f.append(a.f1); fl.append(b.f1); t.append(f"{a.tp}/{a.fp}/{a.fn}"); chain.append(f"{hit}/{tot}" if tot else "—")
        if f:
            rng = lambda v: f"{mean(v):.2f}（{min(v):.2f}–{max(v):.2f}）"
            lines.append(f"| {SYSTEMS[s]} | {rng(f)} | {rng(fl)} | {'，'.join(t)} | {'，'.join(chain) if chain[0] != '—' else '—'} |")
(BASE / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
