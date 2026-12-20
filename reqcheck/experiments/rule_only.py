"""新旧形式化规则对照：PURE 新文档上的“限制 / 能力”句（datasets/rule_only）。

同一轮中新旧规则共用同一份术语表（术语提示词不含形式化规则），只有形式化这一步不同。
"""

import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from deepseek_run import client
from reqcheck import prompts
from reqcheck.pipeline import analyze

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "rule_only"
NEW = prompts.FORMAL_RULES


def job(args):
    doc, thinking, rnd = args
    import legacy_rules

    labels = json.loads((DATA / doc / "labels.json").read_text(encoding="utf-8"))
    out = []
    for rules, text in (("旧", legacy_rules.FORMAL_RULES), ("新", NEW)):
        prompts.FORMAL_RULES = text
        a = analyze((DATA / doc / "doc.md").read_text(encoding="utf-8"), client(thinking, rnd), samples=1, tests=False)
        req = {r.id: r for r in a.spec.requirements}
        for it in a.items:
            r = req.get(it.id)
            out.append({"doc": doc, "id": it.id, "label": labels[it.id], "text": it.text, "mode": "思考" if thinking else "非思考",
                        "round": rnd, "rules": rules, "status": r.status if r else f"分类为 {a.terms.kind_of(it.id)}",
                        "paraphrase": a.checks[it.id].paraphrase if r else "", "modality": r.modality if r else "",
                        "issues": r.issues if r else []})
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    jobs = [(d, t, r) for d in ("eirene", "microcare", "cctns") for t in (False, True) for r in (1, 2, 3)]
    with ProcessPoolExecutor(max_workers=8) as ex:
        recs = [x for rs in ex.map(job, jobs) for x in rs]
    out = ROOT / "results" / "rule-only"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(recs, ensure_ascii=False, indent=1), encoding="utf-8")
    c = defaultdict(lambda: defaultdict(int))
    for x in recs:
        c[(x["label"], x["mode"], x["rules"])][x["status"]] += 1
    for k, v in sorted(c.items()):
        print(k, dict(v))


if __name__ == "__main__":
    main()
