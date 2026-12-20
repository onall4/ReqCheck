"""RQ2 补充：DeepSeek 真实产生的误译，M4 的警告能发现多少（只读缓存，不发请求）。

运行：PYTHONPATH=src python experiments/natural_errors.py [--thinking]
"""

import json
import sys
from collections import Counter
from pathlib import Path

import legacy_rules  # noqa: F401  分析的是旧规则下的缓存
from reqcheck.evaluation import load_dataset, translation_accuracy
from reqcheck.llm import LLMError, cache_key
from reqcheck.pipeline import analyze
from reqcheck.solve import Checker

ROOT = Path(__file__).resolve().parents[1]


class Cache:
    def __init__(self, model_id):
        self.model_id = model_id

    def complete(self, *, system, user, schema=None, tag="", sample=0):
        p = ROOT / ".cache" / "llm-deepseek" / f"{cache_key(self.model_id, system, user, schema, sample)}.json"
        if not p.exists():
            raise LLMError(f"缓存中没有 {tag}（sample={sample}）")
        return json.loads(p.read_text(encoding="utf-8"))["text"]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    model = "deepseek-flash" + ("+thinking" if "--thinking" in sys.argv else "")
    table = Counter()
    for ds in ("v1", "v2", "pure"):
        for case in load_dataset(ROOT / "datasets" / ds):
            a = analyze(case.doc, Cache(model))
            rep = Checker(a.spec).run()
            print(f"\n## {ds}/{case.name}：背景 {rep.background.status.value} {rep.background.detail}；备注 {a.notes}")
            tr = translation_accuracy(case, a)
            kind = {i: k for k in ("equivalent", "different", "unaligned", "status_mismatch") for i in tr[k]}
            for r in a.spec.requirements:
                k, c = kind.get(r.id, "other"), a.checks[r.id]
                sig = "+".join(s for s, on in (("用例", any(not t.ok for t in c.tests)), ("采样", bool(c.disagreements or c.status_mismatch))) if on) or "无警告"
                if r.status == "formalized":
                    table[(k, sig)] += 1
                if k in ("different", "unaligned", "status_mismatch") or sig != "无警告":
                    print(f"- {r.id} [{k}] [{r.status}] [{sig}] {r.text}\n    译文：{c.paraphrase}")
                    for f in c.flags[:3]:
                        print("    ⚠", f[:220])
            for x in a.spec.assumptions:
                print(f"- 假设 {x.id} {x.source} {x.scope}：{x.text[:70]} → {x.expr.model_dump_json() if x.expr else None}"[:420])
    print("\n| 与标准模型比较 | 警告 | 条数 |\n| --- | --- | --- |")
    for (k, s), n in sorted(table.items()):
        print(f"| {k} | {s} | {n} |")


if __name__ == "__main__":
    main()
