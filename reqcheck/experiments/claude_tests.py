"""提前导出测试用例请求（与形式化并行作答）。用法：python experiments/claude_tests.py ROUND WORKDIR N [数据集]  → 分成 N 份"""

import sys
from pathlib import Path

from claude_round import ROOT, dump
from reqcheck.evaluation import load_dataset
from reqcheck.extract import apply_merges, extract_terms, review_terms
from reqcheck.llm import PendingLLM, QueueClient
from reqcheck.split import split_document
from reqcheck.verify import generate_tests

rnd, work, n = int(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
q = QueueClient(ROOT / ".cache" / f"llm-claude-r{rnd}", f"claude-opus-5-5-session-r{rnd}")
for ds in (sys.argv[4] if len(sys.argv) > 4 else "v1,v2,pure").split(","):
    for case in load_dataset(ROOT / "datasets" / ds):
        items = split_document(case.doc)
        t = extract_terms(q, items)
        t = apply_merges(t, review_terms(q, t, items))
        for it in items:
            if t.kind_of(it.id) == "requirement":
                try:
                    generate_tests(q, t.variables, it, t.variables_json())
                except PendingLLM:
                    pass
reqs = sorted((r for r in q.pending() if r["tag"].startswith("tests")), key=lambda r: r["system"])
size = -(-len(reqs) // n)
for k in range(n):
    (work / f"T{k + 1}").mkdir(parents=True, exist_ok=True)
    dump(reqs[k * size:(k + 1) * size], work / f"T{k + 1}" / "tests.md")
print(len(reqs), "个测试用例请求，分成", n, "份")
