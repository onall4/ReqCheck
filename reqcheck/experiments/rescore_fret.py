"""按原始文档的 pullup 定义修订标准答案后，对全部方法统一重新计分（运行后修订，不改动任何预测）。"""

import json
import sys
from statistics import mean

import human_review as h
from reqcheck.evaluation import predict_enumeration, score
from reqcheck.model import Spec

sys.stdout.reconfigure(encoding="utf-8")
old = set(h.CASE.conflicts)
new = old | {frozenset(("FSM1", x)) for x in ("FSM3", "FSM7", "FSM8")}
R = h.ROOT / "results"


def stored(path, system):
    for x in json.loads(path.read_text(encoding="utf-8")):
        if x["system"] == system:
            return {frozenset(i) for i in x["predicted"]}


def line(name, preds):
    for tag, g in (("原", old), ("修订", new)):
        s = [score(p, g) for p in preds]
        print(f"{name} [{tag}] 找对 {mean(x.tp for x in s):.1f}/{len(g)} 误报 {mean(x.fp for x in s):.1f} F1 {mean(x.f1 for x in s):.2f} {[(x.tp, x.fp, x.fn) for x in s]}")


rev = lambda k: predict_enumeration(h.CASE, Spec.model_validate_json((R / "rounds-fret" / "review" / f"tool-{k}" / "spec_reviewed.json").read_text(encoding="utf-8")))
line("ReqCheck Claude 核验前", [predict_enumeration(h.CASE, h.analysis("tool-4").spec)])
line("ReqCheck Claude 核验后", [rev(4)])
line("纯 LLM Claude", [stored(R / "rounds-claude" / "fret-claude-r5" / "results.json", "llm-doc")])
line("ReqCheck DeepSeek思考 核验前", [predict_enumeration(h.CASE, h.analysis(f"tool-{k}").spec) for k in (1, 2, 3)])
line("ReqCheck DeepSeek思考 核验后", [rev(k) for k in (1, 2, 3)])
for t in ("", "-thinking"):
    for s in ("reqcheck-enum", "llm-doc", "llm-pair", "ablate-noterms", "ablate-smt", "sat-only"):
        line(f"DeepSeek{t or '-非思考'} {s}", [stored(R / "rounds-fret" / f"fret-deepseek-flash{t}-r{r}" / "results.json", s) for r in (1, 2, 3)])
