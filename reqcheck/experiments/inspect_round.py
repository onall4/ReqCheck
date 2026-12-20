"""Claude 某一轮的检测结果与问题清单（只读缓存，不需要测试用例）。用法：python experiments/inspect_round.py ROUND"""

import json
import sys

from miss_analysis import ROOT, RoundCache, state
from reqcheck import prompts
from reqcheck.evaluation import load_dataset, predict_enumeration, predict_scene_search, score, translation_accuracy
from reqcheck.pipeline import analyze


class ClaudeCache(RoundCache):
    def __init__(self, rnd):
        self.model_id = f"claude-opus-5-5-session-r{rnd}"
        self.dir = ROOT / ".cache" / f"llm-claude-r{rnd}"


def main():
    rnd = int(sys.argv[1])
    for ds in (sys.argv[2] if len(sys.argv) > 2 else "v1,v2,pure").split(","):
        for case in load_dataset(ROOT / "datasets" / ds):
            a = analyze(case.doc, ClaudeCache(rnd), samples=1, tests=False)
            tr = translation_accuracy(case, a)
            enum, scene, gold = predict_enumeration(case, a.spec), predict_scene_search(case, a.spec), set(case.conflicts)
            s = score(case.scored(enum), gold)
            print(f"\n== {case.name} 穷举 {s.tp}/{s.fp}/{s.fn} 漏 {[sorted(g) for g in gold - enum]} 误 {[sorted(p) for p in case.scored(enum) - gold]}"
                  f"；场景搜索另漏 {[sorted(g) for g in (gold & enum) - scene]}；备注 {a.notes}")
            for it in a.items:
                k = next((k for k in ("different", "status_mismatch", "unaligned") if it.id in tr[k]), None)
                if k or it.id in {i for g in (gold ^ case.scored(enum)) for i in g}:
                    print(f"  {it.id}「{it.text[:160]}」\n      {state(it.id, case, a, tr)[:520]}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    import importlib

    import legacy_rules  # miss_analysis 会换回旧规则，这里恢复当前规则
    importlib.reload(prompts)
    main()
