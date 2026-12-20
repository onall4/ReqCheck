"""用 Claude 子代理再跑一轮：待回答请求导出到项目目录之外，由没有接触过标准答案的子代理作答。

第 2 轮用旧规则且没有测试用例（见 results/rounds-claude/说明.md）；第 3 轮起用当前规则，并生成测试用例。
术语表、复核和整篇判断的提示词没有变化时，用 --reuse 从上一轮缓存复制回答，只重答受修改影响的环节。
用法：PYTHONPATH=src python experiments/claude_round.py ROUND WORKDIR [--reuse N] [回答.jsonl ...]
      先写回给出的回答，再推进流水线：仍有待回答请求就按类别导出到 WORKDIR，否则计分。
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from reqcheck.evaluation import (DocConflicts, SystemResult, classification_accuracy, load_dataset, predict_enumeration, predict_llm_doc,
                                 predict_scene_search, render_markdown, save_results, translation_accuracy)
from reqcheck.extract import AssumptionDraft, RequirementDraft, TermModel, TermReview
from reqcheck.llm import PendingLLM, QueueClient, cache_key
from reqcheck.pipeline import analyze
from reqcheck.verify import TestSuite

ROOT = Path(__file__).resolve().parents[1]
SCHEMAS = {"terms": TermModel, "glossary-review": TermReview, "assumption": AssumptionDraft, "baseline-doc": DocConflicts,
           "formalize": RequirementDraft, "tests": TestSuite}


def reuse(old, q):
    """复制上一轮的回答：缓存键含完整提示词，所以只有提示词完全相同的请求才会命中。"""
    for f in (ROOT / ".cache" / f"llm-claude-r{old}").glob("*.json"):
        x = json.loads(f.read_text(encoding="utf-8"))
        schema = SCHEMAS.get(x["tag"].split(":")[0])
        if schema is None:
            continue
        key = cache_key(q.model_id, x["system"], x["user"], schema.model_json_schema(), x["sample"])
        (q.dir / f"{key}.json").parent.mkdir(parents=True, exist_ok=True)
        (q.dir / f"{key}.json").write_text(json.dumps({**x, "key": key, "reused_from": old}, ensure_ascii=False, indent=2), encoding="utf-8")


def dump(reqs, path):
    """相同的系统提示只写一次；不写用例名。"""
    systems = {}
    for r in reqs:
        systems.setdefault(r["system"], []).append(r)
    out = []
    for n, (s, rs) in enumerate(systems.items(), 1):
        out += [f"# ===== 系统提示 {n}（适用于下面 {len(rs)} 个请求）=====", s, ""]
        for r in rs:
            out += [f"## ----- 请求 KEY={r['key']}（使用系统提示 {n}）-----", r["user"], ""]
    path.write_text("\n".join(out), encoding="utf-8")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("round", type=int)
    p.add_argument("work", type=Path)
    p.add_argument("answers", nargs="*")
    p.add_argument("--reuse", type=int)
    p.add_argument("--datasets", default="v1,v2,pure")
    args = p.parse_args()
    rnd, work = args.round, args.work
    work.mkdir(parents=True, exist_ok=True)
    q = QueueClient(ROOT / ".cache" / f"llm-claude-r{rnd}", f"claude-opus-5-5-session-r{rnd}")
    if args.reuse:
        reuse(args.reuse, q)
    for f in args.answers:
        ok, bad = 0, []
        for no, line in enumerate(Path(f).read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                try:
                    rec = json.loads(line)
                    q.answer(rec["key"], json.dumps(rec["json"], ensure_ascii=False))
                    ok += 1
                except (ValueError, KeyError) as ex:
                    bad.append(f"{no}: {ex}")
        print(f"{Path(f).name}：写入 {ok}，失败 {bad}")
    done = True
    for ds in args.datasets.split(","):
        cases, results = load_dataset(ROOT / "datasets" / ds), []
        for case in cases:
            try:
                results.append(SystemResult("llm-doc", case.name, predict_llm_doc(case, q)))
            except PendingLLM:
                done = False
            try:
                a = analyze(case.doc, q, samples=1, tests=rnd > 2)
            except PendingLLM:
                done = False
                continue
            extra = {"classification": list(classification_accuracy(case, a)), "translation": translation_accuracy(case, a),
                     "flags": {k: c.flags for k, c in a.checks.items() if c.flags}, "notes": a.notes}
            results.append(SystemResult("reqcheck", case.name, predict_scene_search(case, a.spec), extra=extra))
            results.append(SystemResult("reqcheck-enum", case.name, predict_enumeration(case, a.spec)))
        if done:
            save_results(results, cases, ROOT / "results" / "rounds-claude" / f"{ds}-claude-r{rnd}")
            print(f"\n##### {ds}\n" + render_markdown(cases, results))
    pending = q.pending()
    groups = {}
    for r in pending:
        groups.setdefault({"baseline-doc": "doc", "glossary-review": "review", "glossary-repair": "repair", "tests": "tests"}.get(r["tag"].split(":")[0],
                          "terms" if r["tag"] == "terms" else "formalize"), []).append(r)
    for g, rs in groups.items():
        dump(rs, work / f"{g}.md")
        print(f"待回答 {g}：{len(rs)} 个 → {work / (g + '.md')}（{(work / (g + '.md')).stat().st_size} 字节）")


if __name__ == "__main__":
    main()
