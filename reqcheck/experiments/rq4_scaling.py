"""RQ4：冲突检测（不含 LLM）的耗时如何随需求规模增长，“未能判定”的比例是多少。

三类输入：
  gold    7 份数据集文档的标准需求模型
  modular 把 v1、v2 的 5 份标准模型复制 k 份拼接（变量改名，互不相关），模拟由多个独立功能组成的大文档
  coupled 随机生成、输入输出高度共享且保证无冲突的需求（同一输出的要求方向相同），必须搜完整个空间，是偏难的情形
每次测量在独立进程中串行进行，超过 LIMIT 秒即终止；某一规模的中位数超时后，该方法不再测更大的规模。
"""

import json
import multiprocessing as mp
import platform
import random
import statistics
import sys
import time
from pathlib import Path

from reqcheck.evaluation import load_dataset
from reqcheck.groundtruth import minimal_conflicts
from reqcheck.model import Requirement, Spec, Variable, and_, cmp, const, var
from reqcheck.solve import Checker

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rq4-scaling"
LIMIT, REPEATS = 60, 3
METHODS = {"cegis": "场景搜索（CEGIS）", "quantifier": "场景搜索（量词）", "enum": "穷举（≤ 4 条）"}


def rename(node, pre):
    if isinstance(node, dict):
        out = {k: rename(v, pre) for k, v in node.items()}
        if node.get("op") == "var":
            out["name"] = pre + node["name"]
        return out
    return [rename(x, pre) for x in node] if isinstance(node, list) else node


def concat(specs):
    merged = {"variables": [], "assumptions": [], "requirements": []}
    for i, s in enumerate(specs):
        d, pre = rename(s.model_dump(), f"m{i}_"), f"m{i}_"
        for v in d["variables"]:
            merged["variables"].append({**v, "name": pre + v["name"], "synonyms": []})
        for k in ("assumptions", "requirements"):
            merged[k] += [{**x, "id": pre + x["id"]} for x in d[k]]
    return Spec.model_validate(merged)


def coupled(n, seed):
    rnd = random.Random(seed)
    m = max(2, n // 5)
    vs = [Variable(name=f"x{i}", kind="input", type="real", range=(0, 100)) for i in range(m)]
    vs += [Variable(name=f"y{i}", kind="output", type="bool") for i in range(m)]
    polarity = [rnd.choice(["shall", "shall_not"]) for _ in range(m)]
    reqs = []
    for k in range(n):
        o = rnd.randrange(m)
        cond = and_(*[cmp(rnd.choice([">", "<"]), var(f"x{i}"), const(rnd.randrange(10, 90))) for i in rnd.sample(range(m), 2)])
        reqs.append(Requirement(id=f"R{k + 1}", text="", pattern="conditional", condition=cond,
                                modality=polarity[o], response=var(f"y{o}")))
    return Spec(variables=vs, requirements=reqs)


def work(spec_json, method, q):
    spec = Spec.model_validate_json(spec_json)
    t = time.perf_counter()
    if method == "enum":
        found, status, it = len(minimal_conflicts(spec)), "ok", None
    else:
        rep = Checker(spec).run(method, max_conflicts=10_000)
        found = len({tuple(s.ids) for c in rep.conflicts for s in c.sets})
        status, it = rep.final.status.value, rep.final.iterations
    q.put({"seconds": time.perf_counter() - t, "found": found, "status": status, "iterations": it})


def measure(spec, method):
    q = mp.Queue()
    p = mp.Process(target=work, args=(spec.model_dump_json(), method, q))
    p.start()
    try:
        r = q.get(timeout=LIMIT + 5)  # 5 秒留给进程启动
    except Exception:
        r = {"seconds": None, "found": None, "status": "timeout" if p.is_alive() else "error", "iterations": None}
        p.kill()
    p.join()
    return r


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    cases = [(f"{ds}/{c.name}", c.gold_spec) for ds in ("v1", "v2", "pure") for c in load_dataset(ROOT / "datasets" / ds)]
    five = [s for n, s in cases if not n.startswith("pure")]
    series = {"gold": [(n, [s] * REPEATS) for n, s in cases],
              "modular": [(f"×{k}", [concat(five * k)] * REPEATS) for k in (1, 2, 4, 8)],
              "coupled": [(str(n), [coupled(n, seed) for seed in range(REPEATS)]) for n in (10, 20, 40, 80, 160, 320)]}
    recs, lines = [], ["# RQ4 冲突检测耗时", "", f"每格为 {REPEATS} 次的中位数，单次上限 {LIMIT} 秒。{platform.processor()}，Python {platform.python_version()}。"]
    for name, rows in series.items():
        lines += ["", f"## {name}", "", "| 输入 | 条目 | 输入 / 输出变量 | " + " | ".join(METHODS.values()) + " |",
                  "| --- | --- | --- |" + " --- |" * len(METHODS)]
        stopped = set()
        for label, specs in rows:
            s0, cells = specs[0], []
            size = len(s0.formalized()) + len(s0.usable_assumptions())
            for m in METHODS:
                if m in stopped:
                    cells.append("未测")
                    continue
                rs = [measure(s, m) for s in specs]
                recs += [{"series": name, "input": label, "items": size, "method": m, "run": i, **r} for i, r in enumerate(rs)]
                med = statistics.median(r["seconds"] if r["seconds"] is not None else float("inf") for r in rs)
                note = "、".join(sorted({r["status"] for r in rs} & {"unknown", "timeout", "error"}))
                if med == float("inf"):
                    cells.append(note)
                    if name != "gold":
                        stopped.add(m)
                else:
                    found = "/".join(str(x) for x in sorted({r["found"] for r in rs if r["found"] is not None}))
                    cells.append(f"{med:.2f}s，{found} 个冲突" + (f"（含 {note}）" if note else ""))
            lines.append(f"| {label} | {size} | {len(s0.inputs())} / {len(s0.outputs())} | " + " | ".join(cells) + " |")
            print(lines[-1], flush=True)
            (OUT / "results.json").write_text(json.dumps(recs, ensure_ascii=False, indent=1), encoding="utf-8")
    n_gold = [r for r in recs if r["series"] == "gold"]
    lines += ["", f"数据集文档上未能判定或超时：{sum(r['status'] in ('unknown', 'timeout', 'error') for r in n_gold)}/{len(n_gold)} 次"]
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(lines[-1])


if __name__ == "__main__":
    main()
