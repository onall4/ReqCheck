"""RQ2 变异实验：M4 的自动核对能发现多少翻译错误，漏掉的错误又有多少会改变冲突检测结果。

做法：取流水线的译文中与标准模型逻辑等价的需求，逐一注入一处错误（变异），
用 Z3 剔除语义没有变化的变异，再分别用静态校验和缓存中的独立测试用例检查。
测试用例由 LLM 只看原文生成，没有见过译文，也没有见过变异。不调用 LLM，全部回答来自缓存。

运行：PYTHONPATH=src python experiments/rq2_mutation.py
"""

import copy
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import z3

from reqcheck.check import check_spec
from reqcheck.compile import Compiled, conj
from reqcheck.evaluation import load_dataset, translation_accuracy
from reqcheck.groundtruth import minimal_conflicts
from reqcheck.llm import PendingLLM, QueueClient, cache_key
from reqcheck.model import Requirement, Spec
from reqcheck.pipeline import analyze
from reqcheck.verify import TestSuite, run_tests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rq2-mutation"
CMP = ("<", "<=", "==", "!=", ">=", ">")
LABEL = {
    "boundary": "边界写错（> 与 ≥）", "direction": "比较方向写反", "threshold": "阈值写错（±10%）",
    "negate_atom": "条件中多 / 漏一个否定", "drop_operand": "漏掉并列条件中的一项", "and_or": "“且”“或”混淆",
    "drop_condition": "漏掉整个触发条件", "modality": "必须 / 不得写反", "enum_value": "枚举值写错",
    "wrong_var": "用错变量（同类型）", "implies_swap": "蕴含方向写反",
}


class ReadOnlyCache(QueueClient):
    """只读缓存：缺回答时报错，不往待回答队列里写东西。"""

    def complete(self, *, system, user, schema=None, tag="", sample=0):
        p = self.dir / f"{cache_key(self.model_id, system, user, schema, sample)}.json"
        if not p.exists():
            raise PendingLLM([tag])
        return json.loads(p.read_text(encoding="utf-8"))["text"]


def nodes(e, path=()):
    """遍历表达式字典，给出（路径，节点）。"""
    yield path, e
    for k in ("arg", "lhs", "rhs"):
        if isinstance(e.get(k), dict):
            yield from nodes(e[k], path + (k,))
    for i, a in enumerate(e.get("args") or []):
        yield from nodes(a, path + ("args", i))


def put(root, path, new):
    if not path:
        return new
    root = copy.deepcopy(root)
    cur = root
    for k in path[:-1]:
        cur = cur[k]
    cur[path[-1]] = new
    return root


def mutate_expr(e, vm, in_condition):
    """对一个表达式的每个位置应用变异算子，给出（算子，变异后的表达式）。"""
    for path, n in nodes(e):
        op = n["op"]
        parent_op = None
        if path:
            cur = e
            for k in path[:-1]:
                cur = cur[k]
            parent_op = cur.get("op") if isinstance(cur, dict) else None
        if op in CMP:
            for kind, table in (("boundary", {"<": "<=", "<=": "<", ">": ">=", ">=": ">"}),
                                ("direction", {"<": ">", "<=": ">=", ">": "<", ">=": "<="})):
                if op in table:
                    yield kind, put(e, path, {**n, "op": table[op]})
            for side, other in (("lhs", "rhs"), ("rhs", "lhs")):
                c, o = n[side], n[other]
                if c.get("op") != "const":
                    continue
                val = c["value"]
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    d = max(1, round(abs(val) * 0.1))
                    for nv in (val + d, val - d):
                        yield "threshold", put(e, path, {**n, side: {**c, "value": nv}})
                if isinstance(val, str) and o.get("op") == "var":
                    for nv in vm[o["name"]].enum_values or []:
                        if nv != val:
                            yield "enum_value", put(e, path, {**n, side: {**c, "value": nv}})
        # 只在原子条件（布尔变量、比较）上加 / 去否定
        is_atom = op in CMP or (op == "var" and vm[n["name"]].type == "bool" and parent_op not in CMP)
        if in_condition and is_atom:
            if parent_op == "not":
                yield "negate_atom", put(e, path[:-1], n)
            else:
                yield "negate_atom", put(e, path, {"op": "not", "arg": n})
        if op in ("and", "or"):
            yield "and_or", put(e, path, {**n, "op": "or" if op == "and" else "and"})
            if len(n["args"]) > 1:
                for i in range(len(n["args"])):
                    yield "drop_operand", put(e, path, {**n, "args": n["args"][:i] + n["args"][i + 1:]})
        if op == "implies":
            yield "implies_swap", put(e, path, {**n, "lhs": n["rhs"], "rhs": n["lhs"]})
        if op == "var":
            v = vm[n["name"]]
            for w in vm.values():
                if w.name != v.name and (w.kind, w.type, w.enum_values) == (v.kind, v.type, v.enum_values):
                    yield "wrong_var", put(e, path, {**n, "name": w.name})


def mutants(r: Requirement, spec: Spec):
    vm = spec.var_map()
    d = r.model_dump()
    out = [("modality", {**d, "modality": "shall" if r.modality == "shall_not" else "shall_not"})]
    if d["condition"]:
        out.append(("drop_condition", {**d, "condition": None, "pattern": "universal"}))
        out += [(k, {**d, "condition": e}) for k, e in mutate_expr(d["condition"], vm, True)]
    out += [(k, {**d, "response": e}) for k, e in mutate_expr(d["response"], vm, False)]
    seen = set()
    for k, m in out:
        key = json.dumps([m["condition"], m["response"], m["modality"]], sort_keys=True)
        if key not in seen:
            seen.add(key)
            yield k, m


def with_req(spec: Spec, r: Requirement) -> Spec:
    return spec.model_copy(update={"requirements": [r if x.id == r.id else x for x in spec.requirements]})


def evaluate(job):
    """检查一个变异（在子进程中运行）。语义没变时返回 None。"""
    ds, case, rid, kind, spec_json, mutant, cases, base_conf = job
    spec = Spec.model_validate_json(spec_json)
    orig = next(r for r in spec.requirements if r.id == rid)
    m = Requirement.model_validate(mutant)
    ms = with_req(spec, m)
    rec = {"dataset": ds, "case": case, "req": rid, "kind": kind, "condition": mutant["condition"],
           "response": mutant["response"], "modality": mutant["modality"]}
    if [i for i in check_spec(ms) if i.target == rid]:
        return {**rec, "static": True, "tests": False, "n_bad": 0, "harmful": None}
    c = Compiled(spec)
    s = z3.Solver()
    s.set("timeout", 10_000)
    s.add(conj(c.env_constraints() + c.output_ranges(c.y)), c.requirement(orig, c.y) != c.requirement(m, c.y))
    res = s.check()
    if res == z3.unsat:
        return None
    if res == z3.unknown:
        raise RuntimeError(f"{case} {rid} {kind}：等价性未能判定")
    results = run_tests(ms, m, TestSuite.model_validate({"cases": cases}))
    bad = [t.case.description for t in results if not t.ok]
    contra = [t for t in results if not t.ok and t.actual in ("satisfies", "violates")]
    conf = sorted(sorted(x) for x in minimal_conflicts(ms))
    return {**rec, "static": False, "tests": bool(bad), "n_bad": len(bad), "contradicted": bool(contra),
            "harmful": conf != base_conf}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    # 默认用第 1 轮 Claude 的旧测试用例；--round N 用第 N 轮（新出题提示词）
    global OUT
    samples = 3
    if "--round" in sys.argv:
        rnd, samples = sys.argv[sys.argv.index("--round") + 1], 1
        client = ReadOnlyCache(ROOT / ".cache" / f"llm-claude-r{rnd}", f"claude-opus-5-5-session-r{rnd}")
        OUT = ROOT / "results" / f"rq2-mutation-r{rnd}"
    else:
        import legacy_rules  # noqa: F401
        client = ReadOnlyCache(ROOT / ".cache" / "llm")
    jobs, n_req, n_tests, false_alarm = [], Counter(), Counter(), []
    for ds in ("v1", "v2", "pure"):
        for case in load_dataset(ROOT / "datasets" / ds):
            a = analyze(case.doc, client, samples=samples, term_repair=False)
            good = set(translation_accuracy(case, a)["equivalent"])
            conf = sorted(sorted(x) for x in minimal_conflicts(a.spec))
            for r in a.spec.formalized():
                if r.id not in good:
                    continue
                tests = a.checks[r.id].tests
                n_req[ds] += 1
                n_tests[ds] += len(tests)
                false_alarm += [(case.name, r.id, t.case.description) for t in tests if not t.ok]
                for kind, m in mutants(r, a.spec):
                    jobs.append((ds, case.name, r.id, kind, a.spec.model_dump_json(), m,
                                 [t.case.model_dump() for t in tests], conf))
    with ProcessPoolExecutor(max_workers=8) as ex:
        raw = list(ex.map(evaluate, jobs, chunksize=4))
    recs = [r for r in raw if r]

    def row(name, rs):
        n = len(rs)
        det = sum(r["static"] or r["tests"] for r in rs)
        harm = [r for r in rs if r["harmful"]]
        hd = sum(r["tests"] for r in harm)
        pc = lambda a, b: f"{a}/{b}（{a / b:.0%}）" if b else "—"
        return f"| {name} | {n} | {sum(r['static'] for r in rs)} | {pc(det, n)} | {pc(sum(bool(r.get('contradicted')) for r in rs), n)} | {pc(hd, len(harm))} |"

    head = ["| | 有效变异 | 静态校验发现 | 自动核对发现（静态 + 用例） | 其中用例明确判反 | 其中会改变冲突结果的：发现 |", "| --- | --- | --- | --- | --- | --- |"]
    by = defaultdict(list)
    for r in recs:
        by[r["kind"]].append(r)
    lines = ["# RQ2 变异实验：自动核对能发现多少翻译错误", "",
             f"- 被变异的需求：{sum(n_req.values())} 条（{dict(n_req)}），均与标准模型等价；测试用例 {sum(n_tests.values())} 个",
             f"- 生成变异 {len(jobs)} 个，剔除语义不变的 {len(jobs) - len(recs)} 个，有效 {len(recs)} 个",
             f"- 未变异时的误报：{len(false_alarm)} 个用例", "", "## 按错误类型", "", *head]
    lines += [row(LABEL[k], by[k]) for k in LABEL if by[k]] + [row("**合计**", recs),
                                                               row("合计（不含用错变量）", [r for r in recs if r["kind"] != "wrong_var"])]
    lines += ["", "## 按数据集", "", *head] + [row(ds, [r for r in recs if r["dataset"] == ds]) for ds in n_req]
    # 一条需求的变异多，合计会偏向结构复杂的需求，所以另给按需求平均的检出率
    per = defaultdict(list)
    for r in recs:
        per[(r["case"], r["req"])].append(r["static"] or r["tests"])
    lines += ["", f"按需求平均的检出率：{sum(sum(v) / len(v) for v in per.values()) / len(per):.1%}"]
    missed = [r for r in recs if not r["static"] and not r["tests"]]
    lines += ["", f"## 漏掉的变异（{len(missed)} 个，其中 {sum(bool(r['harmful']) for r in missed)} 个会改变冲突结果）", ""]
    lines += [f"- {r['case']} {r['req']}：{LABEL[r['kind']]}{'（改变冲突结果）' if r['harmful'] else ''}；条件 {json.dumps(r['condition'], ensure_ascii=False)}，响应 {json.dumps(r['response'], ensure_ascii=False)}" for r in missed]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "results.json").write_text(json.dumps(recs, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
