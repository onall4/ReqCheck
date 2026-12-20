import json

import pytest

from conftest import EXAMPLES
from fake_llm import fake_client
from reqcheck.explain import apply_fix, explain_conflict, verify_fix
from reqcheck.llm import CachedClient, FakeClient, LLMError, ask_json, extract_json
from reqcheck.pipeline import analyze
from reqcheck.solve import Checker, Status
from reqcheck.split import split_document

DOC = (EXAMPLES / "car.md").read_text(encoding="utf-8")


# ---------------------------------------------------------------- M1


def test_split_car_doc():
    items = split_document(DOC)
    assert [(i.id, i.section) for i in items] == [("R1", "2.1"), ("R2", "2.1"), ("R3", "2.2"), ("R4", "2.3")]
    assert items[0].text == "车速超过 120 km/h 时，系统必须发出超速报警。"
    assert items[0].line == 7


def test_split_variants():
    text = "3.1 告警\n1. 第一条需求\n   续行内容\n2) 第二条\n* **REQ-7**：带编号的需求\n- 无编号条目\n- R1：a\n- R1：b"
    items = split_document(text)
    assert [i.id for i in items] == ["I1", "I2", "REQ-7", "I3", "R1", "R1_2"]
    assert items[0].text == "第一条需求续行内容"
    assert all(i.section == "3.1" for i in items)


def test_split_plain_prose():
    items = split_document("系统必须报警。系统不得鸣笛；车速有上限")
    assert [i.text for i in items] == ["系统必须报警。", "系统不得鸣笛；", "车速有上限"]


# ---------------------------------------------------------------- LLM 辅助


def test_extract_json_handles_fences():
    assert json.loads(extract_json('说明\n```json\n{"a": 1}\n```')) == {"a": 1}
    with pytest.raises(ValueError):
        extract_json("没有 JSON")


def test_ask_json_gives_up_after_retries():
    from reqcheck.extract import AssumptionDraft

    client = FakeClient(lambda *a: "not json")
    with pytest.raises(LLMError):
        ask_json(client, system="s", user="u", model=AssumptionDraft, tag="x", max_attempts=2)
    assert len(client.calls) == 2
    assert "上一次的输出存在以下问题" in client.calls[1]["user"]


def test_cached_client(tmp_path):
    inner = fake_client()
    cached = CachedClient(inner, tmp_path)
    a = cached.complete(system="s", user="u", tag="terms")
    b = cached.complete(system="s", user="u", tag="terms")
    c = cached.complete(system="s", user="u", tag="terms", sample=1)
    assert a == b == c and len(inner.calls) == 2  # 第二次命中缓存；不同 sample 视为不同请求
    record = json.loads(next(tmp_path.iterdir()).read_text(encoding="utf-8"))
    assert record["system"] == "s" and record["user"] == "u"


# ---------------------------------------------------------------- 流水线


@pytest.fixture(scope="module")
def analysis():
    return analyze(DOC, fake_client(), samples=3)


def test_items_classified(analysis):
    spec = analysis.spec
    assert [r.id for r in spec.requirements] == ["R1", "R2", "R4"]
    r3 = spec.item("R3")
    assert r3 in spec.assumptions and r3.source == "document" and r3.usable
    h1 = spec.item("H1")
    assert h1.source == "inferred" and not h1.usable  # 推测假设默认不使用


def test_static_feedback_loop(analysis):
    r2 = analysis.spec.item("R2")
    assert r2.status == "formalized" and r2.condition.op == "not"  # 第一次输出被拦下后重新生成


def test_unclear_requirement_excluded(analysis):
    r4 = analysis.spec.item("R4")
    assert r4.status == "needs_clarification" and r4.issues


def test_independent_tests(analysis):
    assert all(t.ok for t in analysis.checks["R1"].tests)
    assert all(t.ok for t in analysis.checks["R2"].tests)


def test_sample_disagreement_flagged(analysis):
    chk = analysis.checks["R1"]
    assert len(chk.disagreements) == 2  # 第 3 次采样把 > 译成了 >=
    assert all(d.witness["speed"] == 120 for d in chk.disagreements)
    assert any("不等价" in f for f in chk.flags)
    assert analysis.checks["R2"].flags == []


def test_conflict_detected_from_document(analysis):
    report = Checker(analysis.spec).run()
    assert len(report.conflicts) == 1
    assert sorted(report.conflicts[0].sets[0].ids) == ["R1", "R2", "R3"]


def test_save(analysis, tmp_path):
    analysis.save(tmp_path)
    from reqcheck.model import Spec

    spec = Spec.model_validate_json((tmp_path / "spec.json").read_text(encoding="utf-8"))
    assert spec == analysis.spec
    rec = json.loads((tmp_path / "analysis.json").read_text(encoding="utf-8"))
    assert rec["checks"]["R1"]["flags"]


# ---------------------------------------------------------------- M7


def test_fix_generation_and_verification(analysis):
    spec = analysis.spec
    report = Checker(spec).run()
    conflict = report.conflicts[0]
    ex = explain_conflict(fake_client(), spec, conflict.scene, conflict.sets[0])
    assert len(ex.fixes) == 2

    v1 = verify_fix(spec, ex.fixes[0], conflict.scene)
    assert v1.resolves_scene is True and v1.status == Status.NO_CONFLICT and v1.remaining_conflicts == 0
    assert "检查范围" in v1.summary() and "R4" in v1.scope and "H1" in v1.scope

    v2 = verify_fix(spec, ex.fixes[1], conflict.scene)
    assert v2.resolves_scene is True

    new = apply_fix(spec, ex.fixes[0])
    assert new.item("R2").text.startswith("驾驶员关闭提示功能时，除超速报警外")
    assert [r.id for r in apply_fix(spec, ex.fixes[1]).requirements] == ["R2", "R4"]


# ---------------------------------------------------------------- 待回答队列


def test_queue_rounds_match_direct_run(tmp_path, analysis):
    """模拟子会话逐轮作答：每轮收集同一阶段的全部请求，最终结果与直接调用一致。"""
    from fake_llm import handler
    from reqcheck.llm import PendingLLM, QueueClient

    q = QueueClient(tmp_path)
    rounds = []
    for _ in range(10):
        try:
            result = analyze(DOC, q, samples=3)
            break
        except PendingLLM as ex:
            pend = q.pending()
            assert sorted(set(ex.keys)) == sorted(r["key"] for r in pend)
            rounds.append(sorted({r["tag"] for r in pend}))
            for r in pend:
                q.answer(r["key"], handler(r["tag"], r["system"], r["user"], r["sample"]))
    else:
        pytest.fail("10 轮内未完成")
    assert rounds[0] == ["terms"]
    assert rounds[1] == ["glossary-review"]
    assert "formalize:R1" in rounds[2] and "assumption:R3" in rounds[2]  # 同一阶段的请求一起提交
    assert rounds[3] == ["formalize:R2"]  # R2 第一次输出未通过静态校验，带反馈重试
    assert rounds[4] == ["glossary-repair"]  # R4 待澄清，询问是否由术语表缺陷造成
    assert rounds[5] == ["tests:R1", "tests:R2"]
    assert result.spec == analysis.spec
    assert q.pending() == []


def test_solver_unknown_is_reported_as_undetermined(analysis, monkeypatch):
    """求解返回 unknown 时，测试用例与等价性检查都报告“未能判定”，不当作一致或等价。"""
    import z3

    from fake_llm import R1_GE, R1_OK
    from reqcheck.extract import RequirementDraft
    from reqcheck.verify import RequirementCheck, TestSuite, compare_samples, run_tests

    spec = analysis.spec
    r1 = spec.item("R1")
    samples = [RequirementDraft(**d).to_requirement("R1", r1.text, r1.location) for d in (R1_OK, R1_GE)]
    suite = TestSuite.model_validate({"cases": [{"description": "c", "verdict": "satisfies", "assignment": [
        {"name": "speed", "value": 130}, {"name": "overspeed_alarm", "value": True}]}]})

    monkeypatch.setattr(z3.Solver, "check", lambda self, *a: z3.unknown)
    results = run_tests(spec, r1, suite)
    assert [t.actual for t in results] == ["unknown"]
    cmp_ = compare_samples(spec, samples)
    assert cmp_.disagreements == [] and cmp_.undetermined == [(0, 1)]

    chk = RequirementCheck("R1", "", tests=results, undetermined_pairs=cmp_.undetermined)
    assert any("测试用例未能判定" in f for f in chk.flags)
    assert any("等价性未能判定" in f for f in chk.flags)


def test_glossary_review_merges_split_terms():
    """术语复核把指同一事物的变量合并，之后的形式化看到的是合并后的术语表。"""
    import json as _json

    from fake_llm import TERMS, handler as base
    from reqcheck.extract import TermModel, TermReview, apply_merges, review_terms
    from reqcheck.split import split_document

    terms = TermModel.model_validate({**TERMS, "variables": [*TERMS["variables"], {
        "name": "audio_light_cue", "kind": "output", "type": "bool", "synonyms": ["声光信号"]}]})
    review = {"merges": [{"keep": "sound_light", "merge": ["audio_light_cue"], "reason": "同一输出"}]}
    bad = {"merges": [{"keep": "sound_light", "merge": ["speed"], "reason": "x"}]}  # 类别类型不同，应被拦下
    answers = iter([bad, review])
    client = FakeClient(lambda tag, s, u, n: _json.dumps(next(answers)))
    r = review_terms(client, terms, split_document(DOC))
    assert r == TermReview.model_validate(review) and len(client.calls) == 2
    merged = apply_merges(terms, r)
    names = [v.name for v in merged.variables]
    assert "audio_light_cue" not in names
    assert next(v for v in merged.variables if v.name == "sound_light").synonyms == ["声光提示", "声光信号"]


def test_glossary_repair():
    """术语表缺陷（把输出当成输入、缺少变量）在形式化时暴露后，修补一次并重新形式化；改坏了则沿用原表。"""
    import json

    from fake_llm import C, V
    from reqcheck.llm import FakeClient
    from reqcheck.pipeline import analyze

    def run(repair):
        def handler(tag, system, user, sample):
            fixed = '"name": "door_open",\n  "kind": "output"' in system
            if tag == "terms":
                return json.dumps({"variables": [
                    {"name": "overload", "kind": "input", "type": "bool", "synonyms": ["超载"]},
                    {"name": "door_open", "kind": "input", "type": "bool", "synonyms": ["门打开"]},
                    {"name": "running", "kind": "output", "type": "bool", "synonyms": ["运行"]}],
                    "items": [{"id": "R1", "kind": "requirement"}, {"id": "R2", "kind": "requirement"}]})
            if tag == "glossary-review":
                return json.dumps({"merges": []})
            if tag == "glossary-repair":
                assert "R2 待澄清" in user and "R1 待澄清" not in user
                return json.dumps(repair)
            if tag == "formalize:R1":
                return json.dumps({"pattern": "conditional", "condition": V("door_open"), "modality": "shall_not",
                                   "response": V("running")})
            if tag == "formalize:R2" and fixed:
                return json.dumps({"pattern": "conditional", "condition": V("overload"), "modality": "shall",
                                   "response": V("door_open")})
            return json.dumps({"pattern": "universal", "modality": "shall", "status": "needs_clarification",
                               "issues": ["门是输入变量，无法约束"]})
        return analyze("- R1：门打开时不得运行。\n- R2：超载时门必须保持打开。\n", FakeClient(handler), samples=1, tests=False)

    a = run({"set_kind": [{"name": "door_open", "kind": "output"}], "add": [], "reason": "R2 要求系统控制门"})
    assert [r.id for r in a.spec.formalized()] == ["R1", "R2"]
    assert a.spec.item("R1").condition is None  # 门成为输出后，R1 自动改写为输出之间的约束
    assert any("door_open 改为 output" in n for n in a.notes)
    same = run({"set_kind": [], "add": []})
    assert same.spec.var_map()["door_open"].kind == "input" and not same.notes
    worse = run({"set_kind": [{"name": "running", "kind": "input"}], "add": []})
    assert worse.spec.var_map()["running"].kind == "output" and "未采用" in worse.notes[0]


def test_linked_pairs():
    """把一个变量拆成两个、又没有已确认的联系时，原来相连的条目会断开；_linked_pairs 能看出来。"""
    from reqcheck.model import Assumption, Requirement, implies, var
    from reqcheck.pipeline import _linked_pairs

    def req(i, name):
        return Requirement(id=i, text="", pattern="universal", modality="shall", response=var(name))

    pair = {frozenset({"R1", "R2"})}
    link = Assumption(id="H1", scope="output", text="", source="inferred", expr=implies(var("buzzer"), var("sound")))
    assert _linked_pairs(([req("R1", "sound"), req("R2", "sound")], [])) == pair
    split = [req("R1", "buzzer"), req("R2", "sound")]
    assert _linked_pairs((split, [link])) == set()  # 推测假设未确认，不算联系
    assert pair <= _linked_pairs((split, [link.model_copy(update={"confirmed": True})]))


def test_numeric_output_repair_dropped():
    from reqcheck.extract import KindChange, TermModel, TermRepair, supported_repair
    from reqcheck.model import Variable

    terms = TermModel(items=[], variables=[Variable(name="speed", kind="input", type="real"),
                                           Variable(name="door", kind="input", type="bool")])
    rep = supported_repair(terms, TermRepair(set_kind=[KindChange(name="speed", kind="output"), KindChange(name="door", kind="output")]))
    assert [c.name for c in rep.set_kind] == ["door"]
