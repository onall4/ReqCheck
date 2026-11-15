import json

import pytest
import z3

from reqcheck.ablation import formalize_without_terms, parse_smt, smt_symbols
from reqcheck.llm import FakeClient
from reqcheck.split import Item


def test_parse_smt_to_ir(car_ext):
    _, decls = smt_symbols(car_ext)
    e = parse_smt("(assert (=> (> speed 120) overspeed_alarm))", car_ext, decls)  # 120 会被包成 ToReal
    assert e.model_dump(exclude_none=True) == {
        "op": "implies", "lhs": {"op": ">", "lhs": {"op": "var", "name": "speed"}, "rhs": {"op": "const", "value": 120}},
        "rhs": {"op": "var", "name": "overspeed_alarm"}}
    e = parse_smt("(assert (distinct dashboard warning))", car_ext, decls)
    assert e.op == "!=" and e.rhs.value == "warning"
    e = parse_smt("(assert (ite alert_enabled sound_light (not sound_light)))", car_ext, decls)
    assert e.op == "and"  # 布尔 ite 展开为两条蕴含
    e = parse_smt("(assert (>= (+ speed (* 2 speed)) 30.5))", car_ext, decls)
    assert e.lhs.op == "+" and e.rhs.value == 30.5


def test_parse_smt_errors(car_ext):
    _, decls = smt_symbols(car_ext)
    with pytest.raises(z3.Z3Exception):
        parse_smt("(assert (> velocity 1))", car_ext, decls)  # 未知符号
    with pytest.raises(z3.Z3Exception):
        parse_smt("(assert (> speed 1)", car_ext, decls)  # 括号不配对
    with pytest.raises(ValueError):
        parse_smt("(check-sat)", car_ext, decls)  # 没有 assert


def test_noterms_merges_by_name_and_renames_clashes():
    def var(name, kind, type_="bool"):
        return {"name": name, "kind": kind, "type": type_, "synonyms": [name]}

    answers = {
        "R1": {"variables": [var("speed", "input", "real"), var("alarm", "output")],
               "requirement": {"pattern": "conditional", "modality": "shall",
                               "condition": {"op": ">", "lhs": {"op": "var", "name": "speed"},
                                             "rhs": {"op": "const", "value": 120}},
                               "response": {"op": "var", "name": "alarm"}}},
        # 同名 alarm 但类别不同：应改名，避免被错误地当成同一个变量
        "R2": {"variables": [var("alarm", "input"), var("buzzer", "output")],
               "requirement": {"pattern": "conditional", "modality": "shall",
                               "condition": {"op": "var", "name": "alarm"},
                               "response": {"op": "var", "name": "buzzer"}}},
    }
    client = FakeClient(lambda tag, s, u, n: json.dumps(answers[tag.rsplit(":", 1)[1]]))
    items = [Item("R1", "a", None, 1), Item("R2", "b", None, 2)]
    res = formalize_without_terms(client, "t", items, {"R1": "requirement", "R2": "requirement"})
    names = sorted(v.name for v in res.spec.variables)
    assert names == ["alarm", "alarm__r2", "buzzer", "speed"]
    assert res.spec.item("R2").condition.name == "alarm__r2"
    assert res.first_try_failures == 0
