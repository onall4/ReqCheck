import json

from reqcheck.check import check_spec
from reqcheck.model import Assumption, Requirement, Spec, cmp, const, var
from reqcheck.render import paraphrase


def test_examples_pass_static_check(car, car_ext):
    assert check_spec(car) == []
    assert check_spec(car_ext) == []


def test_json_schema_exports():
    schema = Spec.model_json_schema()
    json.dumps(schema)  # 可序列化
    assert "Requirement" in schema["$defs"]


def test_paraphrase(car):
    r1 = car.item("R1")
    assert paraphrase(r1, car) == "当 车速(speed) > 120 时，系统必须使「超速报警(overspeed_alarm)为真」成立。"
    r2 = car.item("R2")
    assert paraphrase(r2, car) == "当 提示功能开启(alert_enabled)为假 时，系统不得使「声光提示(sound_light)为真」成立。"


def _with(spec: Spec, **kw) -> Spec:
    return spec.model_copy(update=kw)


def test_condition_must_use_inputs(car):
    bad = Requirement(id="R9", text="报警时必须亮灯", pattern="conditional",
                      condition=var("overspeed_alarm"), modality="shall", response=var("sound_light"))
    issues = check_spec(_with(car, requirements=[*car.requirements, bad]))
    assert any(i.target == "R9" and "触发条件只能引用输入" in i.message for i in issues)


def test_type_errors(car):
    bad = Requirement(id="R9", text="x", pattern="conditional",
                      condition=cmp(">", var("alert_enabled"), const(3)), modality="shall",
                      response=var("ghost"))
    msgs = [i.message for i in check_spec(_with(car, requirements=[bad]))]
    assert any("触发条件类型错误" in m for m in msgs)
    assert any("未定义的变量 ghost" in m for m in msgs)


def test_enum_value_checked(car_ext):
    bad = Requirement(id="R9", text="x", pattern="universal", modality="shall",
                      response=cmp("==", var("dashboard"), const("blinking")))
    issues = check_spec(_with(car_ext, requirements=[bad]))
    assert any("blinking" in i.message for i in issues)


def test_assumption_scope_checked(car):
    bad = Assumption(id="A9", scope="output", text="x", expr=cmp(">", var("speed"), const(0)))
    issues = check_spec(_with(car, assumptions=[bad]))
    assert any(i.target == "A9" for i in issues)


def test_first_version_output_types(car):
    vs = [*car.variables]
    vs.append(vs[0].model_copy(update={"name": "volume", "kind": "output", "synonyms": []}))
    issues = check_spec(_with(car, variables=vs))
    assert any(i.target == "volume" for i in issues)
    assert not any(i.target == "volume" for i in check_spec(_with(car, variables=vs), first_version=False))


def test_boundary_notes(car):
    from reqcheck.model import not_
    from reqcheck.render import boundary_notes

    r1 = car.item("R1")
    assert boundary_notes(r1, car) == ["车速(speed) 恰好为 120 km/h 时，「车速(speed) > 120」不成立（不含边界）"]
    ge = r1.model_copy(update={"condition": cmp(">=", var("speed"), const(120))})
    assert "成立（含边界）" in boundary_notes(ge, car)[0]
    mirrored = r1.model_copy(update={"condition": cmp(">", const(120), var("speed"))})  # 120 > speed
    assert "「车速(speed) < 120」不成立" in boundary_notes(mirrored, car)[0]
    negated = r1.model_copy(update={"condition": not_(cmp(">", var("speed"), const(120)))})  # 否定后含边界
    assert "「车速(speed) ≤ 120」成立" in boundary_notes(negated, car)[0]
    assert boundary_notes(car.item("R2"), car) == []


def test_render_survives_module_reload(car):
    """热重载后 session 中是旧类的实例：复述按 op 分派仍然正确；未知节点报错而不是无限递归。"""
    from types import SimpleNamespace as NS

    import pytest

    from reqcheck.render import render_bool

    stale = NS(op=">", lhs=NS(op="var", name="speed"), rhs=NS(op="const", value=120))
    assert render_bool(stale, car) == "车速(speed) > 120"
    with pytest.raises(ValueError):
        render_bool(NS(op="???"), car)


def test_scope_derived_from_variables(car):
    """只涉及输入的假设被 LLM 标为 mixed 时，改为 env；真正同时涉及两者的保持 mixed。"""
    from reqcheck.extract import with_actual_scope
    from reqcheck.model import implies

    a = Assumption(id="A9", scope="mixed", text="x", expr=cmp("<", var("speed"), const(250)))
    assert with_actual_scope(car.variables, a).scope == "env"
    b = a.model_copy(update={"expr": implies(cmp(">", var("speed"), const(250)), var("sound_light"))})
    assert with_actual_scope(car.variables, b).scope == "mixed"


def test_shall_not_implication_rejected(car):
    """“A 时不得 B”写成 shall_not(A → B) 会强制 A 成立，必须退回重写。"""
    from reqcheck.model import implies, not_

    r = car.requirements[0].model_copy(update={"pattern": "universal", "condition": None, "modality": "shall_not",
                                               "response": implies(var("overspeed_alarm"), var("sound_light"))})
    assert any("蕴含式" in str(i) for i in check_spec(car.model_copy(update={"requirements": [r]})))
    ok = r.model_copy(update={"modality": "shall",
                              "response": implies(var("overspeed_alarm"), not_(var("sound_light")))})
    assert not check_spec(car.model_copy(update={"requirements": [ok]}))


def _equivalent(spec, a, b):
    import z3
    from reqcheck.compile import Compiled

    c = Compiled(spec)
    s = z3.Solver()
    s.add(c.requirement(a, c.y) != c.requirement(b, c.y))
    return s.check() == z3.unsat


def test_rewritten_to_allowed_form(car):
    """条件里写了输出、要求里写了输入时，等价改写为合格形式；合格的和无法改写的保持原样。"""
    from reqcheck.extract import with_allowed_form
    from reqcheck.model import Requirement, and_, implies, not_

    def req(cond, modality, resp):
        return Requirement(id="R9", text="x", pattern="conditional" if cond else "universal", condition=cond,
                           modality=modality, response=resp)

    fast, alarm, light = cmp(">", var("speed"), const(120)), var("overspeed_alarm"), var("sound_light")
    for r in (req(alarm, "shall_not", light), req(and_(fast, alarm), "shall", light), req(None, "shall", implies(fast, alarm)),
              req(None, "shall_not", and_(fast, alarm)), req(alarm, "shall", fast)):
        new = with_allowed_form(car.variables, r)
        assert check_spec(car.model_copy(update={"requirements": [r]}))
        assert not check_spec(car.model_copy(update={"requirements": [new]}))
        assert _equivalent(car, r, new)
    ok = car.requirements[0]
    assert with_allowed_form(car.variables, ok) is ok
    only_input = req(fast, "shall", var("alert_enabled"))  # 只约束输入，无法改写
    assert with_allowed_form(car.variables, only_input) is only_input
    same = req(light, "shall_not", light)  # 前提与结论是同一个输出，多半选错了变量，仍应退回
    assert with_allowed_form(car.variables, same) is same


def test_nary_accepts_lhs_rhs():
    from reqcheck.model import And

    e = And.model_validate({"op": "and", "lhs": {"op": "var", "name": "a"}, "rhs": {"op": "var", "name": "b"}})
    assert [x.name for x in e.args] == ["a", "b"]


def test_isolated_requirement_reported(car):
    """约束的输出没有被其他条目提到的需求不可能参与冲突，要提示用户，并列出可能补上联系的假设。"""
    from reqcheck.model import Requirement, Variable, implies, not_
    from reqcheck.report import isolated_requirements

    assert isolated_requirements(car) == []
    ignored = Variable(name="command_ignored", kind="output", type="bool", synonyms=["忽略指令"])
    r = Requirement(id="R9", text="越过位置后应忽略指令", pattern="universal", modality="shall", response=var("command_ignored"))
    link = Assumption(id="H9", scope="output", text="忽略指令时不报警", source="inferred",
                      expr=implies(var("command_ignored"), not_(var("overspeed_alarm"))))
    spec = car.model_copy(update={"variables": [*car.variables, ignored], "requirements": [*car.requirements, r],
                                  "assumptions": [*car.assumptions, link]})
    assert [(q.id, [a.id for a in rel]) for q, rel in isolated_requirements(spec)] == [("R9", ["H9"])]
    confirmed = spec.model_copy(update={"assumptions": [*car.assumptions, link.model_copy(update={"confirmed": True})]})
    assert isolated_requirements(confirmed) == []
