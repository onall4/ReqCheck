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
