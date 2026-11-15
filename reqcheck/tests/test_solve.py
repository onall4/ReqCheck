import pytest
import z3

from reqcheck.compile import Compiled
from reqcheck.model import Assumption, Requirement, Spec, cmp, const, implies, not_, var
from reqcheck.report import render_report
from reqcheck.solve import Checker, Scene, Status

METHODS = ["cegis", "quantifier"]


def _scene(checker: Checker, **values) -> Scene:
    def z(v):
        return z3.BoolVal(v) if isinstance(v, bool) else z3.RealVal(v)

    return Scene({k: z(v) for k, v in values.items()})


def test_plain_satisfiability_misses_the_conflict(car):
    """动机：整组公式可满足，但仍存在场景冲突。"""
    c = Compiled(car)
    s = z3.Solver()
    s.add(c.domain(), c.background(c.y), c.requirements(c.y))
    assert s.check() == z3.sat


@pytest.mark.parametrize("method", METHODS)
def test_car_conflict_found(car, method):
    ch = Checker(car)
    assert ch.check_background().status == Status.CONSISTENT
    res = ch.find_conflict(method)
    assert res.status == Status.CONFLICT
    v = res.scene.py()
    assert v["speed"] > 120 and v["alert_enabled"] is False
    assert sorted(ch.minimal_conflict(res.scene)) == ["A1", "R1", "R2"]


def test_cegis_terminates_within_output_combinations(car):
    res = Checker(car).find_conflict("cegis")
    assert res.iterations <= 2 ** len(car.outputs()) + 1


def test_car_region_verified(car):
    ch = Checker(car)
    scene = _scene(ch, speed=130, alert_enabled=False)
    region = ch.verify_region(scene, ["R1", "R2", "A1"])
    assert region.verified, region.reason
    assert region.text(car) == "车速(speed) > 120 且 提示功能开启(alert_enabled)为假"


@pytest.mark.parametrize("method", METHODS)
def test_car_full_run(car, method):
    report = Checker(car).run(method)
    assert len(report.conflicts) == 1
    assert report.final.status == Status.NO_CONFLICT  # 排除已证实区域后无其他冲突
    text = render_report(report, car)
    assert "冲突区域（已证实）" in text and "依赖领域假设 A1" in text


def test_no_conflict_when_requirement_fixed(car):
    """给 R2 加上“超速报警除外”的修改后应无冲突。"""
    r2 = car.item("R2").model_copy(update={
        "condition": not_(var("alert_enabled")),
        "response": var("sound_light"),
    })
    # 修改方案：提示关闭时，除超速报警外不得发出声光提示 —— 等价于 ¬alert → (sound → alarm)
    r2 = r2.model_copy(update={"modality": "shall", "pattern": "conditional",
                               "response": implies(var("sound_light"), var("overspeed_alarm"))})
    spec = car.model_copy(update={"requirements": [car.item("R1"), r2]})
    for m in METHODS:
        assert Checker(spec).find_conflict(m).status == Status.NO_CONFLICT


def test_multiple_conflict_sets_at_one_scene(car_ext):
    ch = Checker(car_ext)
    sets, complete = ch.enumerate_conflicts(_scene(ch, speed=200, alert_enabled=False))
    assert complete
    assert sorted(sorted(s) for s in sets) == [["A1", "R1", "R2"], ["R2", "R3"]]
    region = ch.verify_region(_scene(ch, speed=200, alert_enabled=False), ["R2", "R3"])
    assert region.verified
    assert "> 150" in region.text(car_ext)


def test_unconfirmed_assumption_not_used(car_ext):
    """A2 是未确认的推测假设，不参与求解，因此 R4 不会卷入冲突。"""
    report = Checker(car_ext).run()
    ids = {i for c in report.conflicts for s in c.sets for i in s.ids}
    assert "A2" not in ids and "R4" not in ids and "R5" not in ids
    assert "R5（待澄清）" in render_report(report, car_ext)


def test_confirmed_assumption_used(car_ext):
    a2 = car_ext.item("A2").model_copy(update={"confirmed": True})
    spec = car_ext.model_copy(update={"assumptions": [car_ext.item("A1"), a2]})
    ch = Checker(spec)
    sets, _ = ch.enumerate_conflicts(_scene(ch, speed=130, alert_enabled=False))
    assert ["A2", "R2", "R4"] in [sorted(s) for s in sets]


# ---------------------------------------------------------------- 背景约束


def _mixed_bg_spec(car: Spec) -> Spec:
    """speed > 250 时，两条 mixed 假设互相矛盾：背景约束无解。"""
    a2 = Assumption(id="A2", scope="mixed", text="车速 > 250 时声光提示必然开启",
                    expr=implies(cmp(">", var("speed"), const(250)), var("sound_light")))
    a3 = Assumption(id="A3", scope="mixed", text="车速 > 250 时声光装置被强制关闭",
                    expr=implies(cmp(">", var("speed"), const(250)), not_(var("sound_light"))))
    return car.model_copy(update={"assumptions": [car.item("A1"), a2, a3], "requirements": [car.item("R1")]})


def test_background_inconsistency_detected(car):
    spec = _mixed_bg_spec(car)
    bg = Checker(spec).check_background()
    assert bg.status == Status.BACKGROUND_INCONSISTENT
    assert bg.scene.py()["speed"] > 250


@pytest.mark.parametrize("method", METHODS)
def test_background_inconsistency_not_reported_as_conflict(car, method):
    """修改建议 1：背景约束自身无解的输入不能算作需求冲突（避免蕴含式空真）。"""
    spec = _mixed_bg_spec(car)
    assert Checker(spec).find_conflict(method).status == Status.NO_CONFLICT

    # 对照：旧定义 ∃x. D ∧ ∀y. (B → ¬R) 会把 speed > 250 误报为冲突
    c = Compiled(spec)
    s = z3.Solver()
    s.add(c.domain(), z3.ForAll(list(c.y.values()),
                                z3.Implies(c.background(c.y), z3.Not(c.requirements(c.y)))))
    assert s.check() == z3.sat


def test_output_only_background_inconsistency(car):
    a2 = Assumption(id="A2", scope="output", text="x", expr=var("sound_light"))
    a3 = Assumption(id="A3", scope="output", text="y", expr=not_(var("sound_light")))
    spec = car.model_copy(update={"assumptions": [a2, a3]})
    report = Checker(spec).run()
    assert report.background.status == Status.BACKGROUND_INCONSISTENT
    assert report.conflicts == []


def test_empty_environment(car):
    a = Assumption(id="A9", scope="env", text="x", expr=cmp(">", var("speed"), const(500)))
    spec = car.model_copy(update={"assumptions": [*car.assumptions, a]})
    assert Checker(spec).check_background().status == Status.ENV_EMPTY


def test_region_not_verified_with_mixed_assumption(car):
    a2 = Assumption(id="A2", scope="mixed", text="提示关闭时声光装置断电",
                    expr=implies(not_(var("alert_enabled")), not_(var("sound_light"))))
    spec = car.model_copy(update={"assumptions": [car.item("A1"), a2], "requirements": [car.item("R1")]})
    report = Checker(spec).run()
    assert len(report.conflicts) == 1
    cs = report.conflicts[0].sets[0]
    assert sorted(cs.ids) == ["A1", "A2", "R1"]
    assert not cs.region.verified and "mixed" in cs.region.reason
    assert any("停止自动搜索" in n for n in report.notes)


# ---------------------------------------------------------------- 枚举与整数


def test_enum_outputs_and_int_inputs():
    spec = Spec.model_validate({
        "variables": [
            {"name": "speed", "kind": "input", "type": "int", "range": [0, 300]},
            {"name": "night", "kind": "input", "type": "bool"},
            {"name": "light", "kind": "output", "type": "enum", "enum_values": ["off", "red", "green"]},
        ],
        "requirements": [
            Requirement(id="R1", text="超速亮红灯", pattern="conditional",
                        condition=cmp(">=", var("speed"), const(120)), modality="shall",
                        response=cmp("==", var("light"), const("red"))).model_dump(),
            Requirement(id="R2", text="夜间不得亮红灯", pattern="conditional",
                        condition=var("night"), modality="shall_not",
                        response=cmp("==", const("red"), var("light"))).model_dump(),
        ],
    })
    for m in METHODS:
        ch = Checker(spec)
        res = ch.find_conflict(m)
        assert res.status == Status.CONFLICT
        assert res.scene.py()["speed"] >= 120 and res.scene.py()["night"] is True
        assert sorted(ch.minimal_conflict(res.scene)) == ["R1", "R2"]
        assert ch.verify_region(res.scene, ["R1", "R2"]).verified


def test_conflict_set_order_is_deterministic(car):
    """冲突子集按需求模型中的顺序排列（先需求、后假设），保证提示词与缓存可复现。"""
    for m in METHODS:
        ch = Checker(car)
        res = ch.find_conflict(m)
        assert ch.minimal_conflict(res.scene) == ["R1", "R2", "A1"]
