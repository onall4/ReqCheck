"""为 examples/car.md 编排的假 LLM 响应，用于在不调用 API 的情况下测试流水线。"""

import json

from reqcheck.llm import FakeClient

V = lambda n: {"op": "var", "name": n}  # noqa: E731
C = lambda v: {"op": "const", "value": v}  # noqa: E731

TERMS = {
    "variables": [
        {"name": "speed", "kind": "input", "type": "real", "unit": "km/h", "range": [0, 300],
         "synonyms": ["车速"]},
        {"name": "alert_enabled", "kind": "input", "type": "bool", "synonyms": ["提示功能开启"]},
        {"name": "overspeed_alarm", "kind": "output", "type": "bool", "synonyms": ["超速报警"]},
        {"name": "sound_light", "kind": "output", "type": "bool", "synonyms": ["声光提示"]},
    ],
    "items": [
        {"id": "R1", "kind": "requirement"},
        {"id": "R2", "kind": "requirement"},
        {"id": "R3", "kind": "assumption", "reason": "描述概念之间的包含关系，不是对系统的要求"},
        {"id": "R4", "kind": "requirement"},
    ],
    "inferred_assumptions": [{"text": "车速不低于 0 km/h", "reason": "物理约束"}],
}

R1_OK = {"pattern": "conditional", "condition": {"op": ">", "lhs": V("speed"), "rhs": C(120)},
         "modality": "shall", "response": V("overspeed_alarm"), "status": "formalized", "issues": []}
R1_GE = {**R1_OK, "condition": {"op": ">=", "lhs": V("speed"), "rhs": C(120)}}  # 边界译错
R2_OK = {"pattern": "prohibition", "condition": {"op": "not", "arg": V("alert_enabled")},
         "modality": "shall_not", "response": V("sound_light"), "status": "formalized", "issues": []}
R2_BAD = {**R2_OK, "condition": V("sound_light")}  # 触发条件引用了输出，应被静态校验拦下
R4 = {"pattern": "universal", "modality": "shall", "status": "needs_clarification",
      "issues": ["“及时”缺少可判定的时间界限"]}


def _assign(**kw):
    return [{"name": k, "value": v} for k, v in kw.items()]


TESTS = {
    "R1": {"cases": [
        {"description": "130 km/h 且报警", "verdict": "satisfies",
         "assignment": _assign(speed=130, alert_enabled=True, overspeed_alarm=True, sound_light=True)},
        {"description": "130 km/h 未报警", "verdict": "violates",
         "assignment": _assign(speed=130, alert_enabled=True, overspeed_alarm=False, sound_light=False)},
        {"description": "恰好 120 km/h 未报警", "verdict": "satisfies",
         "assignment": _assign(speed=120, alert_enabled=True, overspeed_alarm=False, sound_light=False)},
    ]},
    "R2": {"cases": [
        {"description": "提示关闭且有声光提示", "verdict": "violates",
         "assignment": _assign(speed=50, alert_enabled=False, overspeed_alarm=False, sound_light=True)},
        {"description": "提示开启且有声光提示", "verdict": "satisfies",
         "assignment": _assign(speed=50, alert_enabled=True, overspeed_alarm=False, sound_light=True)},
    ]},
}

FIX = {
    "explanation": "超速时 R1 要求报警，R3 说明报警属于声光提示，而 R2 在提示关闭时禁止声光提示。",
    "fixes": [
        {"description": "R2 增加例外：超速报警除外", "kind": "modify_requirement", "target_id": "R2",
         "new_text": "驾驶员关闭提示功能时，除超速报警外，系统不得发出声光提示。",
         "requirement": {"pattern": "conditional", "condition": {"op": "not", "arg": V("alert_enabled")},
                         "modality": "shall",
                         "response": {"op": "implies", "lhs": V("sound_light"), "rhs": V("overspeed_alarm")},
                         "status": "formalized", "issues": []}},
        {"description": "删除 R1", "kind": "remove_requirement", "target_id": "R1"},
    ],
}


def handler(tag: str, system: str, user: str, sample: int) -> str:
    retry = "上一次的输出存在以下问题" in user
    if tag == "terms":
        return json.dumps(TERMS, ensure_ascii=False)
    if tag == "glossary-review":
        return json.dumps({"merges": []})
    if tag == "glossary-repair":
        return json.dumps({"set_kind": [], "add": [], "reason": ""})
    if tag == "formalize:R1":
        return json.dumps(R1_GE if sample == 2 else R1_OK)
    if tag == "formalize:R2":
        return "```json\n" + json.dumps(R2_OK if retry or sample > 0 else R2_BAD) + "\n```"
    if tag == "formalize:R4":
        return json.dumps(R4, ensure_ascii=False)
    if tag == "assumption:R3":
        return json.dumps({"scope": "output", "expr": {"op": "implies", "lhs": V("overspeed_alarm"),
                                                       "rhs": V("sound_light")}})
    if tag == "assumption:H1":
        return json.dumps({"scope": "env", "expr": {"op": ">=", "lhs": V("speed"), "rhs": C(0)}})
    if tag.startswith("tests:"):
        return json.dumps(TESTS[tag.split(":")[1]], ensure_ascii=False)
    if tag.startswith("explain:"):
        return json.dumps(FIX, ensure_ascii=False)
    raise AssertionError(f"未预期的请求 {tag}")


def fake_client() -> FakeClient:
    return FakeClient(handler)
