"""独立验证集：NASA FRET 仓库的有限状态机案例（Lockheed Martin 挑战问题），没有用于开发 ReqCheck。

来源：https://github.com/NASA-SW-VnV/fret （Apache-2.0）
  caseStudies/FiniteStateMachine/fsm_reqts_and_vars.json   需求原文（rationale）与 FRETish
  caseStudies/FiniteStateMachine/fsm_instructions.md       指出 CC0、CC1 不可实现，并点名 FSM-002 与 FSM-003 冲突
  caseStudies/LMCPS/LM_requirements.json                   NASA 的修订版（v2）：加上 !standby / !apfail / !limits 以消除重叠
标准需求模型由 FRETish 逐条直译，不由我们解读自然语言。例外：
  FSM-004 的原文在 FRET 仓库中为空，当时按 FRETish 补写，后与原始需求文档核对一致（https://github.com/hbourbouh/lm_challenges/blob/master/FRET_CoCoSim/1_fsm/1_fsm_reqs.docx）；FSM-006、007 的时限（5 ticks）取注释中的无时限版本，与 LMCPS 版一致；
  FSM-013 按 LMCPS 版保留 activeMode（原文提到 mode）；FSM-005 原文 “STANDBYwhen” 补了空格，编号由 FSM-00N 改为 FSMN。
  其余原文逐字照录。FSM-007 写的是 PULLUP，FSM-006 写的是 MANEUVER，NASA 把两者当作同一状态；这 13 条没有说明，
  但原始需求文档的输出说明写明 pullup 为“True when the autopilot is in the MANEUVER state”。该说明没有收入本数据集。
"""

import json
from pathlib import Path

from reqcheck.groundtruth import minimal_conflicts
from reqcheck.model import Requirement, Spec, Variable, and_, cmp, const, not_, var

HERE = Path(__file__).resolve().parent
AP, SEN = ["transition", "nominal", "maneuver", "standby"], ["nominal", "transition", "fault"]
VARS = [Variable(name=n, kind="input", type="bool") for n in ("standby", "apfail", "good", "limits", "request", "supported", "mode")]
VARS += [Variable(name="state", kind="input", type="enum", enum_values=AP, synonyms=["current autopilot state"]),
         Variable(name="senstate", kind="input", type="enum", enum_values=SEN, synonyms=["current sensor state"]),
         Variable(name="next_state", kind="output", type="enum", enum_values=AP, synonyms=["next autopilot state"]),
         Variable(name="next_senstate", kind="output", type="enum", enum_values=SEN, synonyms=["next sensor state"]),
         Variable(name="pullup", kind="output", type="bool")]
v = var


def go(machine, src, dst, *conds):
    cur, nxt = ("state", "next_state") if machine == "ap" else ("senstate", "next_senstate")
    return and_(cmp("==", v(cur), const(src)), *conds), cmp("==", v(nxt), const(dst))


REQS = [
    ("FSM1", "Exceeding sensor limits shall latch an autopilot pullup when the pilot is not in control (not standby) and the system is supported without failures (not apfail).",
     (and_(v("limits"), not_(v("standby")), not_(v("apfail")), v("supported")), v("pullup"))),
    ("FSM2", "The autopilot shall change states from TRANSITION to STANDBY when the pilot is in control (standby).", go("ap", "transition", "standby", v("standby"))),
    ("FSM3", "The autopilot shall change states from TRANSITION to NOMINAL when the system is supported and sensor data is good.", go("ap", "transition", "nominal", v("good"), v("supported"))),
    ("FSM4", "The autopilot shall change states from NOMINAL to MANEUVER when the sensor data is not good.", go("ap", "nominal", "maneuver", not_(v("good")))),
    ("FSM5", "The autopilot shall change states from NOMINAL to STANDBY when the pilot is in control (standby).", go("ap", "nominal", "standby", v("standby"))),
    ("FSM6", "The autopilot shall change states from MANEUVER to STANDBY when the pilot is in control (standby) and sensor data is good.", go("ap", "maneuver", "standby", v("standby"), v("good"))),
    ("FSM7", "The autopilot shall change states from PULLUP to TRANSITION when the system is supported and sensor data is good.", go("ap", "maneuver", "transition", v("supported"), v("good"))),
    ("FSM8", "The autopilot shall change states from STANDBY to TRANSITION when the pilot is not in control (not standby).", go("ap", "standby", "transition", not_(v("standby")))),
    ("FSM9", "The autopilot shall change states from STANDBY to MANEUVER when a failure occurs (apfail).", go("ap", "standby", "maneuver", v("apfail"))),
    ("FSM10", "The sensor shall change states from NOMINAL to FAULT when limits are exceeded.", go("sen", "nominal", "fault", v("limits"))),
    ("FSM11", "The sensor shall change states from NOMINAL to TRANSITION when the autopilot is not requesting support (not request).", go("sen", "nominal", "transition", not_(v("request")))),
    ("FSM12", "The sensor shall change states from FAULT to TRANSITION when the autopilot is not requesting support (not request) and limits are not exceeded (not limits).", go("sen", "fault", "transition", not_(v("request")), not_(v("limits")))),
    ("FSM13", "The sensor shall change states from TRANSITION to NOMINAL when the autopilot is requesting support (request) and the autopilot reports the correct active mode (mode).", go("sen", "transition", "nominal", v("request"), v("mode"))),
]
# NASA 的修订版给 003、004、007、008、011 各加了一个条件，恰好排除与 002、005、006、009、010 的重叠
NASA = [("FSM2", "FSM3"), ("FSM4", "FSM5"), ("FSM6", "FSM7"), ("FSM8", "FSM9"), ("FSM10", "FSM11")]

spec = Spec(variables=VARS, requirements=[Requirement(id=i, text=t, pattern="conditional", condition=c, modality="shall", response=r) for i, t, (c, r) in REQS])
found = set(minimal_conflicts(spec, 5))
assert found == {frozenset(p) for p in NASA}, found
d = HERE / "fsm"
d.mkdir(exist_ok=True)
(d / "doc.md").write_text("# Autopilot and Sensor Finite State Machine\n\n" + "\n".join(f"- {i}: {t}" for i, t, _ in REQS) + "\n", encoding="utf-8")
(d / "gold_spec.json").write_text(spec.model_dump_json(indent=1, exclude_none=True), encoding="utf-8")
(d / "gold.json").write_text(json.dumps({"items": {i: "requirement" for i, *_ in REQS}, "conflicts": [{"ids": list(p), "types": ["direct"]} for p in NASA], "distractors": []}, indent=1), encoding="utf-8")
print("穷举得到的冲突与 NASA 修订所对应的 5 对完全一致")
