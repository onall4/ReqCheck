"""生成构造数据集 v1 的标准需求模型（gold_spec.json）与标注（gold.json）。

标准需求模型由人工编写；gold.json 中的 conflicts 由 `python -m reqcheck eval validate` 从标准模型穷举得出并核对，
这里只给出每个冲突的类型标注和每个条目的类别。运行：python datasets/v1/build_gold.py
"""

import json
from pathlib import Path

from reqcheck.model import (Assumption, Requirement, Spec, Variable, and_, cmp, const, implies, not_, var)

HERE = Path(__file__).resolve().parent


def V(name, kind, type_, syn, unit=None, rng=None, enum=None):
    return Variable(name=name, kind=kind, type=type_, synonyms=syn, unit=unit, range=rng, enum_values=enum)


def R(id_, text, cond, modality, resp, pattern=None, status="formalized", issues=()):
    if pattern is None:
        pattern = "universal" if cond is None else ("prohibition" if modality == "shall_not" else "conditional")
    return Requirement(id=id_, text=text, pattern=pattern, condition=cond, modality=modality, response=resp,
                       status=status, issues=list(issues))


def A(id_, text, scope, expr):
    return Assumption(id=id_, text=text, scope=scope, expr=expr, source="document")


def gt(n, c):
    return cmp(">", var(n), const(c))


def ge(n, c):
    return cmp(">=", var(n), const(c))


def lt(n, c):
    return cmp("<", var(n), const(c))


def le(n, c):
    return cmp("<=", var(n), const(c))


CASES = {}

# ---------------------------------------------------------------- 车载提醒
CASES["vehicle"] = dict(
    spec=Spec(
        variables=[
            V("speed", "input", "real", ["车速", "行驶速度"], "km/h", (0, 300)),
            V("prompt_off", "input", "bool", ["驾驶员关闭提示功能"]),
            V("fatigue", "input", "bool", ["驾驶员疲劳"]),
            V("reverse_gear", "input", "bool", ["挂倒挡"]),
            V("overspeed_alarm", "output", "bool", ["超速报警"]),
            V("sound_light", "output", "bool", ["声光提示"]),
            V("fatigue_reminder", "output", "bool", ["疲劳提醒"]),
            V("warning_light", "output", "bool", ["警示灯"]),
        ],
        requirements=[
            R("R1", "车速超过 120 km/h 时，系统必须发出超速报警。", gt("speed", 120), "shall", var("overspeed_alarm")),
            R("R2", "驾驶员关闭提示功能时，系统不得发出声光提示。", var("prompt_off"), "shall_not", var("sound_light")),
            R("R4", "行驶速度达到 150 km/h 及以上时，系统必须发出声光提示。", ge("speed", 150), "shall", var("sound_light")),
            R("R5", "车速不超过 120 km/h 时，系统不得发出超速报警。", le("speed", 120), "shall_not", var("overspeed_alarm")),
            R("R6", "检测到驾驶员疲劳时，系统必须发出疲劳提醒。", var("fatigue"), "shall", var("fatigue_reminder")),
            R("R8", "车辆挂倒挡时，系统不得发出疲劳提醒。", var("reverse_gear"), "shall_not", var("fatigue_reminder")),
            R("R9", "车速不低于 30 km/h 时，仪表盘必须点亮警示灯。", ge("speed", 30), "shall", var("warning_light")),
            R("R10", "车速不超过 30 km/h 时，仪表盘不得点亮警示灯。", le("speed", 30), "shall_not", var("warning_light")),
            R("R12", "系统应在必要时及时提醒驾驶员。", None, "shall", None, pattern="universal",
              status="out_of_scope", issues=["“及时”“必要时”缺少可判定的语义"]),
        ],
        assumptions=[
            A("R3", "超速报警属于声光提示的一种。", "output", implies(var("overspeed_alarm"), var("sound_light"))),
            A("R7", "疲劳提醒属于声光提示的一种。", "output", implies(var("fatigue_reminder"), var("sound_light"))),
            A("R11", "车速不会超过 250 km/h。", "env", le("speed", 250)),
        ],
    ),
    annotations={
        "R1,R2,R3": ["multi", "assumption"],
        "R2,R4": ["direct", "terminology"],
        "R2,R6,R7": ["multi", "assumption"],
        "R6,R8": ["direct"],
        "R9,R10": ["boundary"],
    },
    distractors={"R1,R5": "条件互斥（> 120 与 ≤ 120），不冲突"},
)

# ---------------------------------------------------------------- 智能家居
CASES["smarthome"] = dict(
    spec=Spec(
        variables=[
            V("temperature", "input", "real", ["室内温度", "室温"], "℃", (-50, 80)),
            V("window_open", "input", "bool", ["窗户打开"]),
            V("away_mode", "input", "bool", ["离家模式"]),
            V("smoke", "input", "bool", ["检测到烟雾"]),
            V("night_silent", "input", "bool", ["夜间静音模式"]),
            V("humidity", "input", "real", ["湿度"], "%", (0, 100)),
            V("heater", "output", "bool", ["暖气"]),
            V("cooler", "output", "bool", ["空调制冷", "冷气"]),
            V("alarm", "output", "bool", ["报警器"]),
            V("sound", "output", "bool", ["声响"]),
            V("dehumidifier", "output", "bool", ["除湿机"]),
        ],
        requirements=[
            R("R1", "室内温度低于 16 ℃ 时，系统必须开启暖气。", lt("temperature", 16), "shall", var("heater")),
            R("R2", "室温高于 28 ℃ 时，系统必须开启空调制冷。", gt("temperature", 28), "shall", var("cooler")),
            R("R4", "窗户打开时，系统不得开启暖气。", var("window_open"), "shall_not", var("heater")),
            R("R5", "离家模式下，系统不得开启冷气。", var("away_mode"), "shall_not", var("cooler")),
            R("R6", "检测到烟雾时，系统必须启动报警器。", var("smoke"), "shall", var("alarm")),
            R("R7", "夜间静音模式下，系统不得发出任何声响。", var("night_silent"), "shall_not", var("sound")),
            R("R9", "室内温度不低于 26 ℃ 时，系统必须关闭暖气。", ge("temperature", 26), "shall", not_(var("heater"))),
            R("R10", "湿度达到 70% 及以上时，系统必须开启除湿机。", ge("humidity", 70), "shall", var("dehumidifier")),
            R("R11", "湿度不超过 70% 时，系统必须关闭除湿机。", le("humidity", 70), "shall", not_(var("dehumidifier"))),
            R("R13", "系统应保证用户的舒适度。", None, "shall", None, pattern="universal",
              status="out_of_scope", issues=["“舒适度”是非功能属性"]),
        ],
        assumptions=[
            A("R3", "暖气与空调制冷不会同时开启。", "output", not_(and_(var("heater"), var("cooler")))),
            A("R8", "报警器启动时会发出声响。", "output", implies(var("alarm"), var("sound"))),
            A("R12", "室内温度始终在 -10 ℃ 到 45 ℃ 之间。", "env",
              and_(ge("temperature", -10), le("temperature", 45))),
        ],
    ),
    annotations={
        "R1,R4": ["direct"],
        "R2,R5": ["direct", "terminology"],
        "R6,R7,R8": ["multi", "assumption"],
        "R10,R11": ["boundary"],
    },
    distractors={"R1,R9": "条件互斥（< 16 与 ≥ 26），不冲突",
                 "R1,R2,R3": "R1 与 R2 的条件互斥，R3 不会被触发"},
)

# ---------------------------------------------------------------- 电梯
CASES["elevator"] = dict(
    spec=Spec(
        variables=[
            V("fire_mode", "input", "bool", ["消防模式"]),
            V("overload", "input", "bool", ["检测到超载"]),
            V("night_mode", "input", "bool", ["夜间节能模式"]),
            V("load", "input", "real", ["载重"], "kg", (0, 2000)),
            V("call_pressed", "input", "bool", ["有乘客按下楼层按钮"]),
            V("maintenance", "input", "bool", ["检修模式"]),
            V("door_open", "output", "bool", ["电梯门打开"]),
            V("moving", "output", "bool", ["电梯运行", "轿厢移动"]),
            V("overload_buzzer", "output", "bool", ["超载蜂鸣"]),
            V("buzzer", "output", "bool", ["蜂鸣声"]),
        ],
        requirements=[
            R("R1", "电梯门打开时，电梯不得运行。", None, "shall", implies(var("door_open"), not_(var("moving"))),
              pattern="universal"),
            R("R2", "消防模式下，电梯必须运行。", var("fire_mode"), "shall", var("moving")),
            R("R3", "检测到超载时，电梯门必须保持打开。", var("overload"), "shall", var("door_open")),
            R("R4", "检测到超载时，电梯必须发出超载蜂鸣。", var("overload"), "shall", var("overload_buzzer")),
            R("R5", "夜间节能模式下，电梯不得发出蜂鸣声。", var("night_mode"), "shall_not", var("buzzer")),
            R("R7", "载重达到 1000 kg 及以上时，电梯不得运行。", ge("load", 1000), "shall_not", var("moving")),
            R("R8", "载重不超过 1000 kg 且有乘客按下楼层按钮时，电梯必须运行。",
              and_(le("load", 1000), var("call_pressed")), "shall", var("moving")),
            R("R9", "检修模式下，轿厢不得移动。", var("maintenance"), "shall_not", var("moving")),
            R("R11", "电梯运行应平稳舒适。", None, "shall", None, pattern="universal",
              status="out_of_scope", issues=["“平稳舒适”是非功能属性"]),
        ],
        assumptions=[
            A("R6", "超载蜂鸣属于蜂鸣声的一种。", "output", implies(var("overload_buzzer"), var("buzzer"))),
            A("R10", "消防模式与检修模式不会同时开启。", "env", not_(and_(var("fire_mode"), var("maintenance")))),
        ],
    ),
    annotations={
        "R1,R2,R3": ["multi"],
        "R4,R5,R6": ["multi", "assumption"],
        "R7,R8": ["boundary"],
        "R2,R7": ["direct"],
        "R1,R3,R8": ["multi"],
        "R8,R9": ["direct", "terminology"],
    },
    distractors={"R2,R9": "由环境假设 R10 排除（消防与检修不会同时开启），不冲突"},
)


def kinds(spec: Spec) -> dict[str, str]:
    out = {}
    for r in spec.requirements:
        out[r.id] = "requirement" if r.status == "formalized" else "unsupported"
    for a in spec.assumptions:
        out[a.id] = "assumption"
    return dict(sorted(out.items(), key=lambda kv: int(kv[0][1:])))


if __name__ == "__main__":
    for name, case in CASES.items():
        d = HERE / name
        (d / "gold_spec.json").write_text(case["spec"].model_dump_json(indent=2, exclude_none=True), encoding="utf-8")
        gold = {"domain": name, "items": kinds(case["spec"]),
                "conflicts": [{"ids": k.split(","), "types": v} for k, v in case["annotations"].items()],
                "distractors": [{"ids": k.split(","), "note": v} for k, v in case["distractors"].items()]}
        (d / "gold.json").write_text(json.dumps(gold, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{name}: {len(case['spec'].requirements)} 条需求，{len(case['spec'].assumptions)} 条假设，"
              f"{len(case['annotations'])} 个标注冲突")
