"""生成数据集 v2（长推理链）的标准需求模型与标注。运行：python datasets/v2/build_gold.py

与 v1 相比：条目更多（18–20 个），包含需要串联 3–4 个条目才能发现的冲突，
以及需要借助环境约束才能排除的干扰项。冲突列表须与穷举结果一致（eval validate --dataset datasets/v2）。
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v1"))
from build_gold import A, R, V, ge, gt, kinds, le, lt  # noqa: E402

from reqcheck.model import Spec, and_, cmp, const, implies, not_, or_, var  # noqa: E402

CASES = {}

# ---------------------------------------------------------------- 输液泵
CASES["infusion"] = dict(
    spec=Spec(
        variables=[
            V("occlusion", "input", "bool", ["管路阻塞"]),
            V("air_in_line", "input", "bool", ["管路中有气泡", "气泡"]),
            V("mode", "input", "enum", ["模式"], enum=["normal", "bolus", "kvo"]),
            V("door_open", "input", "bool", ["泵门打开"]),
            V("power_connected", "input", "bool", ["外接电源"]),
            V("battery", "input", "real", ["电量"], "%", (0, 100)),
            V("flow_rate", "input", "real", ["设定流速"], "ml/h", (0, 1200)),
            V("silenced", "input", "bool", ["护士按下静音键"]),
            V("night_mode", "input", "bool", ["夜间模式"]),
            V("infusing", "output", "bool", ["输注", "给药"]),
            V("high_alarm", "output", "bool", ["高优先级报警"]),
            V("buzzer", "output", "bool", ["蜂鸣报警", "声音报警"]),
            V("indicator", "output", "bool", ["指示灯闪烁"]),
            V("low_battery_alert", "output", "bool", ["低电量提示"]),
            V("backlight", "output", "bool", ["显示屏背光"]),
        ],
        requirements=[
            R("R1", "检测到管路阻塞时，泵必须停止输注。", var("occlusion"), "shall_not", var("infusing")),
            R("R2", "检测到输液管路中有气泡时，泵必须暂停给药。", var("air_in_line"), "shall_not", var("infusing")),
            R("R3", "处于 KVO（保持静脉通畅）模式时，泵必须保持输注。", cmp("==", var("mode"), const("kvo")), "shall",
              var("infusing")),
            R("R4", "泵门打开时，泵不得输注。", var("door_open"), "shall_not", var("infusing")),
            R("R5", "外接电源断开且电量低于 5% 时，泵必须停止输注。",
              and_(not_(var("power_connected")), lt("battery", 5)), "shall_not", var("infusing")),
            R("R6", "设定流速超过 999 ml/h 时，泵必须拒绝输注。", gt("flow_rate", 999), "shall_not", var("infusing")),
            R("R8", "检测到管路阻塞时，系统必须触发高优先级报警。", var("occlusion"), "shall", var("high_alarm")),
            R("R9", "检测到气泡时，系统必须触发高优先级报警。", var("air_in_line"), "shall", var("high_alarm")),
            R("R10", "高优先级报警必须同时发出蜂鸣报警和指示灯闪烁。", None, "shall",
              implies(var("high_alarm"), and_(var("buzzer"), var("indicator")))),
            R("R11", "护士按下静音键后，系统不得发出声音报警。", var("silenced"), "shall_not", var("buzzer")),
            R("R12", "电量低于 10% 时，系统必须发出低电量提示。", lt("battery", 10), "shall", var("low_battery_alert")),
            R("R14", "电量不低于 10% 时，系统不得发出低电量提示。", ge("battery", 10), "shall_not",
              var("low_battery_alert")),
            R("R15", "指示灯闪烁时，显示屏背光必须点亮。", None, "shall", implies(var("indicator"), var("backlight"))),
            R("R16", "夜间模式下，显示屏背光不得点亮。", var("night_mode"), "shall_not", var("backlight")),
            R("R17", "护士按下静音键后 2 分钟内，报警必须保持静音。", None, "shall", None,
              status="out_of_scope", issues=["时序需求"]),
            R("R18", "系统界面应简洁易用。", None, "shall", None, status="out_of_scope", issues=["非功能属性"]),
        ],
        assumptions=[
            A("R7", "KVO 模式下的设定流速不超过 5 ml/h。", "env",
              implies(cmp("==", var("mode"), const("kvo")), le("flow_rate", 5))),
            A("R13", "低电量提示以声音报警的形式发出。", "output", implies(var("low_battery_alert"), var("buzzer"))),
        ],
    ),
    annotations={
        "R1,R3": ["direct"],
        "R2,R3": ["direct", "terminology"],
        "R3,R4": ["direct"],
        "R3,R5": ["direct"],
        "R8,R10,R11": ["multi", "terminology"],
        "R9,R10,R11": ["multi", "terminology"],
        "R11,R12,R13": ["multi", "assumption", "terminology"],
        "R8,R10,R15,R16": ["multi", "long-chain"],
        "R9,R10,R15,R16": ["multi", "long-chain"],
    },
    distractors={"R3,R6": "由环境假设 R7（KVO 模式流速不超过 5 ml/h）排除，不冲突",
                 "R12,R14": "条件互斥（< 10 与 ≥ 10），不冲突"},
)

# ---------------------------------------------------------------- 列车车门
door_open_any = or_(var("left_doors"), var("right_doors"))
CASES["train_door"] = dict(
    spec=Spec(
        variables=[
            V("speed", "input", "real", ["车速"], "km/h", (0, 120)),
            V("platform_left", "input", "bool", ["停靠左侧站台"]),
            V("platform_right", "input", "bool", ["停靠右侧站台"]),
            V("open_command", "input", "bool", ["司机发出开门指令"]),
            V("obstacle_left", "input", "bool", ["左侧车门检测到障碍物"]),
            V("fire", "input", "bool", ["检测到火警"]),
            V("in_tunnel", "input", "bool", ["位于隧道内"]),
            V("emergency_handle", "input", "bool", ["拉下紧急手柄"]),
            V("maintenance", "input", "bool", ["维护模式"]),
            V("night_quiet", "input", "bool", ["夜间静音时段"]),
            V("left_doors", "output", "bool", ["左侧车门打开"]),
            V("right_doors", "output", "bool", ["右侧车门打开"]),
            V("traction", "output", "bool", ["牵引"]),
            V("emergency_brake", "output", "bool", ["紧急制动"]),
            V("announcement", "output", "bool", ["车厢广播"]),
            V("door_chime", "output", "bool", ["车门提示音"]),
            V("cabin_sound", "output", "bool", ["车厢提示音"]),
            V("allow_open_display", "output", "bool", ["允许开门"]),
        ],
        requirements=[
            R("R1", "车速超过 5 km/h 时，所有车门必须保持关闭。", gt("speed", 5), "shall_not", door_open_any),
            R("R2", "列车停靠左侧站台且司机发出开门指令时，左侧车门必须打开。",
              and_(var("platform_left"), var("open_command")), "shall", var("left_doors")),
            R("R3", "列车停靠右侧站台且司机发出开门指令时，右侧车门必须打开。",
              and_(var("platform_right"), var("open_command")), "shall", var("right_doors")),
            R("R4", "列车未停靠站台时，任何车门都不得打开。",
              and_(not_(var("platform_left")), not_(var("platform_right"))), "shall_not", door_open_any),
            R("R6", "左侧车门检测到障碍物时，左侧车门必须保持打开。", var("obstacle_left"), "shall", var("left_doors")),
            R("R8", "任一侧车门打开时，列车不得施加牵引。", None, "shall", implies(door_open_any, not_(var("traction")))),
            R("R9", "检测到火警且列车位于隧道内时，列车必须施加牵引驶离隧道。", and_(var("fire"), var("in_tunnel")),
              "shall", var("traction")),
            R("R10", "乘客拉下紧急手柄时，列车必须施加紧急制动。", var("emergency_handle"), "shall",
              var("emergency_brake")),
            R("R12", "施加紧急制动时，必须进行车厢广播。", None, "shall",
              implies(var("emergency_brake"), var("announcement"))),
            R("R13", "维护模式下，不得进行车厢广播。", var("maintenance"), "shall_not", var("announcement")),
            R("R14", "车门打开期间必须播放车门提示音。", None, "shall", implies(door_open_any, var("door_chime"))),
            R("R15", "夜间静音时段，不得播放任何车厢提示音。", var("night_quiet"), "shall_not", var("cabin_sound")),
            R("R17", "车速不超过 5 km/h 时，司机室必须显示“允许开门”。", le("speed", 5), "shall",
              var("allow_open_display")),
            R("R18", "车速达到 5 km/h 及以上时，司机室不得显示“允许开门”。", ge("speed", 5), "shall_not",
              var("allow_open_display")),
            R("R19", "车门应在 3 秒内完成关闭。", None, "shall", None, status="out_of_scope", issues=["时序需求"]),
            R("R20", "列车运行应安全可靠。", None, "shall", None, status="out_of_scope", issues=["非功能属性"]),
        ],
        assumptions=[
            A("R5", "列车停靠站台时处于静止状态。", "env",
              implies(or_(var("platform_left"), var("platform_right")), le("speed", 0))),
            A("R7", "车门障碍物检测仅在停靠左侧站台时才可能触发。", "env",
              implies(var("obstacle_left"), var("platform_left"))),
            A("R11", "紧急制动与牵引不会同时施加。", "output", not_(and_(var("emergency_brake"), var("traction")))),
            A("R16", "车门提示音属于车厢提示音。", "output", implies(var("door_chime"), var("cabin_sound"))),
        ],
    ),
    annotations={
        "R9,R10,R11": ["multi", "assumption"],
        "R2,R8,R9": ["multi"],
        "R3,R8,R9": ["multi"],
        "R6,R8,R9": ["multi"],
        "R2,R14,R15,R16": ["multi", "assumption", "long-chain"],
        "R3,R14,R15,R16": ["multi", "assumption", "long-chain"],
        "R6,R14,R15,R16": ["multi", "assumption", "long-chain"],
        "R10,R12,R13": ["multi"],
        "R17,R18": ["boundary"],
    },
    distractors={"R1,R2": "由环境假设 R5（停靠站台时静止）排除，不冲突",
                 "R1,R6": "由环境假设 R7、R5 排除（有障碍物必在站台，在站台必静止），不冲突",
                 "R4,R6": "由环境假设 R7 排除（有障碍物必在站台），不冲突"},
)


if __name__ == "__main__":
    for name, case in CASES.items():
        d = HERE / name
        (d / "gold_spec.json").write_text(case["spec"].model_dump_json(indent=2, exclude_none=True), encoding="utf-8")
        gold = {"domain": name, "items": kinds(case["spec"]),
                "conflicts": [{"ids": k.split(","), "types": v} for k, v in case["annotations"].items()],
                "distractors": [{"ids": k.split(","), "note": v} for k, v in case["distractors"].items()]}
        (d / "gold.json").write_text(json.dumps(gold, ensure_ascii=False, indent=2), encoding="utf-8")
        print(name, len(case["spec"].requirements), len(case["spec"].assumptions), len(case["annotations"]))
