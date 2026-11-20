"""生成真实文档数据集 pure 的标准需求模型与标注。运行：python datasets/pure/build_gold.py

文档节选自 PURE 数据集（CC BY 4.0），条目为原文逐字照录。标准模型按字面意思形式化：
- 公式运算符缺失、表述含糊、对驾驶员而非系统的要求、能力性表述（"shall be able to"）、时序需求，标为无法形式化；
- disputed：需要额外解释才能成立的潜在冲突，评分时既不算命中也不算误报。
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v1"))
from build_gold import R, V, kinds  # noqa: E402

from reqcheck.model import Spec, and_, cmp, implies, not_, or_, var  # noqa: E402

UNCLEAR = "needs_clarification"
OOS = "out_of_scope"


def nf(id_, text, status, why):
    return R(id_, text, None, "shall", None, status=status, issues=[why])


CASES = {}

CASES["themas"] = dict(
    spec=Spec(
        variables=[
            V("temperature", "input", "real", ["current temperature value"], "°F"),
            V("valid_low", "input", "real", ["lower value of the valid temperature range"], "°F"),
            V("valid_high", "input", "real", ["upper value of the valid temperature range"], "°F"),
            V("invalid_status", "output", "bool", ["invalid temperature status", "invalid temperature"]),
            V("valid_status", "output", "bool", ["valid temperature status"]),
            V("limit_exceeded", "output", "bool", ["temperature limit has been exceeded"]),
            V("beeps_500_700", "output", "bool", ["alternating 500 Hz and 700 Hz beeps"]),
            V("beeps_1000_1500", "output", "bool", ["alternating 1000 Hz and 1500 Hz beeps"]),
        ],
        requirements=[
            nf("T1", "...maximum deviation value of 3 degrees Fahrenheit.", UNCLEAR, "系统无法控制温度计报告的温度，含义不明"),
            nf("T2", "...only respond to temperatures ... within the specified valid range.", UNCLEAR, "“respond”含义不明"),
            R("T3", "If the current temperature value is strictly less than ... output an invalid temperature status.",
              or_(cmp("<", var("temperature"), var("valid_low")), cmp(">", var("temperature"), var("valid_high"))),
              "shall", var("invalid_status")),
            R("T4", "Otherwise, the THEMAS system shall output a valid temperature status.",
              and_(cmp(">=", var("temperature"), var("valid_low")), cmp("<=", var("temperature"), var("valid_high"))),
              "shall", var("valid_status")),
            nf("T5", "...If T = LO or UO = T then ... temperature limit has been exceeded.", UNCLEAR, "比较运算符缺失"),
            nf("T6", "If LO = T = UO, then this process shall output the temperature status.", UNCLEAR, "比较运算符缺失"),
            nf("T7", "...Condition 1: LT = T = UT ... turn off both the heating unit and the cooling unit.", UNCLEAR,
               "比较运算符缺失"),
            nf("T8", "...turn on the heating unit if LO = T LT or the cooling unit if UT T = UO.", UNCLEAR,
               "比较运算符与变量缺失"),
            R("T9", "If the system detects an invalid temperature, ... 500 Hz and 700 Hz beeps ...", None, "shall",
              implies(var("invalid_status"), var("beeps_500_700"))),
            R("T10", "If the system detects a temperature limit has been exceeded, ... 1000 Hz and 1500 Hz beeps ...",
              None, "shall", implies(var("limit_exceeded"), var("beeps_1000_1500"))),
            nf("T11", "Each beep shall have a three - quarter second duration.", OOS, "时序需求"),
            nf("T12", "When the THEMAS system is initialized, it shall first turn off all the heating and cooling units.",
               OOS, "“first”表示时序先后"),
        ],
    ),
    annotations={},
    distractors={"T3,T4": "条件互斥（越界与在界内），不冲突"},
    disputed={},
)

CASES["ertms"] = dict(
    spec=Spec(
        variables=[
            V("stationary", "input", "bool", ["stationary"]),
            V("selects_shunting", "input", "bool", ["driver’s selection"]),
            V("selects_exit", "input", "bool", ["driver selects exit from shunting"]),
            V("estop_received", "input", "bool", ["received an emergency stop"]),
            V("passed_estop_location", "input", "bool", ["already passed the location for the emergency stop"]),
            V("passing_stop_signal", "input", "bool", ["passes a stop-signal", "passes the stop signal"]),
            V("isolated", "input", "bool", ["trainborne equipment is isolated"]),
            V("enter_shunting", "output", "bool", ["Transfer to Shunting"]),
            V("exit_shunting", "output", "bool", ["Exit from Shunting"]),
            V("estop_brake", "output", "bool", ["command the emergency brake (in response to the emergency stop)"]),
            V("emergency_brake", "output", "bool", ["emergency brake shall be triggered"]),
            V("train_trip", "output", "bool", ["train trip function"]),
            V("show_etcs_info", "output", "bool", ["show any ETCS information"]),
            V("estop_indication", "output", "bool", ["emergency stop shall be indicated"]),
        ],
        requirements=[
            R("E1", "Transfer to Shunting on driver’s selection shall only be possible when stationary.",
              and_(var("selects_shunting"), not_(var("stationary"))), "shall_not", var("enter_shunting")),
            R("E2", "Exit from Shunting shall only be possible when the train is stationary.", not_(var("stationary")),
              "shall_not", var("exit_shunting")),
            R("E3", "Exit from Shunting shall take place when the driver selects exit from shunting.",
              var("selects_exit"), "shall", var("exit_shunting")),
            nf("E4", "The driver shall be able to release an ETCS emergency brake application when stationary.", OOS,
               "能力性表述（shall be able to），不是对系统输出的约束"),
            R("E5", "When a train has received an emergency stop ETCS shall command the emergency brake.",
              var("estop_received"), "shall", var("estop_brake")),
            R("E6", "If the train has already passed the location for the emergency stop the command shall be ignored.",
              var("passed_estop_location"), "shall_not", var("estop_brake")),
            R("E7", "When a traction unit passes a stop-signal the emergency brake shall be triggered.",
              var("passing_stop_signal"), "shall", var("emergency_brake")),
            nf("E8", "The emergency brake shall be applied until the traction unit is stationary.", OOS, "时序需求（until）"),
            R("E9", "When the train passes the stop signal, the train trip function shall be suppressed.",
              var("passing_stop_signal"), "shall_not", var("train_trip")),
            nf("E10", "The driver shall select an override control according to the permission received.", OOS,
               "对驾驶员而非系统的要求"),
            R("E11", "When the ETCS trainborne equipment is isolated, the system shall not show any ETCS information "
                     "other than the fact that the system is isolated.",
              var("isolated"), "shall_not", var("show_etcs_info")),
            R("E12", "The emergency stop shall be indicated to the driver on the DMI.", var("estop_received"), "shall",
              var("estop_indication")),
        ],
    ),
    annotations={
        "E2,E3": ["direct"],
        "E5,E6": ["direct"],
    },
    distractors={"E1,E2": "两条都只限制停车时才能进入 / 退出调车，彼此不冲突"},
    disputed={
        "E7,E9": "若“抑制 train trip 功能”即“经过停车信号时不触发紧急制动”，则与 E7 冲突；原文在 4.5.2 语境下（越过信号许可）成立",
        "E11,E12": "若紧急停车提示属于“ETCS 信息”，且隔离时仍可能收到紧急停车，则冲突",
    },
)


if __name__ == "__main__":
    for name, case in CASES.items():
        d = HERE / name
        (d / "gold_spec.json").write_text(case["spec"].model_dump_json(indent=2, exclude_none=True), encoding="utf-8")
        gold = {"domain": name, "items": kinds(case["spec"]),
                "conflicts": [{"ids": k.split(","), "types": v} for k, v in case["annotations"].items()],
                "distractors": [{"ids": k.split(","), "note": v} for k, v in case["distractors"].items()],
                "disputed": [{"ids": k.split(","), "note": v} for k, v in case["disputed"].items()]}
        (d / "gold.json").write_text(json.dumps(gold, ensure_ascii=False, indent=2), encoding="utf-8")
        print(name, len(case["spec"].requirements), len(case["annotations"]))
