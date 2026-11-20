# THEMAS Software Requirements Specification（节选）

来源：PURE 数据集 `1998 - themas.xml`（Ferrari, Spagnolo, Gnesi, 2017，CC BY 4.0）。条目为原文句子逐字照录，
公式中缺失的比较运算符是 PURE 的 XML 版本原有的，未作修补。

## 3.1.1.5 Overtemperature

- T1：The THEMAS system shall ensure the temperature reported by a given thermostat shall not exceed a maximum deviation value of 3 degrees Fahrenheit.

## 3.1.3 Validate temperature

- T2：The THEMAS system shall only respond to temperatures from the thermostats that are within the specified valid range.
- T3：If the current temperature value is strictly less than the lower value of the valid temperature range or if the received temperature value is strictly greater than the upper value of the valid temperature range, then the THEMAS system shall identify the current temperature value as an invalid temperature and shall output an invalid temperature status.
- T4：Otherwise, the THEMAS system shall output a valid temperature status.

## 3.1.4 Monitor temperature

- T5：To clarify these conditions, the following definitions will be used: LO : Lower Overtemperature Value = TSET - OD UO : Upper Overtemperature Value = TSET + OD If T = LO or UO = T then the THEMAS system shall recognize this condition as the temperature limit has been exceeded.
- T6：If LO = T = UO, then this process shall output the temperature status.
- T7：To clarify these conditions, the following definitions will be used: LT : Lower Trigger Value = TSET - TD UT : Upper Trigger Value = TSET + TD Condition 1: LT = T = UT This condition indicates the thermostat’s current temperature setting is satisfied. If this condition is true, then the module shall output a request to turn off both the heating unit and the cooling unit.
- T8：If this condition is true, then this module shall output a request to turn on the heating unit if LO = T LT or the cooling unit if UT T = UO.

## 3.1.7 Generate alarm data

- T9：If the system detects an invalid temperature, this process shall output a continuous series of alternating 500 Hz and 700 Hz beeps on the supervisor’s computer.
- T10：If the system detects a temperature limit has been exceeded, this process shall output a continuous series of alternating 1000 Hz and 1500 Hz beeps on the supervisor’s computer.
- T11：Each beep shall have a three - quarter second duration.

## 3.1.2 Initialize system

- T12：When the THEMAS system is initialized, it shall first turn off all the heating and cooling units.
