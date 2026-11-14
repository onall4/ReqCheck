# ReqCheck

基于大语言模型与 SMT 求解的需求冲突检测工具。设计见上级目录的《ReqCheck选题报告.md》。

当前进度：**求解核心原型**（报告 M5、M6 与 M4 的静态校验、模板复述部分），输入为手写的结构化需求模型（IR）。LLM 抽取（M2、M3）、辅助核对和界面尚未实现。

## 安装

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"
```

## 使用

```bash
.venv/Scripts/python -m reqcheck lint examples/car.json        # 静态校验 + 模板复述
.venv/Scripts/python -m reqcheck check examples/car.json       # 冲突检测（默认 CEGIS）
.venv/Scripts/python -m reqcheck check examples/car.json --method quantifier
.venv/Scripts/python -m reqcheck schema                        # 导出 JSON Schema，供 LLM 结构化输出
.venv/Scripts/python -m pytest                                 # 运行测试
```

## 代码结构

| 文件 | 内容 | 对应报告 |
| --- | --- | --- |
| `src/reqcheck/model.py` | 需求元模型：Variable / Assumption / Requirement / Expr | 3.2 |
| `src/reqcheck/check.py` | 静态校验：变量、类型、首版范围限制 | 3.3 第 1 步 |
| `src/reqcheck/render.py` | 模板复述 | 3.3 第 2 步 |
| `src/reqcheck/compile.py` | IR → Z3：D(x)、B(x,y)、R_i | M5 |
| `src/reqcheck/solve.py` | 背景一致性、场景搜索（量词 / CEGIS）、MUS 与 MARCO、区域验证、继续搜索 | 3.4、3.5 |
| `src/reqcheck/report.py` | 中文报告 | 3.6 |
| `examples/` | 车载提醒系统示例 | 第 1 节 |

## 示例说明

- `car.json`：报告第 1 节的 R1、R2、A1。检测出一个冲突，区域“车速 > 120 且提示关闭”已证实。
- `car_extended.json`：另加 R3（车速 > 150 时必须发出声光提示）、R4、未确认的推测假设 A2，以及待澄清的 R5。
  它同时演示了报告 3.5 节写明的限制：求解器先找到车速 121 的场景，排除区域“车速 > 120 且提示关闭”后，
  落在该区域内的 R2–R3 冲突（车速 > 150）不会被继续搜索发现；在车速 200 的场景下用 MARCO 枚举则能同时找到两个冲突子集
  （见 `tests/test_solve.py::test_multiple_conflict_sets_at_one_scene`）。
