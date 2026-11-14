# ReqCheck

基于大语言模型与 SMT 求解的需求冲突检测工具。设计见上级目录的《ReqCheck选题报告.md》。

选题报告中的首版流程（M1–M7）均已实现：

| 阶段 | 内容 | 是否调用 LLM |
| --- | --- | --- |
| M1 需求拆分 | 按编号、列表和章节拆分文档，保留原文与位置 | 否 |
| M2 术语与假设抽取 | 条目分类（需求 / 领域假设 / 其他）、全局术语表、推测假设 | 是 |
| M3 需求形式化 | 输出受 schema 约束的需求模型；静态校验不通过时带着错误信息重新生成 | 是 |
| M4 翻译核对 | 静态校验、模板复述（确定性）；独立测试用例、多次采样等价性（LLM 辅助） | 部分 |
| M5 编译 | 需求模型 → Z3 约束 | 否 |
| M6 冲突检测 | 背景一致性、场景搜索（量词 / CEGIS）、最小冲突子集与 MARCO、区域验证、继续搜索 | 否 |
| M7 解释与修改方案 | LLM 生成解释和候选方案，每个方案回到求解器重新验证并标明检查范围 | 是 |

LLM 默认使用 Claude（`claude-opus-5-5`，adaptive thinking，effort 默认 `high`）。请求启用了服务端的 refusal fallback：
模型因安全分类器拒绝时，由服务端自动换用合适的模型重试。流水线只依赖 `llm.LLMClient` 协议，替换为其他模型只需实现一个 `complete` 方法。

## 安装

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"
```

调用 Claude 需要设置 `ANTHROPIC_API_KEY` 环境变量（或用 `ant auth login` 登录）。不调用 LLM 的功能（`check`、`lint`、界面中的“加载需求模型”）不需要凭据。

## 使用

```bash
# 从自然语言文档开始：拆分 → 术语 → 形式化 → 核对 → 冲突检测，结果保存到 out/
.venv/Scripts/python -m reqcheck analyze examples/car.md --out out
.venv/Scripts/python -m reqcheck analyze examples/car.md --suggest            # 同时生成并验证修改方案

# 人工核对、修改 out/spec.json 后重新检测
.venv/Scripts/python -m reqcheck check out/spec.json
.venv/Scripts/python -m reqcheck check examples/car.json --method quantifier

.venv/Scripts/python -m reqcheck lint examples/car.json     # 静态校验 + 模板复述
.venv/Scripts/python -m reqcheck schema                     # 导出 JSON Schema

# 图形界面
.venv/Scripts/streamlit run src/reqcheck/app.py

# 测试（使用假的 LLM 客户端，不调用 API）
.venv/Scripts/python -m pytest
```

LLM 的每次请求和响应都按内容哈希缓存在 `.cache/llm/`（含完整的 system / user / 输出），重复运行不会重复计费，也便于复查结论；`--no-cache` 可关闭。

## 代码结构

| 文件 | 内容 | 对应报告 |
| --- | --- | --- |
| `src/reqcheck/model.py` | 需求元模型：Variable / Assumption / Requirement / Expr | 3.2 |
| `src/reqcheck/split.py` | M1 需求拆分 | 3.1 |
| `src/reqcheck/llm.py` | LLM 客户端协议、Claude 实现、磁盘缓存、校验重试 | 3.1 |
| `src/reqcheck/prompts.py` | 各阶段提示词 | — |
| `src/reqcheck/extract.py` | M2 术语抽取、M3 形式化 | 3.2 |
| `src/reqcheck/check.py` | 静态校验 | 3.3 第 1 步 |
| `src/reqcheck/render.py` | 模板复述 | 3.3 第 2 步 |
| `src/reqcheck/verify.py` | 独立测试用例、多次采样等价性 | 3.3 第 3、4 步 |
| `src/reqcheck/compile.py` | IR → Z3：D(x)、B(x,y)、R_i | M5 |
| `src/reqcheck/solve.py` | 背景一致性、场景搜索、MUS 与 MARCO、区域验证、继续搜索 | 3.4、3.5 |
| `src/reqcheck/explain.py` | M7 解释、候选修改方案与重新验证 | 3.6 |
| `src/reqcheck/pipeline.py` | 端到端流水线 | 3.1 |
| `src/reqcheck/report.py` | 中文文本报告 | 3.6 |
| `src/reqcheck/app.py` | Streamlit 界面 | 3.6 |
| `examples/` | 车载提醒系统示例（原始文档与需求模型） | 第 1 节 |

## 示例说明

- `car.md`：原始需求文档。其中 R3“超速报警属于声光提示的一种”在文档中和需求编在一起，M2 会把它归为领域假设；R4“系统应及时提醒驾驶员”会被标为待澄清。
- `car.json`：报告第 1 节的 R1、R2、A1。检测出一个冲突，区域“车速 > 120 且提示关闭”已证实。
- `car_extended.json`：另加 R3（车速 > 150 时必须发出声光提示）、R4、未确认的推测假设 A2，以及待澄清的 R5。
  它同时演示了报告 3.5 节写明的限制：求解器先找到车速 121 的场景，排除区域“车速 > 120 且提示关闭”后，
  落在该区域内的 R2–R3 冲突（车速 > 150）不会被继续搜索发现；在车速 200 的场景下用 MARCO 枚举则能同时找到两个冲突子集
  （见 `tests/test_solve.py::test_multiple_conflict_sets_at_one_scene`）。
