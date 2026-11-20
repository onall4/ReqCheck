# ReqCheck：基于大语言模型与 SMT 求解的需求冲突检测工具

清华大学“模型驱动的软件开发”课程项目。

ReqCheck 输入自然语言需求文档，由大语言模型建立术语表、把需求翻译成结构化需求模型，再由 Z3 求解器寻找触发冲突的具体场景，
定位最小冲突子集并验证冲突区域，最后给出经过重新验证的候选修改方案。

```
自然语言文档 → 需求拆分 → 术语与假设抽取 → 结构化需求模型 → 翻译核对 → Z3 约束 → 冲突场景 / 最小冲突子集 / 冲突区域 → 修改方案
```

## 目录

| 路径 | 内容 |
| --- | --- |
| [`ReqCheck选题报告.md`](ReqCheck选题报告.md) | 选题报告（修订版）：问题、挑战、设计方案、支持范围、评估方案 |
| [`ReqCheck选题报告.pdf`](ReqCheck选题报告.pdf) | 选题报告（原版） |
| [`ReqCheck选题报告修改建议.md`](ReqCheck选题报告修改建议.md) | 对修订版报告的五项技术修改建议 |
| [`开发问题记录.md`](开发问题记录.md) | 开发过程中遇到的问题、解决方案与尚未解决的问题 |
| [`评估报告.md`](评估报告.md) | 在构造数据集 v1 上的初步评估：ReqCheck、消融与纯 LLM 对照组 |
| [`reqcheck/`](reqcheck/) | 工具源码、示例与测试，使用方法见 [`reqcheck/README.md`](reqcheck/README.md) |

## 快速开始

```bash
cd reqcheck
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"     # Linux / macOS 为 .venv/bin/python
.venv/Scripts/python -m reqcheck check examples/car.json
.venv/Scripts/python -m pytest
```

图形界面（开发服务绑定 127.0.0.1）：

```bash
cd reqcheck
.venv/Scripts/streamlit run src/reqcheck/app.py --server.address 127.0.0.1
```

## 当前进度

- 选题报告中的首版流程 M1–M7 均已实现，含命令行与 Streamlit 界面。
- LLM 目前通过“待回答队列”由 Claude Code 子会话作答；DeepSeek 客户端已就绪（`--llm deepseek`），尚未用真实密钥验证。
- 已在小规模构造数据集（3 个领域、15 个冲突）上完成初步评估，见 [`评估报告.md`](评估报告.md)：
  按冲突子集严格匹配，ReqCheck 的 F1 为 0.97，加上穷举后为 1.00；纯 LLM 整篇判断为 0.87，逐对判断为 0.58；
  整体可满足性检查的消融版召回率为 0。按宽松匹配，纯 LLM 整篇判断也能达到 1.00，ReqCheck 的优势主要在于冲突子集精确且经过证实。
  消融实验中，去掉术语模型后召回率降到 0.53；直接输出 SMT-LIB 的检测结果与 ReqCheck 相同，但冲突区域无法证实、复述退化。
  在长推理链数据集 v2（2 个领域、18 个冲突）上，ReqCheck 严格 F1 为 0.94（2 个漏报源于术语表与文档表述歧义），
  纯 LLM 整篇判断严格 F1 降到 0.81，需要串联 4 个条目的冲突只严格命中 2/5。
  在 PURE 真实文档节选上，ReqCheck 找到了全部 2 个冲突，但因为把能力性表述等过度形式化而多报了 2 个；
  纯 LLM 精确率更高，并能主动补上语义关联。修改形式化规则后，误报消失、v1 / v2 无回归，
  但有 1 个冲突因相关需求被标为待澄清而未检出（工具给出了澄清问题）。
  数据集规模小，且与作答模型同源，结论不宜外推。
