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
| [`设计报告-相关工作.md`](设计报告-相关工作.md) | 相关工作调研 |
| [`ReqCheck课程汇报-v10.pptx`](ReqCheck课程汇报-v10.pptx) | 课程汇报 |
| [`reqcheck/`](reqcheck/) | 工具源码、示例、数据集、实验脚本与测试，使用方法见 [`reqcheck/README.md`](reqcheck/README.md) |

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
- LLM 可选 DeepSeek、Claude API 或由外部作答的“待回答队列”；DeepSeek 已用真实接口完成三轮复验。
- 在构造数据集 v1、v2 和 PURE 真实文档节选上做了对比与消融，并用一份外部的 NASA 状态机需求检验，主要结论见课程汇报。
- 实验结果不随仓库保存，可用 `reqcheck/experiments/` 中的脚本重新生成（需要调用 LLM，数值会有波动）。
- 已知限制：文档名称不统一或缺少定义时，会漏报或误报；暂不支持时序需求；默认只穷举不超过 4 条的最小冲突子集。
