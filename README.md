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
- LLM 目前通过“待回答队列”由 Claude Code 子会话作答，`examples/car.md` 已跑通全流程；计划接入 DeepSeek API。
- 报告第 5 节的评估（数据集、对照组、消融实验）尚未开展。
