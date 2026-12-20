"""ReqCheck：基于大语言模型与 SMT 求解的需求冲突检测工具。"""

# 包的对外接口：其他代码可以直接写 from reqcheck import Spec, Checker，
# 不必知道它们分别定义在哪个文件。__all__ 列出 from reqcheck import * 时导出的名字。
from .model import Spec, Variable, Assumption, Requirement
from .check import check_spec
from .solve import Checker, Status

__all__ = ["Spec", "Variable", "Assumption", "Requirement", "check_spec", "Checker", "Status"]
