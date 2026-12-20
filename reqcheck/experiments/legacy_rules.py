"""2026-12-20 之前的形式化规则。导入本模块即换回旧规则，使旧缓存中的回答可以重放。"""

from reqcheck import prompts

FORMAL_RULES = """形式化规则：
- 只能引用术语表中的变量（用 name）。
- condition 是触发条件，只能引用 kind=input 的变量；response 是对系统输出的约束，只能引用 kind=output 的变量。
- 无条件成立的需求：condition 为 null，pattern 为 universal。只涉及输出之间关系的需求（如“报警时必须亮灯”）也用 universal，response 写成 implies。
- “必须/应当”用 modality=shall；“不得/禁止”用 modality=shall_not，response 写被禁止的行为本身，不要再取反。
- 严格保留原文的边界：“超过/大于/高于”为 >，“不低于/至少/达到”为 >=，“不超过/至多”为 <=，“低于/小于”为 <。
- 区分义务与能力、许可：只有“必须 / 应当 / 不得 / 禁止”这类规定系统在某种情况下必须或不得产生某种行为的表述，才形式化为
  shall / shall_not。“能够 / 可以 / 允许 / 应能”（英文 shall be able to、shall be possible、may、can）描述的是系统应提供的能力或给出的许可，
  并未规定某种情况下系统必须或不得产生什么输出，不要把它们改写成强制或禁止，status 设为 out_of_scope，并在 issues 中说明是能力或许可性表述。
- 忽略某条指令、抑制某项功能，只表示系统不对该指令作出反应或不执行该功能，并不禁止同一输出因为其他原因出现。除非原文明确禁止该输出本身，
  不要把它写成对该输出的 shall_not；如果术语表中没有能准确表达“对该指令的反应”或“该功能”的变量，status 设为 needs_clarification。
- 只对人（操作员、驾驶员、用户等）而非对系统提出的要求，status 设为 out_of_scope。
- 不要补全原文没有的信息。缺少阈值、指代对象无法从本条原文确定或存在多种合理解释时，status 设为 needs_clarification，
  并在 issues 中写出要向用户澄清的问题；涉及时序（“2 秒内”“持续……直到……”“首先……然后……”等先后顺序）、非功能属性（“及时”“友好”）
  或数值型系统输出等不支持的内容时，status 设为 out_of_scope，并在 issues 中说明原因。这两种情况下 condition 和 response 可以为 null。"""

prompts.FORMAL_RULES = FORMAL_RULES

_new_tests_system = prompts.tests_system
_ADDED = ("必须包含至少一个“触发条件成立、且系统行为符合要求”的用例（satisfies），并让与这条需求无关的输出取与被要求的输出不同的值，\n"
          "这样才能发现形式化用错了变量。\n")


def _old_tests_system(schema: str, terms_json: str) -> str:
    text = _new_tests_system(schema, terms_json)
    assert _ADDED in text
    return text.replace(_ADDED, "")


prompts.tests_system = _old_tests_system
