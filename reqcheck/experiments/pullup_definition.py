"""原始需求文档（hbourbouh/lm_challenges，FRET_CoCoSim/1_fsm/1_fsm_reqs.docx）把输出 pullup 定义为
“True when the autopilot is in the MANEUVER state”。NASA 的 FRET 案例没有写进这条定义，我们的数据集也就没有。
这里把它作为领域假设加入标准模型，看冲突集合如何变化。"""

import sys

from reqcheck.evaluation import load_dataset
from reqcheck.groundtruth import minimal_conflicts
from reqcheck.model import Assumption, and_, cmp, const, implies, var

sys.stdout.reconfigure(encoding="utf-8")
case = load_dataset("datasets/fret")[0]
inm = cmp("==", var("next_state"), const("maneuver"))
d = Assumption(id="D1", scope="output", text="pullup is true when the autopilot is in the MANEUVER state",
               expr=and_(implies(var("pullup"), inm), implies(inm, var("pullup"))))
spec = case.gold_spec.model_copy(update={"assumptions": [d]})
show = lambda s: sorted(",".join(sorted(x, key=lambda i: (i[0], int(i.strip("FSMD"))))) for x in s)
old, new = set(minimal_conflicts(case.gold_spec)), set(minimal_conflicts(spec))
print("原标准答案", show(old))
print("加入定义后新增", show(new - old), "；消失", show(old - new))
