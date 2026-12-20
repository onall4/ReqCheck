"""在全部历史形式化回答上检查 extract.with_allowed_form：改写后是否通过静态校验、是否与原式逻辑等价。"""

import glob
import json
import sys
from collections import Counter
from pathlib import Path

import z3

from reqcheck.compile import Compiled
from reqcheck.extract import RequirementDraft, requirement_issues, with_allowed_form
from reqcheck.llm import extract_json
from reqcheck.model import Spec, Variable

sys.stdout.reconfigure(encoding="utf-8")
n, bad, seen = Counter(), [], set()
for f in glob.glob(str(Path(__file__).resolve().parents[1] / ".cache" / "llm*" / "*.json")):
    x = json.loads(Path(f).read_text(encoding="utf-8"))
    if not x["tag"].startswith("formalize"):
        continue
    terms = x["system"].split("术语表：\n")[-1]
    if (terms, x["text"]) in seen:
        continue
    seen.add((terms, x["text"]))
    try:
        vs = [Variable.model_validate(v) for v in json.loads(terms)]
        r = RequirementDraft.model_validate_json(extract_json(x["text"])).to_requirement("R", "", None)
    except ValueError:
        n["解析失败"] += 1
        continue
    if r.status != "formalized" or not requirement_issues(vs, r):
        n["原本合格"] += 1
        assert with_allowed_form(vs, r) is r
        continue
    new = with_allowed_form(vs, r)
    left = requirement_issues(vs, new)
    if left:
        n["仍不合格：" + left[0][:24]] += 1
        continue
    c = Compiled(Spec(variables=vs))
    s = z3.Solver()
    s.add(c.requirement(r, c.y) != c.requirement(new, c.y))
    if s.check() == z3.unsat:
        n["改写后合格且等价"] += 1
    else:
        bad.append(f)
print(dict(n), "\n不等价：", bad)
