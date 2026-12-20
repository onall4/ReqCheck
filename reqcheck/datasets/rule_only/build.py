"""“限制 / 能力”句式验证集：PURE 中没有用于开发的三份文档，原句逐字照录。

- restriction：限制（只有……才……），应形式化为“条件不满足时不得”。人工从候选句中选取。
- negative：“不可能”式禁止（shall not be possible），应形式化为不得；新规则没有专门提到，单独统计。
- ability：能力 / 许可，不应形式化为义务。按固定随机种子从匹配句中抽取，不人工挑选。
标签在修改规则、运行模型之前写定（2026-12-20）。
"""

import json
import random
import re
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
XML = HERE.parents[1] / ".cache" / "downloads" / "pure" / "xml"
DOCS = {
    "eirene": (["2007-eirene_fun_7-2.xml", "2006 - eirene sys 15.xml"], 10, [
        "Voice transmission from direct mode equipment shall be possible only when the Push- To-Talk (PTT) button is pressed.",
        "the user may only select direct mode when the normal mobile telephony services are not available;",
        "It shall only be possible for the shunting leader to communicate with a person external to the ongoing shunting communication.",
        "It shall only be possible for the user who initiated the call to talk, other users can only listen.",
        "Point-to-point calls that are not automatically answered (see table 10-1) shall only be answered once the driver accepts the call.",
        "Deregistration shall only be performed by the subscription identified by the MSISDN number which is associated with the functional number.",
        "Direct mode communications will only be used in the event of normal GSM-R services being unavailable."],
        ["It shall not be possible for any General purpose radio user to send a Railway emergency call by dialling a short code or telephone number."]),
    "microcare": (["2005 - microcare.xml"], 4, [
        "The system should save the user information only if the Password and Verify password values are equal",
        "Delete (deleting will be allowed only if no child records are created)",
        "This validity date can be amended or altered at the system level ONLY by the authorized user",
        "The voucher will be created ONLY by the authorized person.",
        "System only accept claims only if the mandatory information is complete"], []),
    "cctns": (["0000 - cctns.xml"], 4, [
        "The System must allow changes to security attributes for groups or users (such as access rights, security level, privileges, password allocation and management) to be made only by super-user.",
        "The System must allow only admin-users to set up user profiles and allocate users to groups."], []),
}
ABILITY = re.compile(r"shall be (able to|possible|capable of)|should be (able to|possible)|\bmay\b", re.I)
EXCLUDE = re.compile(r"\bonly\b|\bnot\b|\bif\b|\bunless\b|[:;]$|\(see|\bmay be\b", re.I)


def norm(x):
    return " ".join(x.split())


for name, (files, n, restr, neg) in DOCS.items():
    sents, full = set(), ""
    for f in files:
        for e in ET.fromstring((XML / f).read_bytes()).iter():
            x = norm("".join(e.itertext()))
            if e.tag.split("}")[-1] in ("text_body", "req", "p", "itemize", "item"):
                full += "\n" + x
                sents |= {re.sub(r"^\(?[MOI]+\)\s*|^[\d.]+[a-z]?\s+", "", s) for s in re.split(r"(?<=[.;])\s+(?=[A-Z(\d])", x)}
    for s in restr + neg:
        assert norm(s) in full, s
    pool = sorted(s for s in sents if ABILITY.search(s) and not EXCLUDE.search(s) and 40 < len(s) < 220 and s[0].isupper() and s.endswith("."))
    abil = random.Random(20261220).sample(pool, min(n, len(pool)))
    items = [(s, "restriction") for s in restr] + [(s, "negative") for s in neg] + [(s, "ability") for s in abil]
    random.Random(1).shuffle(items)
    d = HERE / name
    d.mkdir(exist_ok=True)
    (d / "doc.md").write_text(f"# {name}（节选）\n\n来源：PURE 数据集（Ferrari, Spagnolo, Gnesi, 2017，CC BY 4.0）。条目为原文句子，编号为本项目所加。\n\n"
                              + "\n".join(f"- P{i}: {s}" for i, (s, _) in enumerate(items, 1)) + "\n", encoding="utf-8")
    (d / "labels.json").write_text(json.dumps({f"P{i}": k for i, (_, k) in enumerate(items, 1)}, indent=1), encoding="utf-8")
    print(name, "候选能力句", len(pool))
    for i, (s, k) in enumerate(items, 1):
        print(f"  P{i} [{k}] {s}")
