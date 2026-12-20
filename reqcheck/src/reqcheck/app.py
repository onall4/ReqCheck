"""ReqCheck 的 Streamlit 界面。运行：streamlit run src/reqcheck/app.py"""

# Streamlit 的运行方式与普通程序不同：用户每点一次按钮、改一次输入，整个脚本都会从头到尾重新执行一遍。
# 所以需要跨越重新执行保留的数据（当前的需求模型、检测结果等）都存放在 st.session_state 中。
# 页面从上到下分为：侧栏（输入）→ 1 术语模型 → 2 领域假设 → 3 需求核对 → 4 冲突检测。
# st.stop() 表示“到此为止，下面的内容本次不显示”，常用于缺少前置条件时。

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from reqcheck.check import check_spec
from reqcheck.model import Assumption, Requirement, Spec
from reqcheck.render import boundary_notes, paraphrase
from reqcheck.report import isolated_requirements
from reqcheck.solve import Checker, Status

# examples 目录：本文件在 src/reqcheck/ 下，往上两级是项目根目录
EXAMPLES = Path(__file__).resolve().parents[2] / "examples"

st.set_page_config(page_title="ReqCheck", layout="wide")
ss = st.session_state  # 简写；ss.spec 等价于 st.session_state["spec"]
# setdefault：只在第一次运行时设置初值，之后重新执行不会覆盖
ss.setdefault("spec", None)
ss.setdefault("analysis", None)
ss.setdefault("report", None)
ss.setdefault("suggestions", {})


def set_spec(spec: Spec, analysis=None) -> None:
    # 换了一份需求模型：旧的检测结果和修改建议都已失效，一并清空
    ss.spec, ss.analysis, ss.report, ss.suggestions = spec, analysis, None, {}


CACHE_DIR = str(Path(__file__).resolve().parents[2] / ".cache" / "llm")


def get_client():
    # 按侧栏选择的 LLM 来源构造客户端（与 __main__._client 对应）
    from reqcheck.llm import AnthropicClient, CachedClient, DeepSeekClient, QueueClient

    source = ss.get("llm", "待回答队列")
    if source == "待回答队列":
        return QueueClient(CACHE_DIR)
    if source == "DeepSeek API":
        return CachedClient(DeepSeekClient(model=ss.get("ds_model", "deepseek-flash")), CACHE_DIR)
    return CachedClient(AnthropicClient(model=ss.get("model", "claude-opus-5-5"), effort=ss.get("effort", "high")),
                        CACHE_DIR)


def pending_message(ex) -> str:
    # 队列模式下有请求等待作答时显示的提示
    return (f"有 {len(set(ex.keys))} 个 LLM 请求进入待回答队列（{CACHE_DIR}/pending/），"
            "请由子会话作答（python -m reqcheck queue list），然后再点一次按钮。")


# ---------------------------------------------------------------- 侧栏：输入
with st.sidebar:
    st.title("ReqCheck")
    st.caption("基于大语言模型与 SMT 求解的需求冲突检测")
    mode = st.radio("输入方式", ["加载需求模型（JSON）", "分析需求文档（需要 LLM）"], key="mode")
    st.radio("LLM 来源", ["待回答队列", "DeepSeek API", "Claude API"], key="llm", horizontal=True,
             help="待回答队列：请求写入队列，由外部（如 Claude Code 子会话）作答；"
                  "DeepSeek API 需要环境变量 DEEPSEEK_API_KEY")
    if mode.startswith("加载"):
        examples = sorted(p.name for p in EXAMPLES.glob("*.json"))
        choice = st.selectbox("示例", examples, key="example")
        if st.button("加载示例", key="load_example"):
            set_spec(Spec.model_validate_json((EXAMPLES / choice).read_text(encoding="utf-8")))
        up = st.file_uploader("或上传 spec.json", type="json")
        if up is not None and st.button("加载上传的文件"):
            set_spec(Spec.model_validate_json(up.getvalue()))
    else:
        if ss.llm == "Claude API":
            st.text_input("模型", "claude-opus-5-5", key="model")
            st.selectbox("effort", ["low", "medium", "high", "xhigh", "max"], index=2, key="effort")
        elif ss.llm == "DeepSeek API":
            st.text_input("模型", "deepseek-flash", key="ds_model")
        samples = st.number_input("每条需求的翻译采样次数", 1, 5, 3)
        doc = st.text_area("需求文档", (EXAMPLES / "car.md").read_text(encoding="utf-8"), height=300)
        if st.button("开始分析", type="primary"):
            from reqcheck.llm import LLMError, PendingLLM
            from reqcheck.pipeline import analyze

            with st.status("分析中……", expanded=True) as status:
                try:
                    a = analyze(doc, get_client(), samples=int(samples), progress=st.write)
                    set_spec(a.spec, a)
                    status.update(label="分析完成", state="complete")
                except PendingLLM as ex:
                    status.update(label=pending_message(ex), state="error")
                except (LLMError, ValueError) as ex:
                    status.update(label=f"分析失败：{ex}", state="error")

# ---------------------------------------------------------------- 主区域
spec: Spec | None = ss.spec
if spec is not None and type(spec) is not Spec:
    # Streamlit 热重载模块后，session 里是旧类的实例：用当前的类重新构造，并清掉依赖旧对象的检测结果
    spec = ss.spec = Spec.model_validate(spec.model_dump())
    ss.report, ss.suggestions = None, {}
if spec is None:
    st.info("请在左侧加载需求模型或分析需求文档。")
    st.stop()

if ss.analysis is not None and ss.analysis.notes:
    with st.expander(f"分析过程中的提示（{len(ss.analysis.notes)}）"):
        for n in ss.analysis.notes:
            st.write(n)

# ---------------------------------------------------------------- 1. 术语模型
st.header("1 术语模型")
def _domain(v) -> str:
    # 表格中“范围 / 取值”一列：枚举列出取值，数值显示 [下界, 上界]（整数边界去掉 .0）
    if v.enum_values:
        return " / ".join(v.enum_values)
    if v.range:
        lo, hi = (int(b) if float(b).is_integer() else b for b in v.range)
        return f"[{lo}, {hi}]"
    return ""


st.dataframe(pd.DataFrame([{
    "变量": v.name, "叫法": "、".join(v.synonyms), "类别": v.kind, "类型": v.type,
    "单位": v.unit or "", "范围 / 取值": _domain(v), "来源": v.source,
} for v in spec.variables]), hide_index=True, use_container_width=True,
    column_config={"范围 / 取值": st.column_config.TextColumn(width="large")})

# ---------------------------------------------------------------- 2. 领域假设
st.header("2 领域假设")
# 推测假设旁边有“确认”勾选框；勾选状态变化后更新需求模型，并清空旧的检测结果
new_asms: list[Assumption] = []
for a in spec.assumptions:
    cols = st.columns([1, 6])
    if a.source == "inferred":
        confirmed = cols[0].checkbox("确认", a.confirmed, key=f"confirm_{a.id}", disabled=a.expr is None)
        a = a.model_copy(update={"confirmed": confirmed})
    else:
        cols[0].write("文档给出")
    state = "未形式化：" + "；".join(a.issues) if a.expr is None else f"scope = {a.scope}"
    cols[1].markdown(f"**{a.id}** {a.text}  \n<small>{state}</small>", unsafe_allow_html=True)
    new_asms.append(a)
if new_asms != spec.assumptions:
    spec = spec.model_copy(update={"assumptions": new_asms})
    ss.spec, ss.report, ss.suggestions = spec, None, {}

# ---------------------------------------------------------------- 3. 需求核对
st.header("3 需求核对")
# 每条需求一个折叠面板：复述、边界、核对结果（有问题时自动展开），以及可直接编辑的需求模型 JSON
checks = ss.analysis.checks if ss.analysis is not None else {}
for r in spec.requirements:
    chk = checks.get(r.id)
    warn = " ⚠" if chk and chk.flags else ""
    with st.expander(f"{r.id} [{r.status}]{warn}　{r.text}", expanded=bool(warn)):
        if r.status == "formalized":
            st.markdown(f"**复述**：{paraphrase(r, spec)}")
            for b in boundary_notes(r, spec):
                st.markdown(f"<small>边界：{b}</small>", unsafe_allow_html=True)
        else:
            st.markdown("**待澄清 / 超出范围**：" + "；".join(r.issues))
        if chk:
            for f in chk.flags:
                st.warning(f)
            if chk.tests:
                st.caption(f"独立测试用例：{sum(t.ok for t in chk.tests)}/{len(chk.tests)} 与译文一致（仅作辅助参考）")
                verdict = {"satisfies": "满足", "violates": "违反", "undetermined": "无法确定（取值不全）",
                           "invalid": "取值矛盾", "unknown": "未能判定"}
                st.dataframe(pd.DataFrame([{
                    "用例": t.case.description,
                    "期望": verdict[t.case.verdict], "译文": verdict[t.actual], "一致": "✓" if t.ok else "✗",
                    "取值": "，".join(f"{a.name}={a.value}" for a in t.case.assignment),
                } for t in chk.tests]), hide_index=True, use_container_width=True, key=f"tests_{r.id}")
        edited = st.text_area("需求模型（可直接修改）", r.model_dump_json(indent=2, exclude_none=True),
                              key=f"edit_{r.id}", height=200)
        # 保存前先解析和静态校验，不合格就报错、不保存
        if st.button("保存修改", key=f"save_{r.id}"):
            try:
                new = Requirement.model_validate_json(edited)
                trial = spec.model_copy(update={"requirements": [new if x.id == r.id else x
                                                                 for x in spec.requirements]})
                problems = [str(i) for i in check_spec(trial) if i.target == new.id]
                if problems:
                    st.error("；".join(problems))
                else:
                    ss.spec, ss.report, ss.suggestions = trial, None, {}
                    st.rerun()  # 立即重新执行脚本，让页面显示修改后的模型
            except ValueError as ex:
                st.error(f"格式错误：{ex}")

st.download_button("下载 spec.json", spec.model_dump_json(indent=2, exclude_none=True), "spec.json",
                   "application/json")

# ---------------------------------------------------------------- 4. 冲突检测
st.header("4 冲突检测")
# 静态校验不通过时不允许检测
issues = check_spec(spec)
if issues:
    st.error("静态校验未通过：\n\n" + "\n".join(f"- {i}" for i in issues))
    st.stop()
method = st.radio("场景搜索方法", ["cegis", "quantifier"], horizontal=True, key="method")
enumerate_ = st.checkbox("同时穷举最小冲突子集（不超过 4 个条目，弥补继续搜索可能的遗漏）", value=True, key="enumerate")
# 检测结果存入 session_state：之后点其他按钮（如生成修改建议）重新执行脚本时，不必重新求解
if st.button("检测冲突", type="primary", key="run_check"):
    ss.report, ss.suggestions = Checker(spec).run(method=method), {}
    ss.enumerated = None
    if enumerate_ and ss.report.background.status == Status.CONSISTENT:
        from reqcheck.groundtruth import EnumerationUndetermined, minimal_conflicts

        try:
            ss.enumerated = minimal_conflicts(spec, 4)
        except EnumerationUndetermined as ex:
            ss.enumerated = str(ex)

report = ss.report
if report is None:
    st.stop()

bg = report.background
if bg.status != Status.CONSISTENT:
    st.error(f"背景一致性检查未通过：{bg.detail}")
    if bg.scene:
        st.write("示例输入：", bg.scene.py())
    st.stop()
st.success("背景一致性：通过")

# 逐个展示冲突：场景、各最小冲突子集（原文红色高亮）、区域、依赖的假设，以及生成和采用修改方案的按钮
vm = spec.var_map()
for n, c in enumerate(report.conflicts, 1):
    st.subheader(f"冲突 {n}")
    st.markdown("**场景**：" + "，".join(f"{vm[k].label} = {v}{' ' + vm[k].unit if vm[k].unit else ''}"
                                        for k, v in c.scene.py().items()))
    for k, cs in enumerate(c.sets, 1):
        box = st.container(border=True)
        box.markdown(f"**最小冲突子集 {k}**")
        for id_ in cs.ids:
            it = spec.item(id_)
            tag = "领域假设" if isinstance(it, Assumption) else (str(it.location) if it.location else "需求")
            box.markdown(f"- **{id_}**（{tag}）:red-background[{it.text}]")
        if cs.region.verified:
            box.markdown(f"冲突区域（已证实）：**{cs.region.text(spec)}**")
        else:
            box.markdown(f"冲突区域：未证实（{cs.region.reason}），仅报告上述具体场景")
        asm = [i for i in cs.ids if isinstance(spec.item(i), Assumption)]
        if asm:
            box.info(f"该冲突依赖领域假设 {'、'.join(asm)}，请结合领域知识核对 {'、'.join(asm)} 及相关需求；"
                     "工具提供候选修改方案，不自动判定错误责任。")

        key = f"{n}-{k}"  # 第 n 个冲突的第 k 个子集；用作按钮和建议缓存的键
        if box.button("生成修改建议（需要 LLM）", key=f"suggest_{key}"):
            from reqcheck.explain import explain_conflict, verify_fix
            from reqcheck.llm import LLMError, PendingLLM
            try:
                ex = explain_conflict(get_client(), spec, c.scene, cs)
                ss.suggestions[key] = (ex, [verify_fix(spec, f, c.scene, method) for f in ex.fixes])
            except PendingLLM as e:
                box.warning(pending_message(e))
            except LLMError as e:
                box.error(str(e))
        if key in ss.suggestions:
            from reqcheck.explain import apply_fix

            ex, verifs = ss.suggestions[key]
            box.markdown(f"**解释**：{ex.explanation}")
            for j, (fix, v) in enumerate(zip(ex.fixes, verifs), 1):
                box.markdown(f"**方案 {j}**：{fix.description}" + (f"  \n修改后原文：{fix.new_text}" if fix.new_text else ""))
                (box.success if v.resolves_scene and v.remaining_conflicts == 0 else box.warning)(v.summary())
                # 采用方案：把修改应用到需求模型，清空旧结果，用户再点“检测冲突”即可重新检测
                if box.button("采用此方案", key=f"apply_{key}_{j}"):
                    ss.spec, ss.report, ss.suggestions = apply_fix(spec, fix), None, {}
                    st.rerun()

# 搜索结论与提示（与 report.py 的文本报告一致）
final = report.final
if final is not None and final.status == Status.NO_CONFLICT:
    st.write("搜索结束：" + ("在已排除的冲突区域之外未发现其他冲突（不保证已找出全部冲突）。" if report.conflicts
                         else "在已形式化的需求和已确认的背景约束范围内未发现冲突。"))
elif final is not None and final.status == Status.UNKNOWN:
    st.warning(f"未能判定：{final.detail}（不能视为无冲突）")
for note in report.notes:
    st.write(note)

# 穷举结果：重点列出场景搜索没有报告的冲突子集
enumerated = ss.get("enumerated")
if isinstance(enumerated, str):
    st.warning(f"穷举未能判定：{enumerated}（不能视为无冲突）")
elif enumerated is not None:
    order = [x.id for x in [*spec.requirements, *spec.assumptions]]
    reported = {frozenset(cs.ids) for c in report.conflicts for cs in c.sets}
    missed = [f for f in enumerated if f not in reported]
    st.subheader("穷举结果")
    st.write(f"不超过 4 个条目的最小冲突子集共 {len(enumerated)} 个" +
             ("，全部已在上方报告。" if not missed else f"，其中 {len(missed)} 个未被场景搜索报告："))
    for f in missed:
        ids = sorted(f, key=order.index)
        st.markdown("- " + "；".join(f"**{i}** :red-background[{spec.item(i).text}]" for i in ids))

skipped = [r for r in spec.requirements if r.status != "formalized"] + [a for a in spec.assumptions if not a.usable]
if skipped:
    st.caption("未参与检测：" + "、".join(x.id for x in skipped))
isolated = isolated_requirements(spec)
if isolated:
    st.info("以下需求约束的输出没有被其他条目提到，不可能检测出与它们有关的冲突；如果它们与其他输出有关，请补充领域假设：\n\n" + "\n".join(
        f"- **{r.id}** {r.text}" + (f"（可能相关、但未参与检测的假设：{'、'.join(a.id for a in rel)}）" if rel else "") for r, rel in isolated))
