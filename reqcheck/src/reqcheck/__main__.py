"""命令行入口。

  python -m reqcheck analyze examples/car.md --out out/     # 从自然语言文档开始
  python -m reqcheck queue list | show KEY | answer KEY FILE  # 待回答队列（由 Claude Code 子会话充当 LLM）
  python -m reqcheck check   out/spec.json [--suggest]      # 在需求模型上检测冲突
  python -m reqcheck lint    examples/car.json              # 静态校验 + 模板复述
  python -m reqcheck schema                                 # 导出需求模型的 JSON Schema
"""

# 文件名 __main__.py 的作用：执行 `python -m reqcheck ...` 时运行的就是这个文件（最后一行调用 main()）。
# 命令行用标准库 argparse 解析：每个子命令（analyze、check……）对应一个 sub.add_parser。
# 阅读顺序建议从 _main() 开始：先看参数定义，再看各子命令的分支。

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .check import check_spec
from .model import Spec
from .render import boundary_notes, paraphrase
from .report import render_report
from .solve import Checker, Status


def _load(path: str) -> Spec:
    # 读取 spec.json 并按元模型校验（格式不对会直接报错）
    return Spec.model_validate_json(Path(path).read_text(encoding="utf-8"))


# 各 LLM 来源的默认模型
DEFAULT_MODELS = {"claude-api": "claude-opus-5-5", "deepseek": "deepseek-flash"}


def _client(args):
    # 按 --llm 参数构造 LLM 客户端。直接调用 API 的客户端默认再包一层磁盘缓存；
    # 队列模式自带缓存（答案就存在缓存目录里），不需要再包
    from .llm import AnthropicClient, CachedClient, DeepSeekClient, QueueClient

    if args.llm == "queue":
        return QueueClient(args.cache_dir)
    model = args.model or DEFAULT_MODELS[args.llm]
    if args.llm == "deepseek":
        inner = DeepSeekClient(model=model)
    else:
        inner = AnthropicClient(model=model, effort=args.effort)
    return inner if args.no_cache else CachedClient(inner, args.cache_dir)


# 退出码 3 表示“有请求等待外部作答”，与 0（成功）、1（校验失败）、2（LLM 调用失败）区分开，
# 便于脚本判断是否需要作答后重跑
PENDING_EXIT = 3


def _report_pending(ex, cache_dir: str) -> int:
    print(f"有 {len(set(ex.keys))} 个 LLM 请求等待回答（{cache_dir}/pending/）。"
          f"作答后重新运行同一命令。查看：python -m reqcheck queue list", file=sys.stderr)
    return PENDING_EXIT


def _add_llm_args(p: argparse.ArgumentParser) -> None:
    # 几个子命令共用的 LLM 相关参数
    p.add_argument("--llm", choices=["queue", "deepseek", "claude-api"], default="queue",
                   help="queue：请求写入待回答队列，由外部（如 Claude Code 子会话）作答；"
                        "deepseek：调用 DeepSeek API（需要 DEEPSEEK_API_KEY）；claude-api：调用 Claude API")
    p.add_argument("--model", default=None,
                   help="模型名，默认 deepseek 为 deepseek-flash，claude-api 为 claude-opus-5-5")
    p.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"],
                   help="仅 claude-api 使用")
    p.add_argument("--cache-dir", default=".cache/llm", help="LLM 请求与响应的缓存目录")
    p.add_argument("--no-cache", action="store_true")


def _print_suggestions(spec: Spec, report, client, method: str) -> None:
    # --suggest：对每个最小冲突子集请 LLM 给出解释和方案，再逐个方案用求解器验证并打印结果
    from .explain import explain_conflict, verify_fix
    from .llm import LLMError, PendingLLM

    for n, c in enumerate(report.conflicts, 1):
        for cs in c.sets:
            print(f"\n=== 冲突 {n}（{', '.join(cs.ids)}）的候选修改方案 ===")
            try:
                ex = explain_conflict(client, spec, c.scene, cs)
            except PendingLLM as e:
                print(f"修改方案的请求已进入待回答队列（{len(e.keys)} 个），作答后重新运行。")
                continue
            except LLMError as e:
                print(f"生成失败：{e}")
                continue
            print(f"解释：{ex.explanation}")
            for k, fix in enumerate(ex.fixes, 1):
                v = verify_fix(spec, fix, c.scene, method)
                print(f"  方案 {k}：{fix.description}")
                if fix.new_text:
                    print(f"    修改后原文：{fix.new_text}")
                print(f"    验证：{v.summary()}")


def _print_enumeration(spec: Spec, report, size: int) -> None:
    # 另外穷举小规模冲突子集，并标出场景搜索没有报告的那些（继续搜索可能漏报）
    from .groundtruth import EnumerationUndetermined, minimal_conflicts
    from .solve import Status

    if not size or report.background.status != Status.CONSISTENT:
        return
    try:
        found = minimal_conflicts(spec, size)
    except EnumerationUndetermined as ex:
        print(f"\n穷举未能判定：{ex}（不能视为无冲突）")
        return
    reported = {frozenset(cs.ids) for c in report.conflicts for cs in c.sets}
    order = [x.id for x in [*spec.requirements, *spec.assumptions]]
    print(f"\n穷举不超过 {size} 个条目的最小冲突子集：共 {len(found)} 个")
    for f in found:
        mark = "" if f in reported else "（场景搜索未报告）"
        print(f"  - {', '.join(sorted(f, key=order.index))}{mark}")


def _queue(args, p) -> int:
    # queue 子命令：外部作答者用它查看和回答待回答队列中的请求
    #   list          列出请求；show KEY 查看某个请求的完整提示词
    #   answer KEY F  用文件 F 的内容回答一个请求
    #   dump          按系统提示分组导出全部请求，便于批量作答
    #   answer-batch  从 JSONL 文件批量写回答案
    from .llm import QueueClient

    q = QueueClient(args.cache_dir)
    prefixes = [t for t in args.tags.split(",") if t]
    items = [r for r in q.pending() if not prefixes or any(r["tag"].startswith(t) for t in prefixes)]
    if args.action == "list":
        for r in items:
            print(f"{r['key']}  {r['tag']}  sample={r['sample']}")
        print(f"共 {len(items)} 个待回答请求")
        return 0
    if args.action == "dump":
        # 相同的系统提示只输出一次，便于作答者批量阅读
        groups: dict[str, list[dict]] = {}
        for r in items:
            groups.setdefault(r["system"], []).append(r)
        lines = [f"# 待回答请求（{len(items)} 个，{len(groups)} 种系统提示）", "",
                 "回答写成 JSONL：每行 {\"key\": KEY, \"json\": 回答的 JSON 对象}，"
                 "或 {\"key\": KEY, \"text\": 回答原文}；然后运行 queue answer-batch 文件名。", ""]
        for n, (system, rs) in enumerate(groups.items(), 1):
            lines += [f"## 系统提示 {n}", "", "````text", system, "````", ""]
            for r in rs:
                lines += [f"### KEY {r['key']}（{r['tag']}，sample={r['sample']}，使用系统提示 {n}）", "",
                          "````text", r["user"], "````", ""]
        text = "\n".join(lines)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(text, encoding="utf-8")
            print(f"已导出 {len(items)} 个请求到 {args.out}")
        else:
            print(text)
        return 0
    if not args.key:
        p.error("需要提供 KEY 或文件")
    if args.action == "show":
        r = next((x for x in q.pending() if x["key"] == args.key), None)
        if r is None:
            print(f"待回答队列中没有 {args.key}", file=sys.stderr)
            return 1
        print(f"===== SYSTEM =====\n{r['system']}\n\n===== USER =====\n{r['user']}")
        return 0
    if args.action == "answer-batch":
        done, errors = 0, []
        for no, line in enumerate(Path(args.key).read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                text = rec["text"] if "text" in rec else json.dumps(rec["json"], ensure_ascii=False)
                q.answer(rec["key"], text)
                done += 1
            except (ValueError, KeyError) as ex:
                errors.append(f"第 {no} 行：{ex}")
        print(f"已写入 {done} 个回答" + (f"；{len(errors)} 行失败：" + "；".join(errors) if errors else ""))
        return 1 if errors else 0
    if not args.file:
        p.error("answer 需要提供回答文件")
    q.answer(args.key, Path(args.file).read_text(encoding="utf-8"))
    print(f"已写入回答 {args.key}")
    return 0


def _eval(args) -> int:
    # eval 子命令：validate 用穷举检查数据集的标注真值是否正确；run 运行各被评估系统并输出报告
    from .evaluation import load_dataset, render_markdown, run, save_results, validate_case

    cases = load_dataset(args.dataset)
    if args.action == "validate":
        ok = True
        for c in cases:
            missing, extra = validate_case(c, args.max_size)
            state = "通过" if not missing and not extra else "不一致"
            ok &= state == "通过"
            print(f"{c.name}：{len(c.conflicts)} 个标注冲突，穷举（≤ {args.max_size} 个条目）{state}"
                  + (f"；标注但不冲突 {[sorted(m) for m in missing]}" if missing else "")
                  + (f"；冲突但未标注 {[sorted(e) for e in extra]}" if extra else ""))
        return 0 if ok else 1
    systems = [s for s in args.systems.split(",") if s]
    # solver-on-gold 直接在人工标注的标准需求模型上求解，不需要 LLM
    needs_llm = any(s != "solver-on-gold" for s in systems)
    client = _client(args) if needs_llm else None
    results, pending = run(cases, systems, client, samples=args.samples,
                           progress=lambda m: print(f"[{m}]", file=sys.stderr))
    save_results(results, cases, args.out)
    print(render_markdown(cases, results))
    print(f"\n结果已保存到 {args.out}/report.md 和 results.json")
    if pending:
        print(f"\n有 {len(set(pending))} 个 LLM 请求等待回答，相关系统的结果尚未产生。"
              f"作答后重新运行同一命令。", file=sys.stderr)
        return PENDING_EXIT
    return 0


def main(argv: list[str] | None = None) -> int:
    from .llm import LLMError

    try:
        return _main(argv)
    except LLMError as ex:  # 如缺少 API 密钥：给出提示而不是调用栈
        print(f"LLM 调用失败：{ex}", file=sys.stderr)
        return 2


def _main(argv: list[str] | None = None) -> int:
    # Windows 终端默认编码可能不是 UTF-8，打印中文会出错，所以统一改为 UTF-8
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    # ---- 定义命令行参数
    p = argparse.ArgumentParser(prog="reqcheck")
    sub = p.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("analyze", help="从自然语言需求文档生成需求模型并检测冲突")
    pa.add_argument("doc")
    pa.add_argument("--out", default="out", help="输出目录（spec.json、analysis.json）")
    pa.add_argument("--samples", type=int, default=3, help="每条需求的翻译采样次数（用于等价性检查）")
    pa.add_argument("--no-tests", action="store_true", help="不生成独立测试用例")
    pa.add_argument("--no-term-review", action="store_true", help="跳过术语复核")
    pa.add_argument("--no-term-repair", action="store_true", help="形式化暴露术语表缺陷时不修补")
    pa.add_argument("--confirm-inferred", action="store_true", help="确认全部推测假设（默认不使用）")
    pa.add_argument("--suggest", action="store_true", help="为每个冲突生成并验证修改方案")
    pa.add_argument("--method", choices=["cegis", "quantifier"], default="cegis")
    _add_llm_args(pa)

    pc = sub.add_parser("check", help="在需求模型上检测冲突")
    pc.add_argument("spec")
    pc.add_argument("--method", choices=["cegis", "quantifier"], default="cegis")
    pc.add_argument("--timeout", type=int, default=10_000, help="单次求解超时（毫秒）")
    pc.add_argument("--suggest", action="store_true", help="为每个冲突生成并验证修改方案（需要 LLM）")
    pc.add_argument("--enumerate", type=int, nargs="?", const=4, default=4, metavar="N",
                    help="另外穷举不超过 N 个条目（默认 4，0 为关闭）的全部最小冲突子集，弥补场景搜索的遗漏")
    _add_llm_args(pc)

    pl = sub.add_parser("lint", help="静态校验并输出模板复述")
    pl.add_argument("spec")
    sub.add_parser("schema", help="导出 JSON Schema")

    pq = sub.add_parser("queue", help="查看、回答待回答队列中的 LLM 请求")
    pq.add_argument("action", choices=["list", "show", "answer", "dump", "answer-batch"])
    pq.add_argument("key", nargs="?", help="show / answer：请求的 KEY；answer-batch：JSONL 文件")
    pq.add_argument("file", nargs="?", help="answer：包含回答原文的文件")
    pq.add_argument("--tags", default="", help="只处理 tag 以这些前缀开头的请求，逗号分隔，如 terms,formalize")
    pq.add_argument("--out", default=None, help="dump：输出文件（默认打印）")
    pq.add_argument("--cache-dir", default=".cache/llm")

    pe = sub.add_parser("eval", help="评估：校验数据集真值、运行被评估的系统")
    pe.add_argument("action", choices=["validate", "run"])
    pe.add_argument("--dataset", default="datasets/v1")
    pe.add_argument("--systems", default="reqcheck,reqcheck-enum,sat-only,solver-on-gold,llm-doc",
                    help="逗号分隔：reqcheck, reqcheck-enum, sat-only, solver-on-gold, llm-doc, llm-pair")
    pe.add_argument("--samples", type=int, default=3)
    pe.add_argument("--max-size", type=int, default=5, help="validate：穷举的最大子集规模")
    pe.add_argument("--out", default="out/eval")
    _add_llm_args(pe)
    args = p.parse_args(argv)

    # ---- 按子命令分派
    if args.cmd == "queue":
        return _queue(args, p)
    if args.cmd == "eval":
        return _eval(args)

    if args.cmd == "schema":
        print(json.dumps(Spec.model_json_schema(), ensure_ascii=False, indent=2))
        return 0

    # analyze：从自然语言文档出发，跑完 M1–M4，保存需求模型，打印核对信息，再直接做冲突检测
    if args.cmd == "analyze":
        from .llm import LLMError, PendingLLM
        from .pipeline import analyze

        try:
            client = _client(args)
            a = analyze(Path(args.doc).read_text(encoding="utf-8"), client, samples=args.samples,
                        tests=not args.no_tests, term_review=not args.no_term_review,
                        term_repair=not args.no_term_repair,
                        progress=lambda m: print(f"[{m}]", file=sys.stderr))
        except PendingLLM as ex:
            return _report_pending(ex, args.cache_dir)
        except LLMError as ex:
            print(f"分析失败：{ex}", file=sys.stderr)
            return 2
        spec = a.spec
        # 推测假设默认不参与求解；--confirm-inferred 表示用户一次性确认全部推测假设
        if args.confirm_inferred:
            spec = spec.model_copy(update={"assumptions": [
                x.model_copy(update={"confirmed": True}) for x in spec.assumptions]})
            a.spec = spec
        a.save(args.out)
        print(f"需求模型已保存到 {Path(args.out) / 'spec.json'}，可人工核对修改后用 check 命令重新检测。\n")
        print("== 术语表 ==")
        for v in spec.variables:
            extra = f" {v.enum_values}" if v.enum_values else (f" {v.range} {v.unit or ''}" if v.range else "")
            print(f"  {v.label}  {v.kind}/{v.type}{extra}")
        print("\n== 需求核对 ==")
        for r in spec.requirements:
            chk = a.checks[r.id]
            print(f"{r.id}  原文：{r.text}")
            print(f"     复述：{chk.paraphrase}" if r.status == "formalized" else f"     状态：{r.status} {r.issues}")
            if r.status == "formalized":
                for b in boundary_notes(r, spec):
                    print(f"     边界：{b}")
            for f in chk.flags:
                print(f"     ⚠ {f}")
        for a_ in spec.assumptions:
            state = "可用" if a_.usable else ("未形式化" if a_.expr is None else "推测，未确认")
            print(f"{a_.id}  领域假设（{state}）：{a_.text}")
        for note in a.notes:
            print(f"注意：{note}")
        print("\n== 冲突检测 ==")
        report = Checker(spec).run(method=args.method)
        print(render_report(report, spec))
        _print_enumeration(spec, report, 4)
        if args.suggest and report.conflicts:
            _print_suggestions(spec, report, client, args.method)
        return 0

    # 以下是 lint 与 check：输入已经是需求模型（spec.json），不需要 LLM。先做静态校验，不通过就不往下走
    spec = _load(args.spec)
    issues = check_spec(spec)
    if issues:
        print("静态校验发现问题：")
        for i in issues:
            print(f"  {i}")
        return 1

    if args.cmd == "lint":
        print("静态校验：通过\n")
        for r in spec.formalized():
            print(f"{r.id}  原文：{r.text}")
            print(f"     复述：{paraphrase(r, spec)}")
            for b in boundary_notes(r, spec):
                print(f"     边界：{b}")
        return 0

    # check：冲突检测
    report = Checker(spec, timeout_ms=args.timeout).run(method=args.method)
    print(render_report(report, spec))
    _print_enumeration(spec, report, args.enumerate)
    if args.suggest and report.conflicts and report.background.status == Status.CONSISTENT:
        _print_suggestions(spec, report, _client(args), args.method)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
