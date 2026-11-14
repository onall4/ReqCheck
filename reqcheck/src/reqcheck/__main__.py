"""命令行入口。

  python -m reqcheck analyze examples/car.md --out out/     # 从自然语言文档开始（需要 Claude API）
  python -m reqcheck check   out/spec.json [--suggest]      # 在需求模型上检测冲突
  python -m reqcheck lint    examples/car.json              # 静态校验 + 模板复述
  python -m reqcheck schema                                 # 导出需求模型的 JSON Schema
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .check import check_spec
from .model import Spec
from .render import paraphrase
from .report import render_report
from .solve import Checker, Status


def _load(path: str) -> Spec:
    return Spec.model_validate_json(Path(path).read_text(encoding="utf-8"))


def _client(args):
    from .llm import AnthropicClient, CachedClient

    inner = AnthropicClient(model=args.model, effort=args.effort)
    return inner if args.no_cache else CachedClient(inner, args.cache_dir)


def _add_llm_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--cache-dir", default=".cache/llm", help="LLM 请求与响应的缓存目录")
    p.add_argument("--no-cache", action="store_true")


def _print_suggestions(spec: Spec, report, client, method: str) -> None:
    from .explain import explain_conflict, verify_fix
    from .llm import LLMError

    for n, c in enumerate(report.conflicts, 1):
        for cs in c.sets:
            print(f"\n=== 冲突 {n}（{', '.join(cs.ids)}）的候选修改方案 ===")
            try:
                ex = explain_conflict(client, spec, c.scene, cs)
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


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="reqcheck")
    sub = p.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("analyze", help="从自然语言需求文档生成需求模型并检测冲突")
    pa.add_argument("doc")
    pa.add_argument("--out", default="out", help="输出目录（spec.json、analysis.json）")
    pa.add_argument("--samples", type=int, default=3, help="每条需求的翻译采样次数（用于等价性检查）")
    pa.add_argument("--no-tests", action="store_true", help="不生成独立测试用例")
    pa.add_argument("--confirm-inferred", action="store_true", help="确认全部推测假设（默认不使用）")
    pa.add_argument("--suggest", action="store_true", help="为每个冲突生成并验证修改方案")
    pa.add_argument("--method", choices=["cegis", "quantifier"], default="cegis")
    _add_llm_args(pa)

    pc = sub.add_parser("check", help="在需求模型上检测冲突")
    pc.add_argument("spec")
    pc.add_argument("--method", choices=["cegis", "quantifier"], default="cegis")
    pc.add_argument("--timeout", type=int, default=10_000, help="单次求解超时（毫秒）")
    pc.add_argument("--suggest", action="store_true", help="为每个冲突生成并验证修改方案（需要 Claude API）")
    _add_llm_args(pc)

    pl = sub.add_parser("lint", help="静态校验并输出模板复述")
    pl.add_argument("spec")
    sub.add_parser("schema", help="导出 JSON Schema")
    args = p.parse_args(argv)

    if args.cmd == "schema":
        print(json.dumps(Spec.model_json_schema(), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "analyze":
        from .llm import LLMError
        from .pipeline import analyze

        client = _client(args)
        try:
            a = analyze(Path(args.doc).read_text(encoding="utf-8"), client, samples=args.samples,
                        tests=not args.no_tests, progress=lambda m: print(f"[{m}]", file=sys.stderr))
        except LLMError as ex:
            print(f"分析失败：{ex}", file=sys.stderr)
            return 2
        spec = a.spec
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
        if args.suggest and report.conflicts:
            _print_suggestions(spec, report, client, args.method)
        return 0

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
        return 0

    report = Checker(spec, timeout_ms=args.timeout).run(method=args.method)
    print(render_report(report, spec))
    if args.suggest and report.conflicts and report.background.status == Status.CONSISTENT:
        _print_suggestions(spec, report, _client(args), args.method)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
