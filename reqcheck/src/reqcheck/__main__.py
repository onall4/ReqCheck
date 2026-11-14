"""命令行入口。

  python -m reqcheck check examples/car.json [--method cegis|quantifier]
  python -m reqcheck lint  examples/car.json     # 静态校验 + 模板复述
  python -m reqcheck schema                      # 导出需求模型的 JSON Schema（供 LLM 使用）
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
from .solve import Checker


def _load(path: str) -> Spec:
    return Spec.model_validate_json(Path(path).read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="reqcheck")
    sub = p.add_subparsers(dest="cmd", required=True)
    pc = sub.add_parser("check", help="检测需求冲突")
    pc.add_argument("spec")
    pc.add_argument("--method", choices=["cegis", "quantifier"], default="cegis")
    pc.add_argument("--timeout", type=int, default=10_000, help="单次求解超时（毫秒）")
    pl = sub.add_parser("lint", help="静态校验并输出模板复述")
    pl.add_argument("spec")
    sub.add_parser("schema", help="导出 JSON Schema")
    args = p.parse_args(argv)

    if args.cmd == "schema":
        print(json.dumps(Spec.model_json_schema(), ensure_ascii=False, indent=2))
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
