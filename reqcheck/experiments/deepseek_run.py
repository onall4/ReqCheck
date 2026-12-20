"""用 DeepSeek 重跑评估：每个用例一个进程，回答与用量缓存在 .cache/llm-deepseek/。

运行：PYTHONPATH=src python experiments/deepseek_run.py DATASET SYSTEMS OUT [--thinking] [--round N] [--rules old]
      DATASET 为 datasets/ 下的目录名，或 car（只跑 examples/car.md 的流水线，用于试跑）
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from reqcheck.evaluation import load_dataset, render_markdown, run, save_results
from reqcheck.llm import CachedClient, DeepSeekClient
from reqcheck.pipeline import analyze

ROOT = Path(__file__).resolve().parents[1]


def client(thinking, rnd=1):
    # 每一轮用单独的缓存目录，使各轮的回答相互独立
    name = "llm-deepseek" if rnd == 1 else f"llm-deepseek-r{rnd}"
    return CachedClient(DeepSeekClient(thinking=thinking), ROOT / ".cache" / name)


def job(args):
    path, name, system, thinking, rnd, rules, tests = args
    if rules == "old":
        import legacy_rules  # noqa: F401
    case = next(c for c in load_dataset(path) if c.name == name)
    try:
        return run([case], [system], client(thinking, rnd), tests=tests)[0], None
    except Exception as ex:  # 单个系统失败不影响其他系统，失败原因写进输出
        return [], f"{name} / {system}：{type(ex).__name__}: {ex}"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("systems", nargs="?", default="")
    p.add_argument("out", nargs="?", default="")
    p.add_argument("--thinking", action="store_true")
    p.add_argument("--round", type=int, default=1)
    p.add_argument("--rules", choices=["old", "new"], default="new")
    p.add_argument("--no-tests", action="store_true", help="不生成测试用例（不影响检测结果）")
    a = p.parse_args()
    if a.dataset == "car":
        r = analyze((ROOT / "examples" / "car.md").read_text(encoding="utf-8"), client(a.thinking, a.round))
        print(r.terms.model_dump_json(indent=1, exclude_none=True))
        for k, c in r.checks.items():
            print(k, c.paraphrase, "| 用例", len(c.tests), "| 警告", c.flags)
        print("备注", r.notes)
        return
    path = ROOT / "datasets" / a.dataset
    cases = load_dataset(path)
    systems = a.systems.split(",")
    # 先单独跑一遍流水线填好缓存，依赖它的几个系统再并行，避免重复请求
    results, errors = [], []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for stage in ([s for s in systems if s == "reqcheck"], [s for s in systems if s != "reqcheck"]):
            for res, err in ex.map(job, [(path, c.name, s, a.thinking, a.round, a.rules, not a.no_tests) for c in cases for s in stage]):
                results += res
                errors += [err] if err else []
    out = ROOT / "results" / a.out
    save_results(results, cases, out)
    print(render_markdown(cases, results))
    print("\n失败：", errors or "无")


if __name__ == "__main__":
    main()
