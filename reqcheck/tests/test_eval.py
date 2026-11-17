import json
from pathlib import Path

import pytest

from reqcheck.__main__ import main
from reqcheck.evaluation import (Score, load_dataset, predict_enumeration, predict_sat_only, predict_scene_search,
                                 render_markdown, run, score, validate_case)

DATASET = Path(__file__).resolve().parent.parent / "datasets" / "v1"


@pytest.fixture(scope="module")
def cases():
    return load_dataset(DATASET)


def test_dataset_ground_truth_is_exact(cases):
    """标注的冲突必须与标准需求模型穷举出的最小冲突子集完全一致。"""
    assert [c.name for c in cases] == ["elevator", "smarthome", "vehicle"]
    for c in cases:
        assert validate_case(c, max_size=4) == ([], [])


def test_score():
    a, b, c = frozenset("a"), frozenset("b"), frozenset("c")
    s = score({a, b}, {b, c})
    assert (s.tp, s.fp, s.fn) == (1, 1, 1) and s.precision == s.recall == s.f1 == 0.5
    assert (Score(0, 0, 0)).precision == 1.0
    assert (s + s).tp == 2


def test_systems_on_gold_models(cases):
    for c in cases:
        assert predict_enumeration(c, c.gold_spec) == set(c.conflicts)  # 穷举：完整
        assert predict_sat_only(c, c.gold_spec) == set()  # 整体可满足：消融版报告“无冲突”
    vehicle = next(c for c in cases if c.name == "vehicle")
    missed = set(vehicle.conflicts) - predict_scene_search(vehicle, vehicle.gold_spec)
    assert missed == {frozenset({"R2", "R4"})}  # 继续搜索的已知限制（报告 3.5 节）


def test_run_and_report(cases):
    results, pending = run(cases, ["solver-on-gold"], client=None)
    assert pending == [] and len(results) == 3
    md = render_markdown(cases, results)
    assert "参考：标准需求模型 + 场景搜索" in md and "误报的干扰项" in md


def test_queue_dump_and_answer_batch(tmp_path, capsys):
    from reqcheck.llm import PendingLLM, QueueClient

    q = QueueClient(tmp_path)
    for tag, user in [("terms", "u1"), ("formalize:R1", "u2"), ("formalize:R2", "u3")]:
        with pytest.raises(PendingLLM):
            q.complete(system="S-" + tag.split(":")[0], user=user, tag=tag)
    out = tmp_path / "batch.md"
    assert main(["queue", "dump", "--tags", "formalize", "--out", str(out), "--cache-dir", str(tmp_path)]) == 0
    text = out.read_text(encoding="utf-8")
    assert text.count("## 系统提示") == 1 and text.count("### KEY") == 2 and "S-terms" not in text

    keys = [r["key"] for r in q.pending() if r["tag"].startswith("formalize")]
    lines = [json.dumps({"key": keys[0], "json": {"ok": 1}}), json.dumps({"key": keys[1], "text": "raw"})]
    (tmp_path / "a.jsonl").write_text("\n".join(lines), encoding="utf-8")
    assert main(["queue", "answer-batch", str(tmp_path / "a.jsonl"), "--cache-dir", str(tmp_path)]) == 0
    assert [r["tag"] for r in q.pending()] == ["terms"]
    assert q.complete(system="S-formalize", user="u2", tag="formalize:R1") in ('{"ok": 1}', "raw")


def test_score_lenient():
    from reqcheck.evaluation import score_lenient

    gold = {frozenset({"R1", "R2", "R3"}), frozenset({"R4", "R5"})}
    pred = {frozenset({"R1", "R2"}), frozenset({"R7", "R8"})}  # 部分命中一个、完全错一个
    s = score_lenient(pred, gold)
    assert (s.pred_hit, s.n_pred, s.gold_hit, s.n_gold) == (1, 2, 1, 2)
    assert s.precision == s.recall == 0.5
    assert score_lenient({frozenset({"R1"})}, gold).gold_hit == 0  # Jaccard 1/3 < 0.5


def test_dataset_v2_ground_truth_is_exact():
    """数据集 v2（长推理链）：含 4 个条目的冲突，穷举到 5 个条目核对。"""
    cases = load_dataset(DATASET.parent / "v2")
    assert [c.name for c in cases] == ["infusion", "train_door"]
    for c in cases:
        assert validate_case(c, max_size=5) == ([], [])
    assert sum(len(g) == 4 for c in cases for g in c.conflicts) == 5


def test_connectivity_pruning_matches_unpruned(car_ext):
    """剪枝前后的穷举结果一致（在小模型上与不剪枝的朴素枚举对照）。"""
    from itertools import combinations

    from reqcheck.groundtruth import is_conflicting, minimal_conflicts

    items = [r.id for r in car_ext.formalized()] + [a.id for a in car_ext.usable_assumptions() if a.scope != "env"]
    naive = []
    for k in range(1, 5):
        for combo in combinations(items, k):
            s = frozenset(combo)
            if not any(f <= s for f in naive) and is_conflicting(car_ext, set(s)):
                naive.append(s)
    assert set(minimal_conflicts(car_ext, 4)) == set(naive)
