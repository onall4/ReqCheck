"""用 Streamlit 的 AppTest 无界面地运行界面（只走不需要 API 的路径）。"""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "src" / "reqcheck" / "app.py")


def _text(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown) + "\n".join(s.value for s in at.success)


def test_load_example_and_check():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    at.selectbox(key="example").set_value("car.json")
    at.button(key="load_example").click().run()
    assert not at.exception
    at.button(key="run_check").click().run()
    assert not at.exception
    text = _text(at)
    assert "背景一致性：通过" in text
    assert "冲突区域（已证实）" in text
    assert "R1" in text and "A1" in text


def test_confirming_inferred_assumption_changes_result():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.selectbox(key="example").set_value("car_extended.json")
    at.button(key="load_example").click().run()
    at.checkbox(key="confirm_A2").check().run()
    at.button(key="run_check").click().run()
    assert not at.exception
    assert "- **A2**（领域假设）" in _text(at)  # A2 出现在冲突子集中


def test_enumeration_shows_conflicts_missed_by_scene_search():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.selectbox(key="example").set_value("car_extended.json")
    at.button(key="load_example").click().run()
    assert at.checkbox(key="enumerate").value is True
    at.button(key="run_check").click().run()
    assert not at.exception
    text = _text(at)
    assert "穷举结果" in "\n".join(h.value for h in at.subheader)
    assert "未被场景搜索报告" in text and "**R3**" in text  # {R2, R3} 被场景搜索遗漏
