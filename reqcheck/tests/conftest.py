from pathlib import Path

import pytest

from reqcheck.model import Spec

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def load(name: str) -> Spec:
    return Spec.model_validate_json((EXAMPLES / name).read_text(encoding="utf-8"))


@pytest.fixture
def car() -> Spec:
    return load("car.json")


@pytest.fixture
def car_ext() -> Spec:
    return load("car_extended.json")
