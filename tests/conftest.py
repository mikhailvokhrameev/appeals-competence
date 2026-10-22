from pathlib import Path

import pytest

from appeals.data.labels import LabelRule
from appeals.data.load import load_labeled

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "synthetic-sample"


@pytest.fixture
def sample_dir() -> Path:
    return SAMPLE_DIR


@pytest.fixture
def sample_df(sample_dir):
    rule = LabelRule.from_yaml(sample_dir / "label_rule.yaml")
    return load_labeled([sample_dir / "banks.jsonl", sample_dir / "other.jsonl"], rule)
