from pathlib import Path

import pytest

from appeals.config import Settings
from appeals.data.groups import near_duplicate_groups
from appeals.data.labels import LabelRule
from appeals.data.load import load_labeled
from appeals.data.split import make_split

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "synthetic-sample"


@pytest.fixture
def sample_dir() -> Path:
    return SAMPLE_DIR


@pytest.fixture
def sample_df(sample_dir):
    rule = LabelRule.from_yaml(sample_dir / "label_rule.yaml")
    return load_labeled([sample_dir / "banks.jsonl", sample_dir / "other.jsonl"], rule)


@pytest.fixture
def sample_split(sample_df):
    groups = near_duplicate_groups(sample_df.text.tolist())
    return make_split(sample_df, groups, holdout_frac=0.5, n_folds=3, n_repeats=2)


@pytest.fixture
def settings(tmp_path) -> Settings:
    """Настройки без чтения .env разработчика: всё — во временном каталоге."""
    return Settings(data_dir=tmp_path / "data", cache_dir=tmp_path / "cache")
