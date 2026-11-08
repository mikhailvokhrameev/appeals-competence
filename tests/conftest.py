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


@pytest.fixture
def comparison_inputs(tmp_path, sample_df, sample_split):
    import numpy as np
    import pandas as pd
    from appeals.data.load import data_hash
    from appeals.eval.results import write_results

    root = tmp_path / 'exp1'
    scores = {}
    labels = sample_df.set_index('id').loc[sample_split.holdout_ids, 'label'].to_numpy()
    for name, p in [('accurate', np.where(labels == 1, .9, .1)), ('baseline', np.ones(len(labels)))]:
        write_results(root / name / 'holdout', {
            'stage': 'holdout', 'method': name, 'threshold': .5,
            'metrics': {}, 'subgroups': {},
            'manifest': {'data_hash': data_hash(sample_df), 'split_fingerprint': sample_split.fingerprint(),
                         'beta': .5, 'seed': sample_split.seed, 'config_hash': name,
                         'data_source': 'synthetic', 'cost_per_item': {'seconds': .01, 'tokens_in': 10., 'tokens_out': 1.}},
        }, sample_df)
        scores[name] = pd.DataFrame({'id': sample_split.holdout_ids, 'score': p})
    return root, scores, sample_df, sample_split


@pytest.fixture
def exp1_synthetic_run(comparison_inputs):
    from appeals.experiments.exp1 import compare

    root, scores, df, split = comparison_inputs
    compare(root, scores, df, split, n_boot=20)
    return root
