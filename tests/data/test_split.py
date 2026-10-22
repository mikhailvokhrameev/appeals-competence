import json

import numpy as np
import pandas as pd
import pytest

from appeals.data.groups import near_duplicate_groups
from appeals.data.split import Split, SplitError, make_split


def _df(labels):
    n = len(labels)
    return pd.DataFrame({
        "id": [f"S{i:04d}" for i in range(n)],
        "text": [f"синтетический текст номер {i}" for i in range(n)],
        "banks": [i % 2 == 0 for i in range(n)],
        "label": pd.array(labels, dtype="Int8"),
    })


def _balanced_df(n=120, minority=0.25):
    labels = [0 if (i % 4 == 0) else 1 for i in range(n)] if minority == 0.25 else [i % 2 for i in range(n)]
    return _df(labels)


def test_groups_never_cross_split(sample_df):
    g = near_duplicate_groups(sample_df.text.tolist())
    sp = make_split(sample_df, g, n_folds=3, n_repeats=2)
    gid = dict(zip(sample_df.id, g))
    assert not {gid[i] for i in sp.holdout_ids} & {gid[i] for i in sp.dev_ids}
    for rep in sp.folds:
        for tr, va in rep:
            assert not {gid[i] for i in tr} & {gid[i] for i in va}


def test_partition_is_complete_and_disjoint(sample_df):
    g = near_duplicate_groups(sample_df.text.tolist())
    sp = make_split(sample_df, g, n_folds=3, n_repeats=2)
    assert set(sp.holdout_ids) | set(sp.dev_ids) == set(sample_df.id)
    assert not set(sp.holdout_ids) & set(sp.dev_ids)
    assert len(sp.folds) == 2
    for rep in sp.folds:
        assert len(rep) == 3
        vals = [i for _, va in rep for i in va]
        assert sorted(vals) == sorted(sp.dev_ids)
        for tr, va in rep:
            assert set(tr) | set(va) == set(sp.dev_ids) and not set(tr) & set(va)


def test_strata_balanced_in_holdout(sample_df):
    g = near_duplicate_groups(sample_df.text.tolist())
    sp = make_split(sample_df, g, n_folds=3, n_repeats=1)
    share = sample_df.set_index("id").label.eq(0)
    assert abs(share[sp.holdout_ids].mean() - share[sp.dev_ids].mean()) <= 0.1


def test_strata_balanced_in_val_folds(sample_df):
    g = near_duplicate_groups(sample_df.text.tolist())
    sp = make_split(sample_df, g, n_folds=3, n_repeats=1)
    share = sample_df.set_index("id").label.eq(0)
    for _, va in sp.folds[0]:
        assert abs(share[va].mean() - share[sp.dev_ids].mean()) <= 0.15


def test_split_is_deterministic(sample_df):
    g = near_duplicate_groups(sample_df.text.tolist())
    a = make_split(sample_df, g, n_folds=3, n_repeats=2)
    b = make_split(sample_df, g, n_folds=3, n_repeats=2)
    assert a.fingerprint() == b.fingerprint()
    c = make_split(sample_df, g, n_folds=3, n_repeats=2, seed=1)
    assert c.fingerprint() != a.fingerprint()


def test_independent_of_row_order(sample_df):
    g = near_duplicate_groups(sample_df.text.tolist())
    a = make_split(sample_df, g, n_folds=3, n_repeats=1)
    perm = np.random.default_rng(0).permutation(len(sample_df))
    b = make_split(sample_df.iloc[perm].reset_index(drop=True), g[perm], n_folds=3, n_repeats=1)
    assert a.fingerprint() == b.fingerprint()


def test_repeats_differ(sample_df):
    g = near_duplicate_groups(sample_df.text.tolist())
    sp = make_split(sample_df, g, n_folds=3, n_repeats=2)
    first = [frozenset(va) for _, va in sp.folds[0]]
    second = [frozenset(va) for _, va in sp.folds[1]]
    assert first != second


def test_params_recorded(sample_df):
    g = near_duplicate_groups(sample_df.text.tolist())
    sp = make_split(sample_df, g, n_folds=3, n_repeats=2, near_dup_threshold=0.85)
    assert sp.params["near_dup_threshold"] == 0.85
    assert sp.params["holdout_frac"] == 0.5
    assert sp.params["n_folds"] == 3 and sp.params["n_repeats"] == 2
    assert sp.seed == 20261022


def test_save_load_roundtrip(sample_df, tmp_path):
    g = near_duplicate_groups(sample_df.text.tolist())
    sp = make_split(sample_df, g, n_folds=3, n_repeats=2)
    path = tmp_path / "splits" / "main.json"
    sp.save(path)
    back = Split.load(path)
    assert back == sp
    assert back.fingerprint() == sp.fingerprint()
    assert isinstance(back.folds[0][0], tuple)
    json.loads(path.read_text(encoding="utf-8"))


def test_fingerprint_depends_on_content(sample_df):
    g = near_duplicate_groups(sample_df.text.tolist())
    sp = make_split(sample_df, g, n_folds=3, n_repeats=1)
    other = Split(sp.holdout_ids[:-1], sp.dev_ids, sp.folds, sp.seed, sp.params)
    assert other.fingerprint() != sp.fingerprint()
    assert len(sp.fingerprint()) == 64


def test_fold_without_minority_raises():
    df = _df(labels=[1] * 30 + [0] * 2)
    with pytest.raises(SplitError, match="не ЦБ") as exc:
        make_split(df, np.arange(len(df)), n_folds=5)
    assert "S00" not in str(exc.value)


def test_missing_cb_class_raises():
    df = _df(labels=[0] * 30 + [1] * 2)
    with pytest.raises(SplitError, match="«ЦБ»"):
        make_split(df, np.arange(len(df)), n_folds=5)


def test_too_few_groups_raises():
    df = _balanced_df(40)
    with pytest.raises(SplitError, match="групп"):
        make_split(df, np.zeros(len(df), dtype=int), n_folds=3)


def test_misaligned_groups_raises():
    df = _balanced_df(40)
    with pytest.raises(ValueError, match="длин"):
        make_split(df, np.arange(10))


def test_unlabeled_rows_rejected():
    df = _balanced_df(40)
    df.loc[0, "label"] = pd.NA
    with pytest.raises(ValueError, match="метк"):
        make_split(df, np.arange(len(df)))


def test_holdout_frac_gives_expected_size():
    df = _balanced_df(200, minority=0.5)
    sp = make_split(df, np.arange(len(df)), holdout_frac=0.25, n_folds=3, n_repeats=1)
    assert len(sp.holdout_ids) == 50


@pytest.mark.parametrize(
    "kwargs, match",
    [({"holdout_frac": 0}, "holdout_frac"), ({"holdout_frac": -0.5}, "holdout_frac"),
     ({"n_folds": 1}, "n_folds"), ({"n_repeats": 0}, "n_repeats")],
)
def test_bad_split_params_raise_split_error(kwargs, match):
    df = _balanced_df(40)
    with pytest.raises(SplitError, match=match):
        make_split(df, np.arange(len(df)), **kwargs)


def test_data_hash_recorded_in_params(sample_df):
    g = near_duplicate_groups(sample_df.text.tolist())
    sp = make_split(sample_df, g, n_folds=3, n_repeats=1, data_hash="dh")
    assert sp.params["data_hash"] == "dh"
    assert "data_hash" not in make_split(sample_df, g, n_folds=3, n_repeats=1).params
