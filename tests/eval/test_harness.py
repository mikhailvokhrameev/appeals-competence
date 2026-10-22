import numpy as np
import pytest

from appeals.eval.harness import (
    HarnessError,
    HoldoutLockedError,
    config_hash,
    run_dev,
    run_holdout,
)
from appeals.models import registry
from appeals.models.trivial import AllCB


def test_run_dev_uses_only_train_ids(sample_df, sample_split, settings):
    seen = []

    class Spy(AllCB):
        def fit(self, texts, labels, meta):
            seen.append(set(meta.id))
            return self

    with registry.override("spy", Spy):
        run_dev({"method": "spy"}, sample_df, sample_split, settings)
    assert len(seen) == 3 * 2
    assert all(not s & set(sample_split.holdout_ids) for s in seen)


def test_nan_scores_rejected(sample_df, sample_split, settings):
    class Broken(AllCB):
        def predict_proba(self, texts, meta):
            return np.full(len(texts), np.nan)

    with registry.override("broken", Broken), pytest.raises(HarnessError, match="NaN"):
        run_dev({"method": "broken"}, sample_df, sample_split, settings)


def test_nan_message_has_no_ids(sample_df, sample_split, settings):
    class Broken(AllCB):
        def predict_proba(self, texts, meta):
            return np.full(len(texts), np.nan)

    with registry.override("broken", Broken), pytest.raises(HarnessError) as err:
        run_dev({"method": "broken"}, sample_df, sample_split, settings)
    assert not any(i in str(err.value) for i in sample_df.id)


def test_run_dev_oof_and_threshold(sample_df, sample_split, settings):
    dev = run_dev({"method": "all_cb"}, sample_df, sample_split, settings)
    assert list(dev.oof.columns) == ["id", "repeat", "score"]
    assert len(dev.oof) == 2 * len(sample_split.dev_ids)
    assert set(dev.oof.id) == set(sample_split.dev_ids)
    assert dev.threshold == 1.0 and dev.thresholds_by_repeat == [1.0, 1.0]
    dev_y = sample_df.set_index("id").loc[sample_split.dev_ids, "label"].astype(int)
    assert dev.dev_metrics["recall"] == 1.0
    assert dev.dev_metrics["precision"] == pytest.approx(dev_y.mean())
    assert "pr_auc" in dev.dev_metrics


def test_holdout_metrics_with_intervals(sample_df, sample_split, settings, tmp_path):
    dev = run_dev({"method": "all_cb"}, sample_df, sample_split, settings)
    res = run_holdout({"method": "all_cb"}, dev, sample_df, sample_split, settings, lock_dir=tmp_path, n_boot=200)
    assert set(res.scores.id) == set(sample_split.holdout_ids)
    for name in ("precision", "recall", "fbeta", "pr_auc"):
        est, lo, hi = res.metrics[name]
        assert lo <= est <= hi
    assert res.metrics["recall"][0] == 1.0
    assert set(res.subgroups) == {"banks", "other"}
    assert (tmp_path / f"{res.config_hash}.lock").exists()


def test_holdout_fits_on_dev_only(sample_df, sample_split, settings, tmp_path):
    seen = []

    class Spy(AllCB):
        def fit(self, texts, labels, meta):
            seen.append(set(meta.id))
            return self

    with registry.override("spy", Spy):
        dev = run_dev({"method": "spy"}, sample_df, sample_split, settings)
        seen.clear()
        run_holdout({"method": "spy"}, dev, sample_df, sample_split, settings, lock_dir=tmp_path, n_boot=50)
    assert seen == [set(sample_split.dev_ids)]


def test_holdout_locked_after_first_run(sample_df, sample_split, settings, tmp_path):
    dev = run_dev({"method": "all_cb"}, sample_df, sample_split, settings)
    run_holdout({"method": "all_cb"}, dev, sample_df, sample_split, settings, lock_dir=tmp_path, n_boot=50)
    with pytest.raises(HoldoutLockedError):
        run_holdout({"method": "all_cb"}, dev, sample_df, sample_split, settings, lock_dir=tmp_path, n_boot=50)


def test_force_overrides_lock_and_logs(sample_df, sample_split, settings, tmp_path):
    dev = run_dev({"method": "all_cb"}, sample_df, sample_split, settings)
    first = run_holdout({"method": "all_cb"}, dev, sample_df, sample_split, settings, lock_dir=tmp_path, n_boot=50)
    run_holdout({"method": "all_cb"}, dev, sample_df, sample_split, settings, lock_dir=tmp_path, n_boot=50,
                force=True)
    log = (tmp_path / "overrides.log").read_text(encoding="utf-8")
    assert first.config_hash in log and len(log.strip().splitlines()) == 1


def test_config_hash_depends_on_inputs():
    base = config_hash({"method": "all_cb"}, {}, "fp", "dh")
    assert base == config_hash({"method": "all_cb"}, {}, "fp", "dh")
    assert base != config_hash({"method": "all_cb", "c": 1}, {}, "fp", "dh")
    assert base != config_hash({"method": "all_cb"}, {"k": 1}, "fp", "dh")
    assert base != config_hash({"method": "all_cb"}, {}, "fp2", "dh")
    assert base != config_hash({"method": "all_cb"}, {}, "fp", "dh2")


def test_split_mismatch_rejected(sample_df, sample_split, settings):
    with pytest.raises(HarnessError, match="разбиени"):
        run_dev({"method": "all_cb"}, sample_df.iloc[:-1], sample_split, settings)
