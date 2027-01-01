import json

import numpy as np
import pytest

from appeals.data.load import data_hash
from appeals.eval.harness import (
    HarnessError,
    HoldoutLockedError,
    check_holdout_lock,
    config_hash,
    prepare_holdout,
    run_dev,
    run_holdout,
    select_band,
    set_lock_status,
)
from appeals.models import registry
from appeals.models.trivial import AllCB


def test_run_dev_uses_only_train_ids(sample_df, sample_split, settings):
    seen = []

    class Spy(AllCB):
        def fit(self, texts, labels, meta):
            assert meta is None
            seen.append(set(texts))
            return self

        def predict_proba(self, texts, meta):
            assert meta is None
            return super().predict_proba(texts, meta)

    with registry.override("spy", Spy):
        run_dev({"method": "spy"}, sample_df, sample_split, settings)
    assert len(seen) == 3 * 2 + 1
    by_id = sample_df.set_index("id").text
    assert seen[-1] == set(by_id.loc[sample_split.dev_ids])
    assert all(not s & set(by_id.loc[sample_split.holdout_ids]) for s in seen)


def test_service_fields_do_not_change_model_inputs(sample_df, sample_split, settings):
    calls = []

    class Spy(AllCB):
        def fit(self, texts, labels, meta):
            calls.append((tuple(texts), meta))
            return self

        def predict_proba(self, texts, meta):
            calls.append((tuple(texts), meta))
            return super().predict_proba(texts, meta)

    changed = sample_df.assign(category="SYN-NEW", banks=False, registry="SYN-ORG",
                               outcome_code="SYN-MIXED")
    with registry.override("spy", Spy):
        run_dev({"method": "spy"}, sample_df, sample_split, settings)
        original = calls.copy()
        calls.clear()
        run_dev({"method": "spy"}, changed, sample_split, settings)
    assert all(meta is None for _, meta in calls)
    assert calls == original


def test_dev_refuses_mixed_frozen_scoring(sample_df, sample_split, settings):
    count = 0

    class Mixed(AllCB):
        def __init__(self, **kwargs):
            nonlocal count
            count += 1
            self.mode = 'votes' if count == 1 else 'logprobs'
            super().__init__()

        def frozen_state(self):
            return {'scoring': self.mode}

    with registry.override('mixed', Mixed), pytest.raises(HarnessError, match='фолда'):
        run_dev({'method': 'mixed'}, sample_df, sample_split, settings)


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
    assert dev.threshold is None and dev.thresholds_by_repeat == []
    dev_y = sample_df.set_index("id").loc[sample_split.dev_ids, "label"].astype(int)
    assert dev.dev_metrics["recall"] == 1.0
    assert dev.dev_metrics["precision"] == pytest.approx(dev_y.mean())
    assert "average_precision" in dev.dev_metrics


def test_holdout_metrics_with_intervals(sample_df, sample_split, settings, tmp_path):
    dev = run_dev({"method": "all_cb"}, sample_df, sample_split, settings, n_boot=200)
    res = run_holdout({"method": "all_cb"}, dev, sample_df, sample_split, settings, lock_dir=tmp_path, n_boot=200)
    assert set(res.scores.id) == set(sample_split.holdout_ids)
    for name in ("precision", "recall", "fbeta", "average_precision"):
        est, lo, hi = res.metrics[name]
        assert lo <= est <= hi
    assert res.metrics["recall"][0] == 1.0
    assert set(res.subgroups) == {"banks", "other"}
    assert (tmp_path / f"{res.config_hash}.lock").exists()


def test_holdout_restores_without_fit(sample_df, sample_split, settings, tmp_path):
    seen = []

    class Spy(AllCB):
        def fit(self, texts, labels, meta):
            assert meta is None
            seen.append(set(texts))
            return self

        def predict_proba(self, texts, meta):
            assert meta is None
            return super().predict_proba(texts, meta)

    with registry.override("spy", Spy):
        dev = run_dev({"method": "spy"}, sample_df, sample_split, settings, n_boot=50)
        seen.clear()
        run_holdout({"method": "spy"}, dev, sample_df, sample_split, settings, lock_dir=tmp_path, n_boot=50)
    assert seen == []  # final fit already happened during dev


def test_holdout_locked_after_first_run(sample_df, sample_split, settings, tmp_path):
    dev = run_dev({"method": "all_cb"}, sample_df, sample_split, settings, n_boot=50)
    run_holdout({"method": "all_cb"}, dev, sample_df, sample_split, settings, lock_dir=tmp_path, n_boot=50)
    with pytest.raises(HoldoutLockedError):
        run_holdout({"method": "all_cb"}, dev, sample_df, sample_split, settings, lock_dir=tmp_path, n_boot=50)


def test_force_overrides_lock_and_logs(sample_df, sample_split, settings, tmp_path):
    dev = run_dev({"method": "all_cb"}, sample_df, sample_split, settings, n_boot=50)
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


class _Tunable(AllCB):
    """AllCB с параметром из конфигурации: другой `c` — другой config_hash."""

    def __init__(self, settings=None, c=0):
        super().__init__(settings)
        self.c = c

    def frozen_state(self):
        return {"c": self.c}


def _access_lines(lock_dir):
    path = lock_dir / "holdout_access.log"
    return path.read_text(encoding="utf-8").strip().splitlines() if path.exists() else []


def test_param_tweak_blocked_without_force(sample_df, sample_split, settings, tmp_path):
    with registry.override("tunable", _Tunable):
        dev = run_dev({"method": "tunable", "c": 0}, sample_df, sample_split, settings, n_boot=20)
        run_holdout({"method": "tunable", "c": 0}, dev, sample_df, sample_split, settings, lock_dir=tmp_path,
                    n_boot=20)
        dev1 = run_dev({"method": "tunable", "c": 1}, sample_df, sample_split, settings, n_boot=20)
        with pytest.raises(HoldoutLockedError, match="tunable"):
            run_holdout({"method": "tunable", "c": 1}, dev1, sample_df, sample_split, settings, lock_dir=tmp_path,
                        n_boot=20)
        res = run_holdout({"method": "tunable", "c": 1}, dev1, sample_df, sample_split, settings,
                          lock_dir=tmp_path, n_boot=20, force=True)
    assert res.evaluations == 2
    assert len((tmp_path / "overrides.log").read_text(encoding="utf-8").strip().splitlines()) == 1


def test_other_method_not_blocked(sample_df, sample_split, settings, tmp_path):
    dev = run_dev({"method": "all_cb"}, sample_df, sample_split, settings, n_boot=20)
    run_holdout({"method": "all_cb"}, dev, sample_df, sample_split, settings, lock_dir=tmp_path, n_boot=20)
    with registry.override("tunable", _Tunable):
        dev_t = run_dev({"method": "tunable"}, sample_df, sample_split, settings, n_boot=20)
        res = run_holdout({"method": "tunable"}, dev_t, sample_df, sample_split, settings, lock_dir=tmp_path,
                          n_boot=20)
    assert res.evaluations == 1


def test_access_log_grows_on_every_evaluation(sample_df, sample_split, settings, tmp_path):
    dev = run_dev({"method": "all_cb"}, sample_df, sample_split, settings, n_boot=20)
    first = run_holdout({"method": "all_cb"}, dev, sample_df, sample_split, settings, lock_dir=tmp_path, n_boot=20)
    assert first.evaluations == 1
    assert len(_access_lines(tmp_path)) == 1
    with pytest.raises(HoldoutLockedError):
        run_holdout({"method": "all_cb"}, dev, sample_df, sample_split, settings, lock_dir=tmp_path, n_boot=20)
    assert len(_access_lines(tmp_path)) == 1  # отказ — не оценка
    second = run_holdout({"method": "all_cb"}, dev, sample_df, sample_split, settings, lock_dir=tmp_path,
                         n_boot=20, force=True)
    lines = _access_lines(tmp_path)
    assert second.evaluations == 2 and len(lines) == 2
    fields = lines[1].split("\t")
    assert fields[1:] == ["all_cb", second.config_hash, sample_split.fingerprint(), data_hash(sample_df),
                          "forced=yes"]
    assert lines[0].endswith("forced=no")
    assert not any(i in "\n".join(lines) for i in sample_df.id)


def test_lock_status_started_then_updated(sample_df, sample_split, settings, tmp_path):
    dev = run_dev({"method": "all_cb"}, sample_df, sample_split, settings, n_boot=20)
    res = run_holdout({"method": "all_cb"}, dev, sample_df, sample_split, settings, lock_dir=tmp_path, n_boot=20)
    lock = tmp_path / f"{res.config_hash}.lock"
    assert json.loads(lock.read_text(encoding="utf-8"))["status"] == "predictions_saved"
    with pytest.raises(HoldoutLockedError, match="predictions_saved"):
        run_holdout({"method": "all_cb"}, dev, sample_df, sample_split, settings, lock_dir=tmp_path, n_boot=20)
    set_lock_status(tmp_path, res.config_hash, "results_written")
    assert json.loads(lock.read_text(encoding="utf-8"))["status"] == "results_written"
    with pytest.raises(HoldoutLockedError, match="results_written"):
        run_holdout({"method": "all_cb"}, dev, sample_df, sample_split, settings, lock_dir=tmp_path, n_boot=20)


def test_holdout_result_has_refit_frozen_state(sample_df, sample_split, settings, tmp_path):
    with registry.override("tunable", _Tunable):
        dev = run_dev({"method": "tunable", "c": 3}, sample_df, sample_split, settings, n_boot=20)
        res = run_holdout({"method": "tunable", "c": 3}, dev, sample_df, sample_split, settings, lock_dir=tmp_path,
                          n_boot=20)
    assert res.frozen == {"c": 3, "score_kind": "uncalibrated_score"}


@pytest.mark.parametrize("bad", [np.inf, -np.inf])
def test_infinite_scores_rejected(sample_df, sample_split, settings, bad):
    class Broken(AllCB):
        def predict_proba(self, texts, meta):
            out = np.ones(len(texts))
            out[0] = bad
            return out

    with registry.override("broken", Broken), pytest.raises(HarnessError, match="inf") as err:
        run_dev({"method": "broken"}, sample_df, sample_split, settings)
    assert not any(i in str(err.value) for i in sample_df.id)


def test_infinite_holdout_scores_rejected(sample_df, sample_split, settings, tmp_path, monkeypatch):
    class Broken(AllCB):
        def predict_proba(self, texts, meta):
            return np.full(len(texts), np.inf)

    dev = run_dev({"method": "all_cb"}, sample_df, sample_split, settings, n_boot=20)
    monkeypatch.setattr('appeals.eval.harness._predict', lambda method, texts, meta: np.full(len(texts), np.inf))
    with pytest.raises(HarnessError, match="inf"):
        run_holdout({"method": "all_cb"}, dev, sample_df, sample_split, settings, lock_dir=tmp_path, n_boot=20)


def test_holdout_metrics_report_valid_resamples(sample_df, sample_split, settings, tmp_path):
    dev = run_dev({"method": "all_cb"}, sample_df, sample_split, settings, n_boot=40)
    res = run_holdout({"method": "all_cb"}, dev, sample_df, sample_split, settings, lock_dir=tmp_path, n_boot=40)
    for block in (res.metrics, res.subgroups["banks"], res.subgroups["other"]):
        assert set(block["n_boot_valid"]) == {"precision", "recall", "fbeta", "average_precision"}
        assert all(0 <= n <= 40 for n in block["n_boot_valid"].values())
    assert res.metrics["n_boot_valid"]["precision"] == 40


def test_prepare_holdout_reserves_before_prediction(sample_df, sample_split, settings, tmp_path):
    lock_dir = tmp_path / "locks"
    dev = run_dev({"method": "all_cb"}, sample_df, sample_split, settings)
    pending = prepare_holdout({"method": "all_cb"}, dev, sample_df, sample_split, settings, lock_dir)
    assert lock_dir.exists()
    assert (lock_dir / 'holdout_access.log').is_file()
    pending.reservation.finish('failed')
    assert pending.p.shape == (len(sample_split.holdout_ids),)


def test_check_holdout_lock_after_run(sample_df, sample_split, settings, tmp_path):
    spec = {"method": "all_cb"}
    dev = run_dev(spec, sample_df, sample_split, settings, n_boot=50)
    assert check_holdout_lock(spec, dev, sample_df, sample_split, tmp_path) is None
    run_holdout(spec, dev, sample_df, sample_split, settings, lock_dir=tmp_path, n_boot=50)
    msg = check_holdout_lock(spec, dev, sample_df, sample_split, tmp_path)
    assert "all_cb" in msg and "--force" in msg


class _Drifting(AllCB):
    """frozen_state берётся из изменяемого словаря: имитация правки промпта между dev и holdout."""

    state: dict = {}

    def frozen_state(self):
        return json.loads(json.dumps(_Drifting.state))


def test_holdout_refuses_frozen_mismatch(sample_df, sample_split, settings, tmp_path):
    _Drifting.state = {"prompt_sha": "a", "inner": {"k_shot": 2}}
    with registry.override("drift", _Drifting):
        dev = run_dev({"method": "drift"}, sample_df, sample_split, settings)
        _Drifting.state = {"prompt_sha": "b", "inner": {"k_shot": 3}}
        with pytest.raises(HarnessError, match="prompt_sha") as err:
            prepare_holdout({"method": "drift"}, dev, sample_df, sample_split, settings, lock_dir=tmp_path)
    assert "inner.k_shot" in str(err.value) and "'a'" not in str(err.value)
    assert not tmp_path.joinpath("holdout_access.log").exists()


def test_holdout_refuses_added_frozen_key(sample_df, sample_split, settings, tmp_path):
    _Drifting.state = {"prompt_sha": "a"}
    with registry.override("drift", _Drifting):
        dev = run_dev({"method": "drift"}, sample_df, sample_split, settings)
        _Drifting.state = {"prompt_sha": "a", "extra": 1}
        with pytest.raises(HarnessError, match="extra"):
            prepare_holdout({"method": "drift"}, dev, sample_df, sample_split, settings, lock_dir=tmp_path)


def test_final_holdout_freezes_fit_dependent_keys_at_any_depth(sample_df, sample_split, settings, tmp_path):
    _Drifting.state = {"examples_sha": "x", "llm": {"examples_sha": "y", "prompt_sha": "p"}}
    with registry.override("drift", _Drifting):
        dev = run_dev({"method": "drift"}, sample_df, sample_split, settings)
        _Drifting.state = {"examples_sha": "z", "llm": {"examples_sha": "w", "prompt_sha": "p"}}
        with pytest.raises(HarnessError, match='examples_sha'):
            prepare_holdout({"method": "drift"}, dev, sample_df, sample_split, settings, lock_dir=tmp_path)


def test_llm_few_fake_runs_dev_and_holdout(sample_df, sample_split, settings, tmp_path):
    import dataclasses

    fake = dataclasses.replace(settings, fake_backends=True)
    spec = {"method": "llm_few", "k_shot": 2}
    dev = run_dev(spec, sample_df, sample_split, fake, n_boot=20)
    res = run_holdout(spec, dev, sample_df, sample_split, fake, lock_dir=tmp_path, n_boot=20)
    assert res.frozen["k_shot"] == 2 and res.frozen["prompt_sha"] == dev.frozen["prompt_sha"]
    assert res.cost.llm_calls == len(sample_split.holdout_ids)


class _Staged(AllCB):
    """AllCB со счётчиками этапов: каждое обращение — «a», каждое второе — ещё и «b»."""

    def __init__(self, settings=None):
        super().__init__(settings)
        self.stage_counts = {"n": 0, "a": 0, "b": 0}

    def predict_proba(self, texts, meta):
        n = len(texts)
        self.stage_counts["n"] += n
        self.stage_counts["a"] += n
        self.stage_counts["b"] += n // 2
        return super().predict_proba(texts, meta)


def test_stage_counts_summed_over_folds_in_dev(sample_df, sample_split, settings):
    with registry.override("staged", _Staged):
        dev = run_dev({"method": "staged"}, sample_df, sample_split, settings)
    val_sizes = [len(val) for rep in sample_split.folds for _, val in rep]
    expected_b = sum(n // 2 for n in val_sizes) / sum(val_sizes)
    assert dev.dev_metrics["stages"] == pytest.approx({"a_share": 1.0, "b_share": expected_b})


def test_stage_counts_in_holdout_metrics(sample_df, sample_split, settings, tmp_path):
    with registry.override("staged", _Staged):
        dev = run_dev({"method": "staged"}, sample_df, sample_split, settings, n_boot=20)
        res = run_holdout({"method": "staged"}, dev, sample_df, sample_split, settings, lock_dir=tmp_path,
                          n_boot=20)
    n = len(sample_split.holdout_ids)
    assert res.metrics["stages"] == pytest.approx({"a_share": 1.0, "b_share": 0.0})  # one-row checkpoints


def test_no_stages_without_stage_counts(sample_df, sample_split, settings, tmp_path):
    dev = run_dev({"method": "all_cb"}, sample_df, sample_split, settings, n_boot=20)
    res = run_holdout({"method": "all_cb"}, dev, sample_df, sample_split, settings, lock_dir=tmp_path, n_boot=20)
    assert "stages" not in dev.dev_metrics and "stages" not in res.metrics


def test_cascade_fake_runs_dev_and_holdout(sample_df, sample_split, settings, tmp_path):
    import dataclasses

    fake = dataclasses.replace(settings, fake_backends=True)
    spec = {"method": "cascade", "n_runs": 3}
    dev = run_dev(spec, sample_df, sample_split, fake, n_boot=20)
    assert dev.score_kind == "decision" and dev.threshold is None
    res = run_holdout(spec, dev, sample_df, sample_split, fake, lock_dir=tmp_path, n_boot=20)
    assert "llm_share" in res.metrics["stages"]
    assert res.cost.llm_calls >= 3 * len(sample_split.holdout_ids)


def _dev(fbeta, llm_share):
    """DevResult только с тем, что смотрит select_band."""
    import pandas as pd

    from appeals.eval.harness import DevResult
    from appeals.models.base import CostLog

    return DevResult(pd.DataFrame(), 0.5, [0.5], {"fbeta": fbeta, "stages": {"llm_share": llm_share}}, CostLog(), {})


def test_select_band_never_trades_quality_for_cost():
    res = {(0.3, 0.7): _dev(fbeta=0.900, llm_share=0.4), (0.4, 0.6): _dev(fbeta=0.895, llm_share=0.2),
           (0.1, 0.9): _dev(fbeta=0.880, llm_share=0.8)}
    assert select_band(res) == (0.3, 0.7)


def test_select_band_best_when_others_out_of_tol():
    res = {(0.3, 0.7): _dev(fbeta=0.900, llm_share=0.4), (0.4, 0.6): _dev(fbeta=0.850, llm_share=0.2)}
    assert select_band(res) == (0.3, 0.7)


def test_select_band_tie_on_share_takes_higher_fbeta_then_narrower():
    res = {(0.3, 0.7): _dev(fbeta=0.900, llm_share=0.2), (0.35, 0.65): _dev(fbeta=0.895, llm_share=0.2)}
    assert select_band(res) == (0.3, 0.7)
    res = {(0.3, 0.7): _dev(fbeta=0.9, llm_share=0.2), (0.35, 0.65): _dev(fbeta=0.9, llm_share=0.2)}
    assert select_band(res) == (0.3, 0.7)


def test_select_band_needs_candidates():
    with pytest.raises(HarnessError):
        select_band({})


HYBRID_BANDS = {"method": "hybrid", "cheap": {"method": "tfidf_lr"}, "llm": {"method": "llm_zero"},
                "bands": [[0.3, 0.7], [0.4, 0.6], [0.2, 0.8]]}


def test_run_dev_manual_bands_rejected(sample_df, sample_split, settings):
    with pytest.raises(HarnessError, match="bands"):
        run_dev(HYBRID_BANDS, sample_df, sample_split, settings)


def test_run_dev_bands_need_candidates(sample_df, sample_split, settings):
    with pytest.raises(HarnessError, match="bands"):
        run_dev({**HYBRID_BANDS, "bands": []}, sample_df, sample_split, settings)


def test_holdout_learns_policy_only_on_dev(sample_df, sample_split, settings, tmp_path):
    import dataclasses
    fake = dataclasses.replace(settings, fake_backends=True)
    spec = {"method": "hybrid", "cheap": {"method": "encoder_lr"},
            "llm": {"method": "llm_few", "k_shot": 2}}
    dev = run_dev(spec, sample_df, sample_split, fake)
    pending = prepare_holdout(spec, dev, sample_df, sample_split, fake, lock_dir=tmp_path)
    assert pending.frozen['score_kind'] == 'decision'
    assert set(pending.stages) == {"n", "llm", "llm_fallback"}


def test_holdout_bands_without_frozen_band_refused(sample_df, sample_split, settings, tmp_path):
    dev = _dev(0.9, 0.2)
    with pytest.raises(HarnessError, match="legacy dev"):
        prepare_holdout(HYBRID_BANDS, dev, sample_df, sample_split, settings, lock_dir=tmp_path)
