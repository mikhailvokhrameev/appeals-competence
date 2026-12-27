"""Review regressions: synthetic models, local leases, explicit publication."""
import json
import numpy as np
import pytest
from appeals.eval import harness
from appeals.models import registry
from appeals.models.trivial import AllCB


class Tunable(AllCB):
    def __init__(self, value=0, settings=None):
        super().__init__(settings)
        self.value = value
    def frozen_state(self):
        return {'value': self.value}


def test_forced_failed_protocol_resumes_past_historical_lock(sample_df, sample_split, settings, tmp_path, monkeypatch):
    with registry.override('tunable', Tunable):
        a, b = {'method': 'tunable', 'value': 0}, {'method': 'tunable', 'value': 1}
        da = harness.run_dev(a, sample_df, sample_split, settings, n_boot=5)
        harness.run_holdout(a, da, sample_df, sample_split, settings, tmp_path, n_boot=5)
        db = harness.run_dev(b, sample_df, sample_split, settings, n_boot=5)
        predict = harness._predict
        called = []
        def broken(model, texts, meta):
            called.extend(meta.id)
            if len(called) == 3:
                raise RuntimeError('synthetic failure')
            return predict(model, texts, meta)
        monkeypatch.setattr(harness, '_predict', broken)
        with pytest.raises(RuntimeError):
            harness.run_holdout(b, db, sample_df, sample_split, settings, tmp_path, n_boot=5, force=True)
        saved = called[:2]
        resumed_calls = []
        def resumed(model, texts, meta):
            resumed_calls.extend(meta.id)
            return predict(model, texts, meta)
        monkeypatch.setattr(harness, '_predict', resumed)
        result = harness.run_holdout(b, db, sample_df, sample_split, settings, tmp_path, n_boot=5)
        assert not set(saved) & set(resumed_calls)
        assert result.forced
        assert len((tmp_path/'overrides.log').read_text().splitlines()) == 1
        assert (tmp_path/'holdout_access.log').read_text().splitlines()[-1].endswith('forced=yes')


def test_api_status_is_predictions_saved_until_publication(sample_df, sample_split, settings, tmp_path):
    dev = harness.run_dev({'method': 'all_cb'}, sample_df, sample_split, settings, n_boot=5)
    result = harness.run_holdout({'method': 'all_cb'}, dev, sample_df, sample_split, settings, tmp_path, n_boot=5)
    assert json.loads((tmp_path/f'{result.config_hash}.lock').read_text())['status'] == 'predictions_saved'
    state = json.loads(next(tmp_path.rglob('reservation.json')).read_text())
    assert state['status'] == 'predictions_saved'


def test_publication_failure_and_forced_competitor_keep_checkpoint(sample_df, sample_split, settings, tmp_path, monkeypatch):
    spec = {'method': 'all_cb'}
    dev = harness.run_dev(spec, sample_df, sample_split, settings, n_boot=5)
    def publish(result):
        with pytest.raises(harness.HoldoutLockedError):
            harness.run_holdout(spec, dev, sample_df, sample_split, settings, tmp_path, n_boot=5, force=True)
        raise RuntimeError('synthetic publication failure')
    with pytest.raises(RuntimeError, match='publication failure'):
        harness.run_holdout(spec, dev, sample_df, sample_split, settings, tmp_path, n_boot=5, publish=publish)
    assert json.loads(next(tmp_path.rglob('reservation.json')).read_text())['status'] == 'failed'
    monkeypatch.setattr(harness, '_predict', lambda *a: pytest.fail('checkpointed prediction repeated'))
    def success(result):
        (tmp_path/'published.json').write_text(json.dumps(result.metrics))
    result = harness.run_holdout(spec, dev, sample_df, sample_split, settings, tmp_path, n_boot=5, publish=success)
    assert (tmp_path/'published.json').exists()
    assert json.loads((tmp_path/f'{result.config_hash}.lock').read_text())['status'] == 'results_written'


@pytest.mark.parametrize('overrides', [{'beta': 1.}, {'n_boot': 6}])
def test_changed_evaluation_rejected_before_reservation(sample_df, sample_split, settings, tmp_path, overrides):
    dev = harness.run_dev({'method': 'all_cb'}, sample_df, sample_split, settings)
    # This test explicitly chooses the frozen evaluation protocol during dev.
    from appeals.eval.harness import bind_dev_protocol
    bind_dev_protocol(dev, {'bootstrap': {'n_boot': 5}}, [])
    with pytest.raises(harness.HarnessError, match='evaluation'):
        harness.run_holdout({'method': 'all_cb'}, dev, sample_df, sample_split, settings, tmp_path/'locks',
                            **{'beta': .5, 'n_boot': 5, **overrides})
    assert not (tmp_path/'locks').exists()


@pytest.mark.parametrize('overrides', [{'beta': 1.}, {'n_boot': 6}])
def test_resume_cannot_change_frozen_evaluation(sample_df, sample_split, settings, tmp_path, overrides):
    spec = {'method': 'all_cb'}
    dev = harness.run_dev(spec, sample_df, sample_split, settings, n_boot=5)
    def failed_writer(result):
        raise RuntimeError('synthetic writer failure')
    with pytest.raises(RuntimeError):
        harness.run_holdout(spec, dev, sample_df, sample_split, settings, tmp_path, n_boot=5, publish=failed_writer)
    state_path = next(tmp_path.rglob('reservation.json'))
    before = state_path.read_bytes()
    access_before = (tmp_path/'holdout_access.log').read_bytes()
    with pytest.raises(harness.HarnessError, match='evaluation'):
        harness.run_holdout(spec, dev, sample_df, sample_split, settings, tmp_path,
                            **{'beta': .5, 'n_boot': 5, **overrides})
    assert state_path.read_bytes() == before
    assert (tmp_path/'holdout_access.log').read_bytes() == access_before


def _forced_competitor(protocol_hash, data_hash, split_hash, directory, queue):
    from appeals.experiments.protocol import reserve_holdout, ProtocolError
    try:
        reservation = reserve_holdout(protocol_hash, data_hash, split_hash, directory, force=True)
    except ProtocolError:
        queue.put('blocked')
    else:
        reservation.finish('failed')
        queue.put('opened')


def test_publication_holds_lease_against_forced_process(sample_df, sample_split, settings, tmp_path):
    import multiprocessing
    from appeals.data.load import data_hash
    spec = {'method': 'all_cb'}
    dev = harness.run_dev(spec, sample_df, sample_split, settings, n_boot=5)
    def writer(result):
        ctx = multiprocessing.get_context('fork')
        queue = ctx.Queue()
        process = ctx.Process(target=_forced_competitor,
            args=(dev.final_state['protocol_hash'], data_hash(sample_df), sample_split.fingerprint(),
                  tmp_path/'reservations/all_cb', queue))
        process.start()
        process.join(5)
        assert process.exitcode == 0 and queue.get(timeout=2) == 'blocked'
        (tmp_path/'published').write_text('synthetic aggregate')
    result = harness.run_holdout(spec, dev, sample_df, sample_split, settings, tmp_path, n_boot=5, publish=writer)
    assert json.loads((tmp_path/f'{result.config_hash}.lock').read_text())['status'] == 'results_written'


def test_lost_api_result_recovers_saved_predictions_for_publication(sample_df, sample_split, settings, tmp_path, monkeypatch):
    spec = {'method': 'all_cb'}
    dev = harness.run_dev(spec, sample_df, sample_split, settings, n_boot=5)
    harness.run_holdout(spec, dev, sample_df, sample_split, settings, tmp_path, n_boot=5)
    # The returned object is lost; recovery must use durable private checkpoints.
    monkeypatch.setattr(AllCB, 'fit', lambda *a: pytest.fail('recovery called fit'))
    monkeypatch.setattr(AllCB, 'predict_proba', lambda *a: pytest.fail('recovery called predict'))
    def publish(result):
        with pytest.raises(harness.HoldoutLockedError):
            harness.run_holdout(spec, dev, sample_df, sample_split, settings, tmp_path, n_boot=5,
                                force=True, publish=lambda r: pytest.fail('competitor published'))
        (tmp_path/'published.json').write_text(json.dumps(result.metrics))
    result = harness.run_holdout(spec, dev, sample_df, sample_split, settings, tmp_path, n_boot=5, publish=publish)
    assert (tmp_path/'published.json').is_file()
    assert json.loads((tmp_path/f'{result.config_hash}.lock').read_text())['status'] == 'results_written'
    assert len(result.scores) == len(sample_split.holdout_ids)
    assert not (tmp_path/'overrides.log').exists()


def test_saved_prediction_recovery_rejects_another_protocol(sample_df, sample_split, settings, tmp_path):
    with registry.override('tunable', Tunable):
        a = {'method': 'tunable', 'value': 0}
        b = {'method': 'tunable', 'value': 1}
        da = harness.run_dev(a, sample_df, sample_split, settings, n_boot=5)
        db = harness.run_dev(b, sample_df, sample_split, settings, n_boot=5)
        harness.run_holdout(a, da, sample_df, sample_split, settings, tmp_path, n_boot=5)
        checkpoint = next(tmp_path.rglob('scores.json')).read_bytes()
        with pytest.raises(harness.HoldoutLockedError):
            harness.run_holdout(b, db, sample_df, sample_split, settings, tmp_path, n_boot=5,
                                publish=lambda r: pytest.fail('another protocol published'))
        assert next(tmp_path.rglob('scores.json')).read_bytes() == checkpoint


@pytest.mark.parametrize('overrides', [{'beta': 1.}, {'n_boot': 6}])
def test_saved_recovery_preserves_evaluation(sample_df, sample_split, settings, tmp_path, overrides):
    spec = {'method': 'all_cb'}
    dev = harness.run_dev(spec, sample_df, sample_split, settings, n_boot=5)
    harness.run_holdout(spec, dev, sample_df, sample_split, settings, tmp_path, n_boot=5)
    access = (tmp_path/'holdout_access.log').read_bytes()
    with pytest.raises(harness.HarnessError, match='evaluation'):
        harness.run_holdout(spec, dev, sample_df, sample_split, settings, tmp_path,
                            publish=lambda r: pytest.fail('changed evaluation published'),
                            **{'n_boot': 5, 'beta': .5, **overrides})
    assert (tmp_path/'holdout_access.log').read_bytes() == access


def test_saved_recovery_never_refills_missing_checkpoint_scores(sample_df, sample_split, settings, tmp_path, monkeypatch):
    spec = {'method': 'all_cb'}
    dev = harness.run_dev(spec, sample_df, sample_split, settings, n_boot=5)
    harness.run_holdout(spec, dev, sample_df, sample_split, settings, tmp_path, n_boot=5)
    checkpoint = next(tmp_path.rglob('scores.json'))
    saved = json.loads(checkpoint.read_text())
    saved['scores'].pop()
    checkpoint.write_text(json.dumps(saved))
    monkeypatch.setattr(harness, '_predict', lambda *a: pytest.fail('recovery attempted to refill scores'))
    with pytest.raises(harness.HarnessError, match='incomplete'):
        harness.run_holdout(spec, dev, sample_df, sample_split, settings, tmp_path, n_boot=5,
                            publish=lambda r: pytest.fail('incomplete checkpoint published'))


def test_recovered_publication_holds_lease_against_forced_process(sample_df, sample_split, settings, tmp_path, monkeypatch):
    import multiprocessing
    from appeals.data.load import data_hash
    spec = {'method': 'all_cb'}
    dev = harness.run_dev(spec, sample_df, sample_split, settings, n_boot=5)
    harness.run_holdout(spec, dev, sample_df, sample_split, settings, tmp_path, n_boot=5)
    monkeypatch.setattr(AllCB, 'fit', lambda *a: pytest.fail('recovery fit'))
    monkeypatch.setattr(AllCB, 'predict_proba', lambda *a: pytest.fail('recovery predict'))
    def writer(result):
        ctx = multiprocessing.get_context('fork')
        queue = ctx.Queue()
        process = ctx.Process(target=_forced_competitor,
            args=(dev.final_state['protocol_hash'], data_hash(sample_df), sample_split.fingerprint(),
                  tmp_path/'reservations/all_cb', queue))
        process.start()
        process.join(5)
        assert process.exitcode == 0 and queue.get(timeout=2) == 'blocked'
        (tmp_path/'published').write_text('synthetic aggregate')
    harness.run_holdout(spec, dev, sample_df, sample_split, settings, tmp_path, n_boot=5, publish=writer)
    assert (tmp_path/'published').is_file()
