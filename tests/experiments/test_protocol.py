"""Frozen protocol boundaries, using synthetic artifacts only."""
import dataclasses
import json
from pathlib import Path

import pytest


def test_artifact_content_changes_identity_at_same_path(tmp_path):
    from appeals.experiments.protocol import artifact_identity
    (tmp_path / 'weights.bin').write_bytes(b'first')
    (tmp_path / 'tokenizer.json').write_text('{}')
    first = artifact_identity(tmp_path)
    (tmp_path / 'weights.bin').write_bytes(b'other')
    assert artifact_identity(tmp_path) != first


def test_freeze_hash_includes_code_defaults_and_exports_only_fingerprints():
    from appeals.experiments.protocol import freeze_protocol, public_protocol
    p = freeze_protocol({'endpoint': 'https://example.test/private/v1', 'model': 'private-model'},
                        {'threshold': .4}, {'weights': '123'})
    assert p != freeze_protocol({'endpoint': 'https://example.test/private/v2', 'model': 'private-model'},
                               {'threshold': .4}, {'weights': '123'})
    text = json.dumps(public_protocol(p))
    assert 'private' not in text and 'example.test' not in text
    assert len(public_protocol(p)['protocol_hash']) == 64


def test_reservation_blocks_active_then_allows_only_identical_failed_protocol(tmp_path):
    from appeals.experiments.protocol import reserve_holdout, ProtocolError
    r = reserve_holdout('p', 'd', 's', tmp_path)
    with pytest.raises(ProtocolError):
        reserve_holdout('p', 'd', 's', tmp_path)
    r.finish('failed')
    with pytest.raises(ProtocolError):
        reserve_holdout('changed', 'd', 's', tmp_path)
    resumed = reserve_holdout('p', 'd', 's', tmp_path)
    assert resumed.resumed
    resumed.finish('results_written')
    with pytest.raises(ProtocolError):
        reserve_holdout('p', 'd', 's', tmp_path)


def test_final_model_restored_without_fit(sample_df, sample_split, settings, tmp_path, monkeypatch):
    from appeals.eval.harness import run_dev, run_holdout
    from appeals.models.trivial import AllCB
    dev = run_dev({'method': 'all_cb'}, sample_df, sample_split, settings, n_boot=5)
    def forbidden(*args):
        raise AssertionError('holdout called fit')
    monkeypatch.setattr(AllCB, 'fit', forbidden)
    result = run_holdout({'method': 'all_cb'}, dev, sample_df, sample_split, settings, tmp_path, n_boot=5)
    assert len(result.scores) == len(sample_split.holdout_ids)


def test_llm_full_endpoint_changes_key(settings, tmp_path):
    from appeals.models.llm.client import LLMClient
    a = dataclasses.replace(settings, llm_base_url='https://example.test/a', llm_api_key='synthetic', llm_model='stub')
    b = dataclasses.replace(a, llm_base_url='https://example.test/b')
    first = LLMClient(a, tmp_path/'a.sqlite', transport=object())
    second = LLMClient(b, tmp_path/'b.sqlite', transport=object())
    assert first._key([], 0, 0, False, 16) != second._key([], 0, 0, False, 16)


def test_failed_prediction_keeps_reservation_and_resumes_checkpoint_without_fit(
        sample_df, sample_split, settings, tmp_path, monkeypatch):
    from appeals.eval.harness import run_dev, run_holdout, HoldoutLockedError
    from appeals.models.trivial import AllCB
    dev = run_dev({'method': 'all_cb'}, sample_df, sample_split, settings, n_boot=5)
    original = AllCB.predict_proba
    calls = []
    def crash(self, texts, meta):
        assert meta is None
        calls.extend(texts)
        if len(calls) == 3:
            raise RuntimeError('synthetic crash')
        return original(self, texts, meta)
    monkeypatch.setattr(AllCB, 'predict_proba', crash)
    with pytest.raises(RuntimeError, match='synthetic crash'):
        run_holdout({'method': 'all_cb'}, dev, sample_df, sample_split, settings, tmp_path, n_boot=5)
    assert any(tmp_path.rglob('reservation.json'))
    monkeypatch.setattr(AllCB, 'predict_proba', original)
    monkeypatch.setattr(AllCB, 'fit', lambda *a: pytest.fail('fit after frozen dev'))
    result = run_holdout({'method': 'all_cb'}, dev, sample_df, sample_split, settings, tmp_path, n_boot=5)
    assert len(result.scores) == len(sample_split.holdout_ids)


def test_snapshot_strips_live_llm_and_api_key(settings, tmp_path):
    from appeals.experiments.protocol import snapshot_model
    from appeals.models.llm.client import LLMClient
    from appeals.models.llm.prompting import LLMPrompt
    a = dataclasses.replace(settings, llm_base_url='https://example.test/private',
                            llm_api_key='synthetic-api-secret', llm_model='private-stub')
    client = LLMClient(a, tmp_path/'cache.sqlite', transport=object())
    model = LLMPrompt(client, Path('experiments/prompts/classify_v1.md'), scoring_mode='votes')
    blob = snapshot_model(model)
    assert b'synthetic-api-secret' not in blob
    assert b'sqlite3' not in blob and b'private-stub' not in blob


def test_export_manifest_rejects_private_fields(tmp_path, sample_df):
    from appeals.eval.results import write_results
    from appeals.experiments.protocol import ProtocolError
    with pytest.raises((ProtocolError, ValueError), match='private'):
        write_results(tmp_path, {'manifest': {'endpoint': 'https://example.test/private'}}, sample_df)


def test_changed_resolved_defaults_invalidates_dev(sample_df, sample_split, settings, tmp_path, monkeypatch):
    from appeals.eval.harness import run_dev, run_holdout, HarnessError
    from appeals.models import registry
    dev = run_dev({'method': 'all_cb'}, sample_df, sample_split, settings)
    resolve = registry.resolve_spec
    monkeypatch.setattr(registry, 'resolve_spec', lambda s: {**resolve(s), 'new_default': 2})
    with pytest.raises(HarnessError, match='identity changed'):
        run_holdout({'method': 'all_cb'}, dev, sample_df, sample_split, settings, tmp_path)
    assert not list(tmp_path.rglob('reservation.json'))


def test_failed_aggregate_write_is_resumable_same_protocol(sample_df, sample_split, settings, tmp_path, monkeypatch):
    from appeals.eval import harness
    dev = harness.run_dev({'method': 'all_cb'}, sample_df, sample_split, settings)
    first = harness.prepare_holdout({'method': 'all_cb'}, dev, sample_df, sample_split, settings, tmp_path)
    harness.check_holdout_reservation(first)
    # Simulate a writer failure after scores/legacy lock, before aggregate completion.
    first.reservation.finish('failed')
    monkeypatch.setattr(harness, '_predict', lambda *a: pytest.fail('repeated checkpointed prediction'))
    resumed = harness.prepare_holdout({'method': 'all_cb'}, dev, sample_df, sample_split, settings, tmp_path)
    assert (resumed.p == first.p).all()
    resumed.reservation.finish('failed')


def test_open_reservation_returns_existing_evaluation_without_side_effects(sample_df, sample_split, settings, tmp_path):
    from types import SimpleNamespace
    from appeals.eval import harness

    with pytest.raises(harness.HarnessError, match='reserved'):
        harness.check_holdout_reservation(SimpleNamespace())
    dev = harness.run_dev({'method': 'all_cb'}, sample_df, sample_split, settings)
    pending = harness.prepare_holdout({'method': 'all_cb'}, dev, sample_df, sample_split, settings, tmp_path)
    before = {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    assert harness.check_holdout_reservation(pending) == pending.evaluations
    assert {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()} == before
    pending.reservation.finish('failed')
    with pytest.raises(harness.HarnessError, match='reserved'):
        harness.check_holdout_reservation(pending)


def test_checkpoint_resume_preserves_cost(sample_df, sample_split, settings, tmp_path, monkeypatch):
    from appeals.eval import harness
    from appeals.models.trivial import AllCB
    dev = harness.run_dev({'method': 'all_cb'}, sample_df, sample_split, settings)
    original = AllCB.predict_proba
    def charged(self, texts, meta):
        self.cost.llm_calls += len(texts)
        return original(self, texts, meta)
    monkeypatch.setattr(AllCB, 'predict_proba', charged)
    first = harness.prepare_holdout({'method': 'all_cb'}, dev, sample_df, sample_split, settings, tmp_path)
    first.reservation.finish('failed')
    resumed = harness.prepare_holdout({'method': 'all_cb'}, dev, sample_df, sample_split, settings, tmp_path)
    assert resumed.cost.llm_calls == first.cost.llm_calls > 0
    resumed.reservation.finish('failed')


def _child_reserve(directory, queue):
    from appeals.experiments.protocol import reserve_holdout, ProtocolError
    try:
        r = reserve_holdout('p', 'd', 's', directory)
    except ProtocolError:
        queue.put('blocked')
    else:
        r.finish('failed')
        queue.put('opened')


def test_concurrent_process_cannot_reserve_even_with_another_protocol(tmp_path):
    import multiprocessing
    from appeals.experiments.protocol import reserve_holdout
    ctx = multiprocessing.get_context('fork')
    queue = ctx.Queue()
    reservation = reserve_holdout('p', 'd', 's', tmp_path)
    process = ctx.Process(target=_child_reserve, args=(tmp_path, queue))
    process.start()
    process.join(5)
    assert process.exitcode == 0
    assert queue.get(timeout=2) == 'blocked'
    reservation.finish('failed')


def test_cli_freezes_full_config_and_resumes_aggregate_failure(tmp_path, monkeypatch):
    import yaml
    from appeals import cli
    from appeals.models.trivial import AllCB
    root = Path(__file__).resolve().parents[2]
    cfg = yaml.safe_load((root / 'experiments/configs/smoke.yaml').read_text())
    cfg['methods'] = [{'method': 'all_cb'}]
    cfg['bootstrap'] = {'n_boot': 5}
    config = tmp_path / 'config.yaml'
    config.write_text(yaml.safe_dump(cfg))
    monkeypatch.chdir(tmp_path)
    args = ['run', str(config), '--data', 'synthetic', '--fake', '--out', str(tmp_path/'results')]
    assert cli.main(args + ['--stage', 'dev']) == 0
    private_manifest = tmp_path/'results/_state/runs/smoke/all_cb/dev.json'
    assert private_manifest.stat().st_mode & 0o077 == 0
    writer = cli.write_results
    monkeypatch.setattr(cli, 'write_results', lambda *a: (_ for _ in ()).throw(ValueError('synthetic writer failure')))
    with pytest.raises(ValueError, match='synthetic writer failure'):
        cli.main(args + ['--stage', 'holdout'])
    monkeypatch.setattr(cli, 'write_results', writer)
    monkeypatch.setattr(AllCB, 'fit', lambda *a: pytest.fail('fit during resume'))
    monkeypatch.setattr(AllCB, 'predict_proba', lambda *a: pytest.fail('checkpoint was lost'))
    assert cli.main(args + ['--stage', 'holdout']) == 0
    manifest = json.loads((tmp_path/'results/smoke/all_cb/holdout/manifest.json').read_text())
    assert len(manifest['protocol_hash']) == 64
    cfg['bootstrap']['n_boot'] = 6
    config.write_text(yaml.safe_dump(cfg))
    with pytest.raises(SystemExit):
        cli.main(args + ['--stage', 'holdout'])


def test_cli_reuses_compatible_dev_and_rejects_changed_context(tmp_path, monkeypatch):
    import yaml
    from appeals import cli
    from appeals.models.trivial import AllCB

    root = Path(__file__).resolve().parents[2]
    cfg = yaml.safe_load((root / 'experiments/configs/smoke.yaml').read_text())
    cfg['bootstrap'] = {'n_boot': 5}
    config = tmp_path / 'config.yaml'
    config.write_text(yaml.safe_dump(cfg))
    output = tmp_path / 'results'
    args = ['run', str(config), '--data', 'synthetic', '--fake', '--out', str(output), '--stage', 'dev']
    assert cli.main(args) == 0
    manifest = json.loads((output / 'smoke/all_cb/dev/manifest.json').read_text())
    assert manifest['runtime']['code']
    assert manifest['runtime']['dependencies']['numpy']
    assert manifest['runtime']['python']
    assert manifest['execution'] == {'stage': 'dev', 'status': 'completed', 'device': 'cpu'}
    monkeypatch.setattr(AllCB, 'fit', lambda *a: pytest.fail('repeated dev fit'))
    assert cli.main(args) == 0
    cfg['bootstrap']['n_boot'] = 6
    config.write_text(yaml.safe_dump(cfg))
    with pytest.raises(SystemExit):
        cli.main(args)
    assert not (output / '_state/locks/holdout_access.log').exists()


def test_cli_rejects_changed_dev_export(tmp_path):
    import yaml
    from appeals import cli

    root = Path(__file__).resolve().parents[2]
    cfg = yaml.safe_load((root / 'experiments/configs/smoke.yaml').read_text())
    config = tmp_path / 'config.yaml'
    config.write_text(yaml.safe_dump(cfg))
    output = tmp_path / 'results'
    args = ['run', str(config), '--data', 'synthetic', '--fake', '--out', str(output), '--stage', 'dev']
    assert cli.main(args) == 0
    (output / 'smoke/all_cb/dev/metrics.json').write_text('{}')
    with pytest.raises(SystemExit):
        cli.main(args)


def test_cli_rejects_legacy_dev_without_new_checksums(tmp_path, monkeypatch):
    import yaml
    from appeals import cli
    from appeals.models.trivial import AllCB

    root = Path(__file__).resolve().parents[2]
    config = tmp_path / 'config.yaml'
    config.write_text(yaml.safe_dump(yaml.safe_load((root / 'experiments/configs/smoke.yaml').read_text())))
    output = tmp_path / 'results'
    args = ['run', str(config), '--data', 'synthetic', '--fake', '--out', str(output), '--stage', 'dev']
    assert cli.main(args) == 0
    state_path = output / '_state/runs/smoke/all_cb/dev.json'
    state = json.loads(state_path.read_text())
    del state['dev_checksums']
    state_path.write_text(json.dumps(state))
    monkeypatch.setattr(AllCB, 'fit', lambda *a: pytest.fail('repeated dev fit'))
    with pytest.raises(SystemExit):
        cli.main(args)


def test_cli_recovers_interrupted_dev_export(tmp_path, monkeypatch):
    import yaml
    from appeals import cli
    from appeals.models.trivial import AllCB

    root = Path(__file__).resolve().parents[2]
    config = tmp_path / 'config.yaml'
    config.write_text(yaml.safe_dump(yaml.safe_load((root / 'experiments/configs/smoke.yaml').read_text())))
    output = tmp_path / 'results'
    args = ['run', str(config), '--data', 'synthetic', '--fake', '--out', str(output), '--stage', 'dev']
    writer = cli.write_results
    monkeypatch.setattr(cli, 'write_results', lambda *a: (_ for _ in ()).throw(ValueError('interrupted')))
    with pytest.raises(ValueError, match='interrupted'):
        cli.main(args)
    monkeypatch.setattr(cli, 'write_results', writer)
    monkeypatch.setattr(AllCB, 'fit', lambda *a: pytest.fail('repeated dev fit'))
    assert cli.main(args) == 0
    assert (output / 'smoke/all_cb/dev/manifest.json').is_file()


def test_new_dev_does_not_open_another_holdout(tmp_path):
    import yaml
    from appeals import cli

    root = Path(__file__).resolve().parents[2]
    cfg = yaml.safe_load((root / 'experiments/configs/smoke.yaml').read_text())
    cfg['bootstrap'] = {'n_boot': 5}
    config = tmp_path / 'config.yaml'
    config.write_text(yaml.safe_dump(cfg))
    output = tmp_path / 'results'
    args = ['run', str(config), '--data', 'synthetic', '--fake', '--out', str(output)]
    assert cli.main(args + ['--stage', 'dev']) == 0
    assert cli.main(args + ['--stage', 'holdout']) == 0
    cfg['bootstrap']['n_boot'] = 6
    config.write_text(yaml.safe_dump(cfg))
    try:
        cli.main(args + ['--stage', 'dev', '--new-dev'])
    except SystemExit:
        pass  # The existing reservation can also prevent refinalization.
    with pytest.raises(SystemExit):
        cli.main(args + ['--stage', 'holdout'])
    assert not (output / 'smoke/all_cb/holdout-2').exists()


def test_cli_checks_every_frozen_artifact_before_any_holdout_prediction(tmp_path, monkeypatch):
    import yaml
    from appeals import cli
    root = Path(__file__).resolve().parents[2]
    cfg = yaml.safe_load((root / 'experiments/configs/smoke.yaml').read_text())
    cfg['methods'] = [{'method': 'all_cb'}, {'method': 'tfidf_lr'}]
    cfg['bootstrap'] = {'n_boot': 5}
    config = tmp_path / 'config.yaml'
    config.write_text(yaml.safe_dump(cfg))
    monkeypatch.chdir(tmp_path)
    output = tmp_path/'results'
    args = ['run', str(config), '--data', 'synthetic', '--fake', '--out', str(output)]
    assert cli.main(args + ['--stage', 'dev']) == 0
    state = json.loads((output/'_state/runs/smoke/tfidf_lr/dev.json').read_text())
    (output/'_state'/state['final_state']['directory']/'model.pkl').write_bytes(b'corrupt synthetic artifact')
    with pytest.raises(SystemExit):
        cli.main(args + ['--stage', 'holdout'])
    assert not (output/'_state/locks/holdout_access.log').exists()


def test_legacy_started_lock_cannot_be_reopened_by_new_dev(sample_df, sample_split, settings, tmp_path):
    from appeals.eval.harness import run_dev, run_holdout, config_hash, HoldoutLockedError
    from appeals.data.load import data_hash
    dev = run_dev({'method': 'all_cb'}, sample_df, sample_split, settings, n_boot=5)
    key = config_hash({'method': 'all_cb'}, dev.frozen, sample_split.fingerprint(), data_hash(sample_df))
    (tmp_path/f'{key}.lock').write_text(json.dumps({'method': 'all_cb', 'status': 'started',
        'split_fingerprint': sample_split.fingerprint(), 'data_hash': data_hash(sample_df)}))
    with pytest.raises(HoldoutLockedError):
        run_holdout({'method': 'all_cb'}, dev, sample_df, sample_split, settings, tmp_path, n_boot=5)


def test_selection_finalizes_only_winner_after_search(sample_df, sample_split, settings):
    from appeals.models import registry
    from appeals.models.trivial import AllCB
    from appeals.eval.selection import select_method
    final_fits = []
    class Candidate(AllCB):
        def __init__(self, choice=0, settings=None):
            super().__init__()
            self.choice = choice
        def fit(self, texts, labels, meta):
            if len(texts) == len(sample_split.dev_ids):
                final_fits.append(self.choice)
            return self
    with registry.override('candidate', Candidate):
        result = select_method([{'method': 'candidate', 'choice': 0}, {'method': 'candidate', 'choice': 1}],
                               sample_df, sample_split, settings)
    assert final_fits == [result.selected_spec['choice']]


def test_non_llm_snapshots_do_not_serialize_settings_credentials(settings):
    from appeals.experiments.protocol import snapshot_model
    from appeals.models.trivial import AllCB
    configured = dataclasses.replace(settings, llm_api_key='synthetic-sensitive-key')
    assert b'synthetic-sensitive-key' not in snapshot_model(AllCB(configured))


def test_prompt_content_change_invalidates_dev_before_reservation(sample_df, sample_split, settings, tmp_path):
    from appeals.eval.harness import run_dev, run_holdout, HarnessError
    prompt = tmp_path/'prompt.md'
    prompt.write_text('Classify. {examples}\n<!-- user -->\n{text}')
    fake = dataclasses.replace(settings, fake_backends=True)
    spec = {'method': 'llm_zero', 'prompt': str(prompt)}
    dev = run_dev(spec, sample_df, sample_split, fake, n_boot=5)
    prompt.write_text('Changed instruction. {examples}\n<!-- user -->\n{text}')
    with pytest.raises(HarnessError, match='identity changed'):
        run_holdout(spec, dev, sample_df, sample_split, fake, tmp_path/'locks', n_boot=5)
    assert not (tmp_path/'locks').exists()


def test_editing_dev_identity_does_not_migrate_frozen_seal(sample_df, sample_split, settings, tmp_path, monkeypatch):
    from appeals.eval import harness
    dev = harness.run_dev({'method': 'all_cb'}, sample_df, sample_split, settings, n_boot=5)
    changed = {**dev.final_state['identity']['runtime'], 'code': 'changed'}
    monkeypatch.setattr(harness, 'runtime_identity', lambda: changed)
    dev.final_state['identity']['runtime'] = changed
    with pytest.raises(harness.HarnessError, match='integrity|identity'):
        harness.run_holdout({'method': 'all_cb'}, dev, sample_df, sample_split, settings, tmp_path, n_boot=5)


def test_tfidf_restores_tuple_defaults_after_json_roundtrip(sample_df, sample_split, settings, tmp_path):
    from appeals.eval.harness import run_dev, run_holdout
    dev = run_dev({'method': 'tfidf_lr'}, sample_df, sample_split, settings, n_boot=5)
    result = run_holdout({'method': 'tfidf_lr'}, dev, sample_df, sample_split, settings, tmp_path, n_boot=5)
    assert len(result.scores) == len(sample_split.holdout_ids)


def test_embedder_fingerprint_reuses_unchanged_files_and_detects_rewrites(tmp_path, monkeypatch):
    import os
    from appeals.experiments import protocol

    model = tmp_path / 'weights'
    model.write_bytes(b'old')
    initial_stat = model.stat()
    original_identity = protocol.artifact_identity
    calls = []

    def count_identity(path):
        calls.append(path)
        return original_identity(path)

    monkeypatch.setattr(protocol, 'artifact_identity', count_identity)
    before = protocol.embedder_fingerprint(tmp_path)
    assert protocol.embedder_fingerprint(tmp_path) == before
    assert len(calls) == 1

    model.write_bytes(b'new')
    os.utime(model, ns=(initial_stat.st_atime_ns, initial_stat.st_mtime_ns))
    assert protocol.embedder_fingerprint(tmp_path) != before
    (tmp_path / 'config.json').write_text('{}')
    assert protocol.embedder_fingerprint(tmp_path) == original_identity(tmp_path)['fingerprint']
    assert len(calls) == 3
