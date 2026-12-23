"""Exercise the protected executor on synthetic rows without starting servers."""

from types import SimpleNamespace

import pandas as pd
import pytest

from appeals.config import Settings
from appeals.experiments.protocol import ProtocolError, atomic_json, reserve_holdout
from appeals.eval.harness import _append_access
from freeze_exp1_grouped_dev import FreezeError
import run_exp1_grouped_onejev as executor


@pytest.mark.parametrize('interruption', ['setup', 'saved', 'ambiguous', 'aggregate'])
def test_protected_onejev_continues_saved_prefix(tmp_path, monkeypatch, interruption):
    settings = Settings(tmp_path, tmp_path / 'cache')
    split = SimpleNamespace(fingerprint=lambda: 'split', params={'data_hash': 'data'})
    locks = tmp_path / 'locks'
    original = reserve_holdout('original', 'data', 'split', locks / 'reservations' / executor.RESERVATION_NAME)
    original.finish('results_written')
    _append_access(locks, executor.RESERVATION_NAME, 'original', 'split', 'data', False)
    rows = pd.DataFrame({'text': ['synthetic a', 'synthetic b']}, index=['a', 'b'])
    profile = {'input': {'max_chars': 100}, 'engine': {'debias': 1},
               'budget': {'holdout_time_seconds': 60, 'max_llama_calls_per_text': 3,
                          'gpu_count': 1, 'max_gpu_used_mib': 100}}
    saved = {'profile': profile, 'result': {'request_contract': {}}}
    args = SimpleNamespace(reason='synthetic admission')
    package = {'synthetic': True}
    atomic_json(tmp_path / f'{executor.RUN}-plan.json', package)
    seen = []
    backend_starts = []
    monkeypatch.setattr(executor, 'check_artifacts', lambda *args: None)
    atomic = executor.atomic_json

    def interrupted(path, content):
        atomic(path, content)
        if path.name == 'predictions.json' and len(content['rows']) == 1 and not content.get('pending'):
            raise KeyboardInterrupt

    class Backend:
        def __init__(self):
            self.cost = SimpleNamespace(llm_calls=0, network_attempts=0, failures=0)

        def frozen_state(self):
            return {}

        def predict_proba(self, texts, meta):
            seen.extend(texts)
            self.cost.llm_calls += 1
            self.cost.network_attempts += 2
            if interruption == 'ambiguous':
                raise OSError('synthetic interrupted request')
            return [.5]

    def run(args, out, rows, profile, env, *, score):
        backend_starts.append(out)
        (out / 'gpu.log').write_text('0, synthetic GPU, driver, 12, 100\n')
        return {**score(Backend(), rows, profile), 'gpu': {'name': 'synthetic GPU', 'driver': 'driver',
                'samples': 1, 'peak_device_mib': 12, 'llama_mib_after_load': 6}, 'request_contract': {}}

    monkeypatch.setattr(executor, 'run', run)
    results = []

    def finish(*args):
        if interruption == 'aggregate':
            raise OSError('synthetic aggregation interruption')
        results.append(args)

    with monkeypatch.context() as patch:
        if interruption == 'saved':
            patch.setattr(executor, 'atomic_json', interrupted)
        elif interruption == 'setup':
            def stop_before_access(*args):
                raise OSError('synthetic interruption before access')
            patch.setattr(executor, '_append_access', stop_before_access)
        with pytest.raises(KeyboardInterrupt if interruption == 'saved' else OSError):
            executor.evaluate(args, settings, split, package, rows, saved, finish)
    access = (locks / 'holdout_access.log').read_bytes()
    assert len(access.splitlines()) == (1 if interruption == 'setup' else 2)
    with pytest.raises(FreezeError):
        executor.evaluate(args, settings, split, {'changed': True}, rows, saved, lambda *x: results.append(x))
    if interruption == 'ambiguous':
        with pytest.raises(FreezeError, match='исход запроса неизвестен'):
            executor.evaluate(args, settings, split, package, rows, saved, lambda *x: results.append(x))
        assert seen == ['synthetic a']
        assert (locks / 'holdout_access.log').read_bytes() == access
        return
    executor.evaluate(args, settings, split, package, rows, saved, lambda *x: results.append(x))
    assert seen == rows.text.tolist()
    completed_access = (locks / 'holdout_access.log').read_bytes()
    assert len(completed_access.splitlines()) == 2
    assert completed_access.startswith(access)
    assert results[0][1]['requests'] == 2
    assert results[0][1]['transport_requests'] == 4
    if interruption == 'aggregate':
        assert len(backend_starts) == 1
    with pytest.raises(ProtocolError):
        executor.evaluate(args, settings, split, package, rows, saved, lambda *x: results.append(x))
    assert seen == rows.text.tolist()
