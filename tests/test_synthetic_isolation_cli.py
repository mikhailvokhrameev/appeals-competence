import json
from pathlib import Path

import yaml
import pytest

from appeals import cli
from appeals.models import registry


@pytest.mark.parametrize('method', ['llm_zero', 'encoder_lr'])
def test_synthetic_run_never_constructs_real_backends(tmp_path, monkeypatch, method):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('APPEALS_DATA_DIR', str(tmp_path / 'real'))
    monkeypatch.setenv('APPEALS_CACHE_DIR', str(tmp_path / 'real-cache'))
    monkeypatch.setenv('LLM_BASE_URL', 'https://example.invalid')
    monkeypatch.setenv('LLM_API_KEY', 'example')
    monkeypatch.setenv('LLM_MODEL', 'example')
    monkeypatch.delenv('APPEALS_FAKE_BACKENDS', raising=False)

    def forbidden(*args, **kwargs):
        raise AssertionError('synthetic execution reached a real backend')

    monkeypatch.setattr(registry, 'LLMClient', forbidden)
    monkeypatch.setattr(registry, 'Embedder', forbidden)
    config = yaml.safe_load((Path(cli.REPO_ROOT) / 'experiments/configs/smoke.yaml').read_text())
    config['methods'] = [{'method': method}]
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump(config))
    out = tmp_path / 'out'
    for stage in ('dev', 'holdout'):
        assert cli.main(['run', str(path), '--stage', stage, '--data', 'synthetic', '--out', str(out)]) == 0
    state = json.loads((out / f'_state/runs/smoke/{method}/dev.json').read_text())
    assert state['llm'] == ({'fake': True} if method == 'llm_zero' else None)
    assert not (tmp_path / 'real').exists()
    assert not (tmp_path / 'real-cache').exists()


def test_unknown_method_reports_selection_and_available_methods(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    config = Path(cli.REPO_ROOT) / 'experiments/configs/smoke.yaml'
    with pytest.raises(SystemExit) as failure:
        cli.main(['run', str(config), '--stage', 'dev', '--data', 'synthetic',
                  '--out', str(tmp_path / 'out'), '--methods', 'wrong_method'])
    assert failure.value.code == 2
    error = capsys.readouterr().err
    assert 'wrong_method' in error and 'all_cb' in error
    assert not (tmp_path / 'out').exists()
