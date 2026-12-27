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


@pytest.mark.parametrize('variable', ['APPEALS_DATA_DIR', 'APPEALS_CACHE_DIR'])
def test_synthetic_run_rejects_output_inside_real_directory(tmp_path, monkeypatch, variable):
    monkeypatch.chdir(tmp_path)
    real = tmp_path / 'real'
    real.mkdir()
    marker = real / 'marker'
    marker.write_text('unchanged')
    monkeypatch.setenv(variable, str(real))
    config = Path(cli.REPO_ROOT) / 'experiments/configs/smoke.yaml'
    with pytest.raises(SystemExit) as failure:
        cli.main(['run', str(config), '--stage', 'dev', '--data', 'synthetic',
                  '--out', str(real / 'synthetic')])
    assert failure.value.code == 2
    assert list(real.iterdir()) == [marker]
    assert marker.read_text() == 'unchanged'


def test_synthetic_run_rejects_state_symlink_to_real_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    real = tmp_path / 'real'
    real.mkdir()
    monkeypatch.setenv('APPEALS_DATA_DIR', str(real))
    out = tmp_path / 'out'
    out.mkdir()
    (out / '_state').symlink_to(real, target_is_directory=True)
    config = Path(cli.REPO_ROOT) / 'experiments/configs/smoke.yaml'
    with pytest.raises(SystemExit) as failure:
        cli.main(['run', str(config), '--stage', 'dev', '--data', 'synthetic', '--out', str(out)])
    assert failure.value.code == 2
    assert list(real.iterdir()) == []


@pytest.mark.parametrize('command', ['exp3-smoke', 'onejev-compare-smoke'])
def test_synthetic_smoke_rejects_output_inside_real_directory(tmp_path, monkeypatch, command):
    monkeypatch.chdir(tmp_path)
    real = tmp_path / 'real'
    real.mkdir()
    monkeypatch.setenv('APPEALS_DATA_DIR', str(real))
    with pytest.raises(SystemExit) as failure:
        cli.main([command, '--out', str(real / 'synthetic')])
    assert failure.value.code == 2
    assert list(real.iterdir()) == []


def test_synthetic_check_data_rejects_real_state_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    real = tmp_path / 'real'
    real.mkdir()
    monkeypatch.setenv('APPEALS_DATA_DIR', str(real))
    monkeypatch.setattr(cli, 'SMOKE_RESULTS_DIR', real)
    config = Path(cli.REPO_ROOT) / 'experiments/configs/smoke.yaml'
    with pytest.raises(SystemExit) as failure:
        cli.main(['check-data', str(config), '--data', 'synthetic'])
    assert failure.value.code == 2
    assert list(real.iterdir()) == []


def test_synthetic_run_rejects_experiment_name_as_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    real = tmp_path / 'real'
    real.mkdir()
    monkeypatch.setenv('APPEALS_DATA_DIR', str(real))
    config = yaml.safe_load((Path(cli.REPO_ROOT) / 'experiments/configs/smoke.yaml').read_text())
    config.update(name=str(real / 'escaped'), split_name='safe')
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(SystemExit) as failure:
        cli.main(['run', str(path), '--stage', 'dev', '--data', 'synthetic', '--out', str(tmp_path / 'out')])
    assert failure.value.code == 2
    assert list(real.iterdir()) == []


def test_synthetic_curve_rejects_split_name_as_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    real = tmp_path / 'real'
    real.mkdir()
    monkeypatch.setenv('APPEALS_DATA_DIR', str(real))
    config = yaml.safe_load((Path(cli.REPO_ROOT) / 'experiments/configs/exp2.yaml').read_text())
    config['split_name'] = str(real / 'escaped')
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(SystemExit) as failure:
        cli.main(['curve', str(path), '--data', 'synthetic', '--out', str(tmp_path / 'out')])
    assert failure.value.code == 2
    assert list(real.iterdir()) == []


@pytest.mark.parametrize('command,source_flag', [('run', '--dev-sources'), ('compare', '--sources')])
def test_synthetic_rejects_source_as_path(tmp_path, monkeypatch, command, source_flag):
    monkeypatch.chdir(tmp_path)
    real = tmp_path / 'real'
    real.mkdir()
    monkeypatch.setenv('APPEALS_DATA_DIR', str(real))
    config = Path(cli.REPO_ROOT) / 'experiments/configs/smoke.yaml'
    stage = ['--stage', 'holdout'] if command == 'run' else []
    with pytest.raises(SystemExit) as failure:
        cli.main([command, str(config), *stage, '--data', 'synthetic', '--out', str(tmp_path / 'out'),
                  source_flag, str(real)])
    assert failure.value.code == 2
    assert list(real.iterdir()) == []


@pytest.mark.parametrize('command', ['run', 'compare'])
def test_synthetic_rejects_method_as_path(tmp_path, monkeypatch, command):
    monkeypatch.chdir(tmp_path)
    real = tmp_path / 'real'
    real.mkdir()
    monkeypatch.setenv('APPEALS_DATA_DIR', str(real))
    config = yaml.safe_load((Path(cli.REPO_ROOT) / 'experiments/configs/smoke.yaml').read_text())
    config['methods'] = [{'method': str(real)}]
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump(config))
    stage = ['--stage', 'dev'] if command == 'run' else []
    with pytest.raises(SystemExit) as failure:
        cli.main([command, str(path), *stage, '--data', 'synthetic', '--out', str(tmp_path / 'out')])
    assert failure.value.code == 2
    assert list(real.iterdir()) == []
