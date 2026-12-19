import json
from pathlib import Path

import yaml

from appeals import cli
from appeals.models import registry


def test_synthetic_run_never_constructs_real_llm(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('APPEALS_DATA_DIR', str(tmp_path / 'real'))
    monkeypatch.setenv('LLM_BASE_URL', 'https://example.invalid')
    monkeypatch.setenv('LLM_API_KEY', 'example')
    monkeypatch.setenv('LLM_MODEL', 'example')
    monkeypatch.delenv('APPEALS_FAKE_BACKENDS', raising=False)

    def forbidden(*args, **kwargs):
        raise AssertionError('synthetic execution reached the real LLM')

    monkeypatch.setattr(registry, 'LLMClient', forbidden)
    config = yaml.safe_load((Path(cli.REPO_ROOT) / 'experiments/configs/smoke.yaml').read_text())
    config['methods'] = [{'method': 'llm_zero'}]
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump(config))
    out = tmp_path / 'out'
    assert cli.main(['run', str(path), '--stage', 'dev', '--data', 'synthetic', '--out', str(out)]) == 0
    state = json.loads((out / '_state/runs/smoke/llm_zero/dev.json').read_text())
    assert state['llm'] == {'fake': True}
    assert not (tmp_path / 'real').exists()
