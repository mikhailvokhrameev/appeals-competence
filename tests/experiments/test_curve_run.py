import json
from pathlib import Path

import pytest
import yaml

from appeals import cli


CONFIG = Path(__file__).resolve().parents[2] / 'experiments/configs/exp2.yaml'


def test_curve_command_saves_paired_dev_results_without_holdout(tmp_path, monkeypatch):
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg['methods'] = ['all_cb', 'llm_zero']
    cfg['protocol'] = str(CONFIG.parent / 'protocol.yaml')
    path = tmp_path / 'curve.yaml'
    path.write_text(yaml.safe_dump(cfg))
    monkeypatch.delenv('APPEALS_DATA_DIR', raising=False)
    monkeypatch.delenv('APPEALS_FAKE_BACKENDS', raising=False)
    out = tmp_path / 'out'
    assert cli.main(['curve', str(path), '--data', 'synthetic', '--fake', '--out', str(out)]) == 0
    result = json.loads((out / '_state/runs/exp2/learning_curve.json').read_text())
    assert result['data_source'] == 'synthetic'
    assert set(result['curves']) == {'all_cb', 'llm_zero'}
    first, second = result['curves'].values()
    assert len(first) == len(second) == 60
    assert all(row['status'] == 'evaluated' for row in first + second)
    assert all('selected_spec' in row and 'threshold' in row for row in first + second)
    assert result['runtime']['code'] and result['lock_sha256']
    keys = ('repeat', 'fold', 'target_size', 'actual_size', 'validation_size')
    assert [[r[k] for k in keys] for r in first] == [[r[k] for k in keys] for r in second]
    assert not list(out.rglob('holdout*'))
    assert not list(out.rglob('*.log'))
    before = (out / '_state/runs/exp2/learning_curve.json').read_bytes()
    with pytest.raises(SystemExit):
        cli.main(['curve', str(path), '--data', 'synthetic', '--fake', '--out', str(out)])
    assert (out / '_state/runs/exp2/learning_curve.json').read_bytes() == before


def test_curve_rejects_fake_backends_on_real_data(tmp_path, monkeypatch):
    monkeypatch.setenv('APPEALS_DATA_DIR', str(tmp_path / 'private'))
    with pytest.raises(SystemExit) as exc:
        cli.main(['curve', str(CONFIG), '--fake'])
    assert exc.value.code == 2
    assert not (tmp_path / 'private').exists()
