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


REDUCED_CONFIG = CONFIG.with_name('exp2_reduced.yaml')


def test_reduced_curve_plan_counts_lr_fits_without_writing(tmp_path, capsys):
    out = tmp_path / 'out'
    assert cli.main([
        'curve', str(REDUCED_CONFIG), '--data', 'synthetic', '--fake', '--plan', '--out', str(out),
    ]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan['lr_fits'] == 1320
    assert plan['logical_llm_calls'] == plan['network_attempts'] == 0
    assert not out.exists()


def test_reduced_curve_saves_paired_dev_selection(tmp_path):
    assert cli.main([
        'curve', str(REDUCED_CONFIG), '--data', 'synthetic', '--fake', '--out', str(tmp_path),
    ]) == 0
    result = json.loads((tmp_path / '_state/runs/exp2_reduced/learning_curve.json').read_text())
    curves = result['curves']
    assert set(curves) == {'all_cb', 'tfidf_lr', 'encoder_lr'}
    keys = ('repeat', 'fold', 'target_size', 'actual_size', 'validation_size')
    control_folds = [[row[key] for key in keys] for row in curves['all_cb']]
    assert len(control_folds) == 60
    assert len({(repeat, fold) for repeat, fold, *_ in control_folds}) == 15
    for start in range(0, len(control_folds), 4):
        fold_sizes = control_folds[start:start + 4]
        assert [row[2] for row in fold_sizes] == [80, 160, 240, 'all']
        assert [row[3] for row in fold_sizes] == [80, 160, 240, 320]
    for name in ('tfidf_lr', 'encoder_lr'):
        candidates = result['candidate_grids'][name]
        assert [(spec['C'], spec['class_weight']) for spec in candidates] == [(1, None), (1, 'balanced')]
        assert [[row[key] for key in keys] for row in curves[name]] == control_folds
        assert all(row['status'] == 'evaluated'
                   and row['selected_spec'] in candidates and isinstance(row['threshold'], (int, float))
                   for row in curves[name])
    assert not list(tmp_path.rglob('holdout*'))
    assert not list(tmp_path.rglob('*.log'))


def test_reduced_curve_rejects_an_undeclared_base_version(tmp_path, capsys):
    protocol = yaml.safe_load((CONFIG.parent / 'protocol.yaml').read_text())
    protocol['protocol_version'] = 'unlisted'
    base = tmp_path / 'base.yaml'
    base.write_text(yaml.safe_dump(protocol))
    config = yaml.safe_load(REDUCED_CONFIG.read_text())
    config['protocol'] = str(base)
    profile = tmp_path / 'profile.yaml'
    profile.write_text(yaml.safe_dump(config))
    with pytest.raises(SystemExit) as exc:
        cli.main(['curve', str(profile), '--data', 'synthetic', '--fake', '--plan'])
    assert exc.value.code == 2
    assert 'ConfigError' in capsys.readouterr().err
