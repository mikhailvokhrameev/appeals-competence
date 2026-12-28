import json

import pytest

from appeals import cli


def test_synthetic_experiment_three_runs_once_and_reports_quality(tmp_path):
    output = tmp_path / 'exp3'
    assert cli.main(['exp3-smoke', '--out', str(output)]) == 0
    result = json.loads((output / 'summary.json').read_text())
    assert result['data_source'] == 'synthetic'
    assert result['deployment_point_admitted'] is False
    point = result['scenarios'][0]
    assert point['keep_share'] + point['cut_share'] + point['review_share'] == pytest.approx(1)
    assert all(point[name] > 0 for name in ('keep_share', 'cut_share', 'review_share'))
    assert 'precision_keep' in point and 'cb_share_cut' in point
    assert result['protocol_hash']
    assert result['source_protocol_hash'] != result['protocol_hash']
    with pytest.raises(SystemExit):
        cli.main(['exp3-smoke', '--out', str(output)])


def test_exp3_requires_artifact(tmp_path, monkeypatch, capsys):
    from appeals.eval import harness

    monkeypatch.setattr(harness, "run_holdout", lambda *args, **kwargs: harness.HoldoutResult(None, {}, {}, None))
    output = tmp_path / "exp3"
    with pytest.raises(SystemExit) as exc:
        cli.main(["exp3-smoke", "--out", str(output)])
    assert exc.value.code == 2
    assert "ошибка:" in capsys.readouterr().err
    assert not (output / "summary.json").exists()
