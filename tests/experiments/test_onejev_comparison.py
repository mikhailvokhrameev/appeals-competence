import json

import pytest

from appeals import cli


def test_synthetic_comparison_records_paired_folds_and_conditions(tmp_path):
    output = tmp_path / 'comparison'
    assert cli.main(['onejev-compare-smoke', '--out', str(output)]) == 0
    result = json.loads((output / 'summary.json').read_text())
    assert result['data_source'] == 'synthetic'
    assert result['backends'] == 'fake'
    assert result['latency_conditions']['batch_size'] == 1
    assert result['latency_conditions']['warmup'] == 0
    assert len(result['folds']) == 15
    for fold in result['folds']:
        assert fold['delta_fbeta'] == pytest.approx(fold['onejev']['fbeta'] - fold['llm_zero']['fbeta'])
        for name in ('onejev', 'llm_zero'):
            assert fold[name]['threshold'] is not None
            assert fold[name]['seconds'] >= 0


def test_synthetic_comparison_reports_backend_failure(tmp_path, monkeypatch):
    from appeals.models.onejev import OneJev, OneJevError

    def fail(*args, **kwargs):
        raise OneJevError('backend failed')

    monkeypatch.setattr(OneJev, 'predict_proba', fail)
    output = tmp_path / 'comparison'
    with pytest.raises(SystemExit):
        cli.main(['onejev-compare-smoke', '--out', str(output)])
    result = json.loads((output / 'summary.json').read_text())
    assert result['status'] == 'failed'
    assert result['error'] == 'onejev backend failure'
