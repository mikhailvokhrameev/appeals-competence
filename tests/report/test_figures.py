import json

from PIL import Image
import pytest

from appeals.eval.results import check_no_raw



def test_figures_are_300dpi(exp1_synthetic_run, tmp_path):
    from appeals.report.figures import build_figures

    paths = build_figures('exp1', results_root=exp1_synthetic_run.parent, out=tmp_path / 'figures')
    assert len(paths) == 2
    for path in paths:
        with Image.open(path) as picture:
            assert picture.info['dpi'][0] >= 299
            assert picture.width >= 1500


def test_tables_contain_no_raw(exp1_synthetic_run, sample_df, tmp_path):
    from appeals.report.tables import build_tables

    paths = build_tables('exp1', results_root=exp1_synthetic_run.parent, out=tmp_path / 'tables')
    assert paths
    text = '\n'.join(p.read_text() for p in paths)
    check_no_raw({'table': text}, sample_df)
    assert 'Таблица 1.' in text and '95 %' in text and 'Банки' in text
    assert 'СИНТЕТИКА' in text


def test_real_figures_require_approved_results(exp1_synthetic_run, tmp_path):
    from appeals.report.figures import build_figures

    path = exp1_synthetic_run / 'comparison.json'
    payload = json.loads(path.read_text())
    payload['manifest']['data_source'] = 'real'
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='согласован'):
        build_figures('exp1', results_root=exp1_synthetic_run.parent, out=tmp_path / 'figures')


def test_percentile_interval_need_not_include_point_estimate(exp1_synthetic_run, tmp_path):
    from appeals.report.figures import build_figures

    path = exp1_synthetic_run / 'comparison.json'
    payload = json.loads(path.read_text())
    payload['methods']['accurate']['metrics']['fbeta'] = [.5, .6, .8]
    path.write_text(json.dumps(payload))
    assert len(build_figures('exp1', results_root=exp1_synthetic_run.parent, out=tmp_path / 'figures')) == 2


def test_tables_explain_ap_and_degenerate_intervals(exp1_synthetic_run, tmp_path):
    from appeals.report.tables import build_tables
    text = build_tables('exp1', results_root=exp1_synthetic_run.parent, out=tmp_path)[0].read_text()
    assert 'Average precision' in text
    assert 'гаранти' in text
    assert 'Holm' in text
    assert 'macro-F1' in text


def test_diagnostics_include_empty_and_degenerate_subgroups(exp1_synthetic_run, tmp_path):
    from appeals.eval.harness import _metrics_with_ci
    from appeals.eval.results import _dumps
    from appeals.report.tables import build_tables
    import numpy as np
    path = exp1_synthetic_run / 'comparison.json'
    data = json.loads(path.read_text())
    data['methods']['accurate']['subgroups']['banks'] = _metrics_with_ci(
        np.array([0, 0]), np.array([1, 0]), None, np.array(['g', 'g']), .5, 7, 1)
    empty = np.array([])
    data['methods']['accurate']['subgroups']['other'] = _metrics_with_ci(
        empty, empty, None, empty, .5, 7, 1)
    path.write_text(_dumps(data))
    text = build_tables('exp1', results_root=exp1_synthetic_run.parent, out=tmp_path)[0].read_text()
    assert '| accurate | Все | precision |' in text
    assert '| accurate | Банки | precision | 1 |' in text
    assert '| accurate | Прочие | precision | 0 |' in text
    assert '| 1 | 7 | True |' in text
    assert '| 0 | 0 | False |' in text


def test_load_report_masks_historical_dependent_mcnemar_in_all_views(tmp_path):
    import json
    from appeals.report import load_report

    path = tmp_path / 'exp1' / 'comparison.json'
    path.parent.mkdir()
    pair = {'mcnemar_p': 0.01, 'mcnemar': {'b': 3, 'c': 1, 'pvalue': 0.01, 'independent_rows': False}}
    original = {'manifest': {'data_source': 'synthetic'}, 'pairs': {'a vs b': pair},
                'robustness': {'1.0': {'pairs': {'a vs b': pair}}}}
    path.write_text(json.dumps(original))
    before = path.read_bytes()
    result, _, _ = load_report('exp1', tmp_path)
    for view in (result, result['robustness']['1.0']):
        item = view['pairs']['a vs b']
        assert item['mcnemar_p'] is None
        assert item['mcnemar']['pvalue'] is None
        assert item['mcnemar']['reason'] == 'historical_dependent_rows'
        assert (item['mcnemar']['b'], item['mcnemar']['c']) == (3, 1)
    assert path.read_bytes() == before
