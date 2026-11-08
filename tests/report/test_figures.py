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
