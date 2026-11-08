import json

import numpy as np
import pandas as pd
import pytest

from appeals.eval.harness import HarnessError
from appeals.eval.results import check_no_raw




def test_compare_reports_pairs_against_best(comparison_inputs):
    from appeals.experiments.exp1 import compare

    root, scores, df, split = comparison_inputs
    result = compare(root, scores, df, split, n_boot=40)
    saved = json.loads((root / 'comparison.json').read_text())
    assert result == saved
    assert saved['best_by_fbeta'] == 'accurate'
    pair = saved['pairs']['accurate vs baseline']
    assert pair['mcnemar_p'] < .05 and pair['diff_fbeta_ci'][1] > 0
    assert saved['robustness']['0.25']['best_by_fbeta'] == 'accurate'
    assert saved['robustness']['1.0']['pairs']
    assert saved['methods']['accurate']['cost_per_1000']['tokens_in'] == 10000
    assert saved['methods']['accurate']['subgroups']['banks']['fbeta'][0] == 1
    check_no_raw(saved, df)


def test_compare_aligns_scores_by_id(comparison_inputs):
    from appeals.experiments.exp1 import compare

    root, scores, df, split = comparison_inputs
    first = compare(root, scores, df, split, n_boot=20)
    scores['accurate'] = scores['accurate'].sample(frac=1, random_state=1)
    assert compare(root, scores, df, split, n_boot=20) == first


@pytest.mark.parametrize('field', ['data_hash', 'split_fingerprint', 'beta', 'data_source'])
def test_compare_refuses_unpaired_manifests(comparison_inputs, field):
    from appeals.experiments.exp1 import compare

    root, scores, df, split = comparison_inputs
    path = root / 'baseline' / 'holdout' / 'manifest.json'
    manifest = json.loads(path.read_text())
    manifest[field] = 'mismatch'
    path.write_text(json.dumps(manifest))
    with pytest.raises(HarnessError):
        compare(root, scores, df, split, n_boot=10)
    assert not (root / 'comparison.json').exists()


@pytest.mark.parametrize('defect', ['duplicate', 'missing', 'nan', 'range'])
def test_compare_refuses_invalid_scores(comparison_inputs, defect):
    from appeals.experiments.exp1 import compare

    root, scores, df, split = comparison_inputs
    frame = scores['baseline']
    if defect == 'duplicate':
        scores['baseline'] = pd.concat([frame, frame.iloc[:1]])
    elif defect == 'missing':
        scores['baseline'] = frame.iloc[:-1]
    else:
        frame.loc[0, 'score'] = np.nan if defect == 'nan' else 1.1
    with pytest.raises(HarnessError):
        compare(root, scores, df, split, n_boot=10)


def test_robustness_keeps_dev_threshold(comparison_inputs):
    from appeals.experiments.exp1 import compare

    root, scores, df, split = comparison_inputs
    scores['accurate']['score'] = .4  # оптимизация на holdout вернула бы другой результат
    result = compare(root, scores, df, split, n_boot=10)
    for view in [result, *result['robustness'].values()]:
        assert view['methods']['accurate']['metrics']['fbeta'][0] == 0
