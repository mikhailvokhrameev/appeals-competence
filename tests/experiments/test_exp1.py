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
    assert pair['mcnemar_p'] is None and pair['diff_fbeta_ci'][1] > 0
    assert pair['mcnemar']['pvalue'] is None
    assert pair['mcnemar']['reason'] == 'repeated_groups'
    assert saved['robustness']['0.25']['best_by_fbeta'] == 'accurate'
    assert saved['robustness']['1.0']['pairs']
    assert saved['methods']['accurate']['cost_per_1000']['tokens_in'] == 10000
    assert saved['methods']['accurate']['subgroups']['banks']['fbeta'][0] == 1
    check_no_raw(saved, df)


def test_compare_reports_average_precision_for_decisions_and_scores(comparison_inputs):
    from appeals.experiments.exp1 import compare
    from sklearn.metrics import average_precision_score

    root, scores, df, split = comparison_inputs
    path = root / 'baseline' / 'holdout'
    manifest = json.loads((path / 'manifest.json').read_text())
    metrics = json.loads((path / 'metrics.json').read_text())
    manifest['score_kind'] = 'decision'
    metrics['threshold'] = None
    (path / 'manifest.json').write_text(json.dumps(manifest))
    (path / 'metrics.json').write_text(json.dumps(metrics))
    scores['baseline']['score'] = (scores['baseline']['score'] >= .5).astype(int)
    result = compare(root, scores, df, split, n_boot=10, n_permutations=10)
    labels = df.set_index('id').loc[split.holdout_ids, 'label'].to_numpy()
    for name in ('baseline', 'accurate'):
        aligned = scores[name].set_index('id').loc[split.holdout_ids, 'score']
        assert result['methods'][name]['metrics']['average_precision'][0] == pytest.approx(
            average_precision_score(labels, aligned))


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


def test_inference_separates_metrics_and_prespecified_family(comparison_inputs):
    from appeals.experiments.exp1 import compare
    root, scores, df, split = comparison_inputs
    r = compare(root, scores, df, split, n_boot=10, n_permutations=15)
    assert len(r['confirmatory_pairs']) == 8
    pair = r['pairs']['accurate vs baseline']
    assert 'supports_positive_difference' not in pair
    assert pair['mcnemar']['independent_rows'] is False
    assert r['methods']['accurate']['metrics']['interval_diagnostics']['precision']['degenerate']
    assert r['methods']['accurate']['metrics']['average_precision']
    assert r['manifest']['research_result'] is False


def test_cascade_controls_require_matching_frozen_component_specs():
    from appeals.experiments.exp1 import _cascade_control_sources
    from appeals.models.registry import resolve_spec
    first = resolve_spec({'method': 'llm_zero', 'scoring_mode': 'votes', 'n_runs': 3})
    second = resolve_spec({'method': 'llm_verify', 'scoring_mode': 'votes', 'n_runs': 3})
    declarations = {'cascade_first_stage': {'source': 'llm_zero', 'component': 'first_stage_spec'},
                    'cascade_verify_all': {'source': 'llm_verify', 'component': 'second_stage_spec'}}
    manifests = {'cascade': {'selected_spec': {'first_stage_spec': first, 'second_stage_spec': second}},
                 'llm_zero': {'selected_spec': dict(first)},
                 'llm_verify': {'selected_spec': dict(second)}}
    assert _cascade_control_sources(manifests, declarations) == {'cascade_first_stage': 'llm_zero', 'cascade_verify_all': 'llm_verify'}
    manifests['llm_verify']['selected_spec']['n_runs'] = 1
    assert _cascade_control_sources(manifests, declarations) == {'cascade_first_stage': 'llm_zero'}


@pytest.mark.parametrize('field,value', [('n_boot', 11), ('n_permutations', 16), ('pairs', [['a', 'b']]), ('controls', {})])
def test_frozen_comparison_rejects_post_freeze_change(field, value):
    from appeals.experiments.exp1 import _validate_comparison_contract
    frozen = {'n_boot': 10, 'n_permutations': 15, 'pairs': [['a', 'c']],
              'controls': {'stage': {'source': 'a', 'component': 'first_stage_spec'}}}
    requested = dict(frozen)
    requested[field] = value
    with pytest.raises(HarnessError, match='comparison protocol'):
        _validate_comparison_contract(frozen, requested)


@pytest.mark.parametrize('field,value', [('prompt_sha', 'changed'), ('parser_version', 'changed'),
                                         ('render_version', 999), ('n_runs', 1), ('scoring_mode', 'logprobs'),
                                         ('temperature', .1), ('method', 'llm_few')])
def test_control_contract_checks_complete_component_specs(field, value):
    from appeals.experiments.exp1 import _cascade_control_sources
    from appeals.models.registry import resolve_spec
    first = resolve_spec({'method': 'llm_zero', 'scoring_mode': 'votes', 'n_runs': 3})
    second = resolve_spec({'method': 'llm_verify', 'scoring_mode': 'votes', 'n_runs': 3})
    manifests = {'cascade': {'selected_spec': {'first_stage_spec': first, 'second_stage_spec': second}},
                 'llm_zero': {'selected_spec': first}, 'llm_verify': {'selected_spec': {**second, field: value}}}
    declarations = {'cascade_verify_all': {'source': 'llm_verify', 'component': 'second_stage_spec'}}
    assert _cascade_control_sources(manifests, declarations) == {}


def test_control_declarations_are_not_hardcoded():
    from appeals.experiments.exp1 import _cascade_control_sources
    assert _cascade_control_sources({}, {}) == {}


@pytest.mark.parametrize('key,value', [('fake', False), ('runtime', {'generation': 'other'}),
                                     ('llm', {'model': 'other-synthetic-backend'})])
def test_controls_refuse_different_execution_identity(key, value):
    from appeals.experiments.exp1 import _cascade_control_sources
    from appeals.models.registry import resolve_spec
    spec = resolve_spec({'method': 'llm_zero'})
    manifests = {'cascade': {'selected_spec': {'first_stage_spec': spec}}, 'llm_zero': {'selected_spec': spec}}
    identity = {'runtime': {'generation': 'synthetic'}, 'fake': True, 'llm': None}
    identities = {'cascade': identity, 'llm_zero': {**identity, key: value}}
    assert _cascade_control_sources(manifests, {'stage': {'source': 'llm_zero', 'component': 'first_stage_spec'}}, identities) == {}


@pytest.mark.parametrize('field', ['threshold', 'score_kind'])
def test_compare_rejects_post_holdout_selection_tampering(comparison_inputs, field, monkeypatch):
    from appeals.experiments.exp1 import compare, CONFIRMATORY_PAIRS
    from appeals.experiments.protocol import freeze_protocol, public_protocol
    from appeals.eval import harness
    root, scores, df, split = comparison_inputs
    contract = {'n_boot':10,'n_permutations':99999,'beta_robustness':[.25,1.],
                'pairs':[list(p) for p in CONFIRMATORY_PAIRS],
                'controls':{},'alpha':.05,'correction':'holm'}
    for name, frame in scores.items():
        directory=root/name/'holdout'
        manifest=json.loads((directory/'manifest.json').read_text())
        metrics=json.loads((directory/'metrics.json').read_text())
        manifest['score_kind']='uncalibrated_score'
        seal=freeze_protocol({'selected':manifest.get('selected_spec'),'comparison':contract},
                             {'threshold':metrics['threshold'],'frozen':{'score_kind':'uncalibrated_score'}}, {'identity':{}})
        manifest.update(public_protocol(seal))
        frame.attrs['frozen_protocol']=seal
        if name=='accurate':
            if field=='threshold': metrics['threshold']=.123
            else: manifest['score_kind']='decision'
        (directory/'manifest.json').write_text(json.dumps(manifest))
        (directory/'metrics.json').write_text(json.dumps(metrics))
    monkeypatch.setattr(harness,'_predict',lambda *a:pytest.fail('comparison must not predict'))
    with pytest.raises(HarnessError,match='selection contract'):
        compare(root,scores,df,split,n_boot=10)
    assert not (root/'comparison.json').exists()
