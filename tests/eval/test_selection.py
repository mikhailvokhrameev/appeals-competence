import copy

import numpy as np
import pytest

from appeals.eval.harness import HarnessError, run_dev
from appeals.eval.metrics import best_threshold
from appeals.models import registry
from appeals.models.trivial import AllCB


def test_threshold_includes_reject_everyone():
    assert best_threshold([0, 0], [.2, 1.]) > 1


@pytest.mark.parametrize('value', [-.01, 1.01, np.inf, np.nan])
def test_invalid_scores_rejected(sample_df, sample_split, settings, value):
    class Bad(AllCB):
        def predict_proba(self, texts, meta):
            return np.full(len(texts), value)
    with registry.override('bad', Bad), pytest.raises(HarnessError):
        run_dev({'method': 'bad'}, sample_df, sample_split, settings)


@pytest.mark.parametrize('corruption', ['missing', 'overlap', 'holdout', 'duplicate'])
def test_oof_invalid_split_rejected_before_fit(sample_df, sample_split, settings, corruption):
    split = copy.deepcopy(sample_split)
    train, val = split.folds[0][0]
    if corruption == 'missing':
        val.pop()
    elif corruption == 'overlap':
        train.append(val[0])
    elif corruption == 'holdout':
        train.append(split.holdout_ids[0])
    else:
        val.append(val[0])
    class NeverFit(AllCB):
        def fit(self, *args):
            pytest.fail('invalid split reached fit')
    with registry.override('never', NeverFit), pytest.raises(HarnessError):
        run_dev({'method': 'never'}, sample_df, split, settings)


def test_selection_persists_constructor_defaults(sample_df, sample_split, settings):
    from appeals.eval.selection import select_method
    result = select_method([{'method': 'tfidf_lr', 'C': 1.}], sample_df, sample_split, settings, .5)
    assert result.selected_spec['class_weight'] == 'balanced'
    assert result.selected_spec['seed'] == 20261022
    assert result.dev.dev_metrics['estimate_kind'] == 'optimistic_tuning_oof'


def test_binary_decisions_have_no_threshold(sample_df, sample_split, settings):
    class Decisions(AllCB):
        def frozen_state(self):
            return {'score_kind': 'binary_decision'}
    with registry.override('decisions', Decisions):
        dev = run_dev({'method': 'decisions'}, sample_df, sample_split, settings)
    assert dev.threshold is None
    assert dev.dev_metrics['recall'] == 1


def test_selection_quality_precedes_cost(sample_df, sample_split, settings):
    from appeals.eval.selection import select_method
    class Candidate(AllCB):
        def __init__(self, good=False, settings=None):
            super().__init__()
            self.good = good
        def fit(self, texts, labels, meta):
            self.cost.llm_calls = 10 if self.good else 0
            return self
        def predict_proba(self, texts, meta):
            labels = sample_df.drop_duplicates('text').set_index('text').loc[texts, 'label'].to_numpy()
            return labels.astype(float) if self.good else np.ones(len(texts))
    with registry.override('candidate', Candidate):
        selected = select_method([{'method': 'candidate', 'good': False},
                                  {'method': 'candidate', 'good': True}], sample_df, sample_split, settings)
    assert selected.selected_spec['good'] is True


def test_selection_uses_canonical_order_when_quality_and_calls_tie(sample_df, sample_split, settings):
    from appeals.eval.selection import select_method

    class Candidate(AllCB):
        def __init__(self, choice, settings=None):
            super().__init__()
            self.choice = choice

        def predict_proba(self, texts, meta):
            self.cost.llm_calls += len(texts)
            self.cost.tokens_in += 100 * len(texts) if self.choice == 0 else 0
            return super().predict_proba(texts, meta)

    with registry.override('candidate', Candidate):
        result = select_method([{'method': 'candidate', 'choice': 1},
                                {'method': 'candidate', 'choice': 0}],
                               sample_df, sample_split, settings)
    assert result.selected_spec['choice'] == 0


def test_pooled_oof_threshold_not_median_of_repeat_optima(sample_df, sample_split, settings):
    from appeals.eval.metrics import binary_metrics
    count = 0
    class Changing(AllCB):
        def predict_proba(self, texts, meta):
            nonlocal count
            repeat = count // len(sample_split.folds[0])
            count += 1
            labels = sample_df.drop_duplicates('text').set_index('text').loc[texts, 'label'].to_numpy()
            return np.where(labels, .2 if repeat == 0 else .9, .1 if repeat == 0 else .8)
    with registry.override('changing', Changing):
        dev = run_dev({'method': 'changing'}, sample_df, sample_split, settings)
    labels = sample_df.set_index('id').loc[dev.oof.id, 'label'].to_numpy()
    scores = dev.oof.score.to_numpy()
    exact = best_threshold(labels, scores)
    assert exact != pytest.approx(np.median([.2, .9]))
    assert dev.threshold == exact
    assert dev.dev_metrics['fbeta'] == binary_metrics(labels, scores >= exact)['fbeta']


def test_selection_refuses_seed_search(sample_df, sample_split, settings):
    from appeals.eval.selection import select_method
    with pytest.raises(HarnessError, match='seed'):
        select_method([{'method': 'tfidf_lr', 'seed': 1}, {'method': 'tfidf_lr', 'seed': 2}],
                      sample_df, sample_split, settings)


def test_declared_tfidf_space_is_executable(sample_df, sample_split, settings):
    import yaml
    from pathlib import Path
    from appeals.eval.selection import declared_candidates, select_method
    protocol = yaml.safe_load(Path('experiments/configs/protocol.yaml').read_text())
    specs = declared_candidates('tfidf_lr', protocol)
    assert len(specs) == 10
    result = select_method(specs[:2], sample_df, sample_split, settings)
    assert result.selected_spec['max_iter'] == 2000
    assert result.selected_spec['sublinear_tf'] is True


def test_unsupported_protocol_fields_fail_closed():
    from appeals.eval.selection import declared_candidates
    with pytest.raises(HarnessError, match='unsupported'):
        declared_candidates('tfidf_lr', {'methods': {'tfidf_lr': {
            'candidates': [{'unknown_parameter': 1}], 'fixed_proposal': {}}}})


def test_legacy_band_quality_is_never_traded_for_cost():
    import pandas as pd
    from appeals.eval.harness import DevResult, select_band
    from appeals.models.base import CostLog
    def result(f, calls):
        return DevResult(pd.DataFrame(), .5, [], {'fbeta': f, 'stages': {'llm_share': calls}},
                         CostLog(llm_calls=calls), {})
    assert select_band({(.1, .9): result(.900, 20), (.2, .8): result(.895, 0)}) == (.1, .9)


def test_all_cb_is_a_ready_binary_decision(sample_df, sample_split, settings):
    dev = run_dev({'method': 'all_cb'}, sample_df, sample_split, settings)
    assert dev.score_kind == 'decision'
    assert dev.threshold is None


def test_holdout_content_cannot_change_selection(sample_df, sample_split, settings):
    from appeals.eval.selection import select_method
    candidates = [{'method': 'tfidf_lr', 'C': .1}, {'method': 'tfidf_lr', 'C': 1.}]
    before = select_method(candidates, sample_df, sample_split, settings)
    changed = sample_df.copy()
    mask = changed.id.isin(sample_split.holdout_ids)
    changed.loc[mask, 'text'] = 'синтетический полностью изменённый текст'
    changed.loc[mask, 'label'] = 1 - changed.loc[mask, 'label']
    after = select_method(candidates, changed, sample_split, settings)
    assert after.selected_spec == before.selected_spec
    assert after.threshold == before.threshold
    for a, b in zip(before.candidate_results, after.candidate_results):
        assert a.oof.equals(b.oof)


def test_original_group_leak_refused_before_fit(sample_df, sample_split, settings):
    split = copy.deepcopy(sample_split)
    train, val = split.folds[0][0]
    split.groups[val[0]] = split.groups[train[0]]
    with pytest.raises(HarnessError, match='групп'):
        run_dev({'method': 'all_cb'}, sample_df, split, settings)


def test_llm_full_resolution_includes_wrapped_defaults():
    spec = registry.resolve_spec({'method': 'llm_zero', 'scoring_mode': 'votes'})
    assert spec['n_runs'] == 3
    assert spec['seed'] == 20261022
    assert spec['temperature'] == 0.7


def test_fractional_binary_decision_is_invalid(sample_df, sample_split, settings):
    class Fraction(AllCB):
        def frozen_state(self):
            return {'score_kind': 'binary_decision'}
        def predict_proba(self, texts, meta):
            return np.full(len(texts), .5)
    with registry.override('fraction', Fraction), pytest.raises(HarnessError):
        run_dev({'method': 'fraction'}, sample_df, sample_split, settings)


def test_decision_contract_and_unknown_kind(sample_df, sample_split, settings):
    class Decision(AllCB):
        def frozen_state(self):
            return {'score_kind': 'decision'}
    with registry.override('decision', Decision):
        dev = run_dev({'method': 'decision'}, sample_df, sample_split, settings)
    assert dev.threshold is None
    assert dev.score_kind == 'decision'
    class Unknown(Decision):
        def frozen_state(self):
            return {'score_kind': 'nonsense'}
    with registry.override('unknown', Unknown), pytest.raises(HarnessError, match='score_kind'):
        run_dev({'method': 'unknown'}, sample_df, sample_split, settings)


def test_nested_seed_search_rejected_before_fit(sample_df, sample_split, settings):
    from appeals.eval.selection import select_method
    candidates = [{'method': 'hybrid', 'band': [.2, .8],
                   'cheap': {'method': 'tfidf_lr', 'seed': seed},
                   'llm': {'method': 'llm_zero'}} for seed in [1, 2]]
    with pytest.raises(HarnessError, match='seed'):
        select_method(candidates, sample_df, sample_split, settings)


@pytest.mark.parametrize('name,count', [('encoder_lr', 10), ('llm_zero', 1), ('llm_few', 3)])
def test_declared_encoder_llm_spaces_preserve_contract(name, count):
    from pathlib import Path
    import yaml
    from appeals.eval.selection import declared_candidates
    protocol = yaml.safe_load(Path('experiments/configs/protocol.yaml').read_text())
    specs = declared_candidates(name, protocol)
    assert len(specs) == count
    for spec in specs:
        for key, value in protocol['methods'][name]['fixed_proposal'].items():
            assert spec[key] == value


def test_holdout_score_contract_checked_before_predict(sample_df, sample_split, settings, tmp_path):
    from appeals.eval.harness import prepare_holdout
    class Mutable(AllCB):
        kind = 'decision'
        def frozen_state(self):
            return {'score_kind': self.kind}
        def predict_proba(self, texts, meta):
            if self.kind != 'decision':
                pytest.fail('changed score contract reached holdout prediction')
            return super().predict_proba(texts, meta)
    with registry.override('mutable', Mutable):
        dev = run_dev({'method': 'mutable'}, sample_df, sample_split, settings)
        Mutable.kind = 'uncalibrated_score'
        pending = prepare_holdout({'method': 'mutable'}, dev, sample_df, sample_split, settings, tmp_path)
        assert pending.frozen['score_kind'] == 'decision'  # restored immutable class state
        pending.reservation.finish('failed')


def test_holdout_fractional_decision_rejected_with_reservation(sample_df, sample_split, settings, tmp_path, monkeypatch):
    from appeals.eval.harness import prepare_holdout
    class Mutable(AllCB):
        fraction = False
        def frozen_state(self):
            return {'score_kind': 'binary_decision'}
        def predict_proba(self, texts, meta):
            return np.full(len(texts), .5 if self.fraction else 1.)
    with registry.override('mutable', Mutable):
        dev = run_dev({'method': 'mutable'}, sample_df, sample_split, settings)
        monkeypatch.setattr('appeals.eval.harness._predict', lambda method, texts, meta: np.full(len(texts), .5))
        with pytest.raises(HarnessError, match='0 или 1'):
            prepare_holdout({'method': 'mutable'}, dev, sample_df, sample_split, settings, tmp_path / 'locks')
    assert list((tmp_path / 'locks').rglob('reservation.json'))


@pytest.mark.parametrize('name', ['encoder_lr', 'llm_zero', 'llm_few'])
def test_resolved_protocol_specs_run_with_verified_metadata(name, sample_df, sample_split, settings):
    from pathlib import Path
    import yaml
    import hashlib
    from appeals.eval.selection import declared_candidates
    from appeals.models.llm.prompting import RENDER_VERSION
    protocol = yaml.safe_load(Path('experiments/configs/protocol.yaml').read_text())
    fixed = protocol['methods'][name]['fixed_proposal']
    if name == 'encoder_lr':
        fixed['embedder_artifact'] = 'fake'
    else:
        fixed['parser_version'] = hashlib.sha256(Path('src/appeals/models/llm/client.py').read_bytes()).hexdigest()
        fixed['render_version'] = RENDER_VERSION
    spec = declared_candidates(name, protocol)[0]
    from dataclasses import replace
    from appeals.eval.selection import select_method
    result = select_method([spec], sample_df, sample_split, replace(settings, fake_backends=True))
    assert all(result.selected_spec[k] == v for k, v in spec.items())


def test_unknown_score_kind_is_rejected(sample_df, sample_split, settings):
    class Unknown(AllCB):
        def frozen_state(self):
            return {'score_kind': 'nonsense'}
    with registry.override('unknown', Unknown), pytest.raises(HarnessError, match='score_kind'):
        run_dev({'method': 'unknown'}, sample_df, sample_split, settings)


def test_unverified_encoder_artifact_refused_before_backend(settings):
    from dataclasses import replace
    with pytest.raises(ValueError, match="embedder_artifact"):
        registry.build({'method': 'encoder_lr', 'embedder_artifact': 'TODO_private_verified_fingerprint'},
                       replace(settings, fake_backends=True))


@pytest.mark.parametrize('field,value', [('parser_version', 'TODO_16F'), ('render_version', 'TODO_16F'),
                                        ('prompt_sha', 'incorrect'), ('selection_policy', 'choose_on_val')])
def test_llm_contract_metadata_is_verified(settings, field, value):
    from dataclasses import replace
    with pytest.raises(ValueError, match=field):
        registry.build({'method': 'llm_zero', field: value}, replace(settings, fake_backends=True))


def test_learned_policy_resolver_expands_component_pairs():
    from appeals.eval.selection import declared_candidates
    protocol = {'methods': {
        'encoder_lr': {'candidates': [{'C': 1.}], 'fixed_proposal': {}},
        'llm_few': {'candidates': [{'k_shot': 2}], 'fixed_proposal': {'prompt': 'experiments/prompts/classify_v1.md'}},
        'hybrid': {'candidates': [{'encoder_candidate': 0, 'few_candidate': 0, 'routing': 'exact_group_oof'}],
                   'fixed_proposal': {'failure_policy': 'abort_incomplete_scores'}}}}
    spec = declared_candidates('hybrid', protocol)[0]
    assert spec['cheap']['method'] == 'encoder_lr'
    assert spec['llm']['k_shot'] == 2
    assert spec['method'] == 'hybrid'


def test_verification_control_is_independent_method(settings):
    import dataclasses
    from appeals.models import registry
    method = registry.build({'method': 'llm_verify', 'scoring_mode': 'votes', 'n_runs': 3},
                            dataclasses.replace(settings, fake_backends=True))
    assert method.name == 'llm_verify'
    assert method.prompt_path.name == 'verify_v1.md'
    assert method.frozen_state()['n_runs'] == 3


def test_resolved_component_cascade_builds(settings):
    import dataclasses
    first = {'method': 'llm_zero', 'scoring': 'votes', 'n_runs': 3}
    second = {'method': 'llm_verify', 'scoring': 'votes', 'n_runs': 3}
    spec = registry.resolve_spec({'method': 'cascade', 'first_stage_spec': first, 'second_stage_spec': second})
    model = registry.build(spec, dataclasses.replace(settings, fake_backends=True))
    assert model.name == 'cascade'


@pytest.mark.parametrize('first,second', [
    ({'method': 'llm_zero', 'scoring': 'votes'}, {'method': 'all_cb'}),
    ({'method': 'all_cb', 'scoring': 'votes'}, {'method': 'llm_verify', 'scoring': 'votes'}),
    ({'method': 'llm_zero', 'scoring': 'label_logprobs'}, {'method': 'llm_verify', 'scoring': 'votes'}),
    ({'method': 'llm_zero', 'scoring': 'votes'}, {'method': 'llm_zero', 'scoring': 'votes'}),
    ({'method': 'llm_zero', 'scoring': 'votes'}, {'method': 'llm_verify', 'prompt': 'experiments/prompts/classify_v1.md', 'scoring': 'votes'}),
])
def test_nested_cascade_rejects_incompatible_stages(first, second, settings):
    import dataclasses
    with pytest.raises(ValueError, match='cascade'):
        registry.build({'method': 'cascade', 'first_stage_spec': first, 'second_stage_spec': second},
                       dataclasses.replace(settings, fake_backends=True))


def test_nested_cascade_accepts_explicit_verification_prompt(settings):
    import dataclasses
    spec = {'method': 'cascade', 'first_stage_spec': {'method': 'llm_zero', 'scoring': 'votes'},
            'second_stage_spec': {'method': 'llm_zero', 'prompt': registry.DEFAULT_VERIFY_PROMPT,
                                  'scoring': 'votes', 'n_runs': 3, 'temperature': .7}}
    model = registry.build(registry.resolve_spec(spec), dataclasses.replace(settings, fake_backends=True))
    assert model.cheap.frozen_state()['scoring'] == 'votes'
    assert model.llm.prompt_path.name == 'verify_v1.md'
