import pytest
from appeals.experiments.budget import build_execution_graph, summarize_budget, validate_budget


def test_nested_hybrid_budget():
    candidate = {'method': 'hybrid', 'cheap': {'method': 'encoder_lr'},
                 'llm': {'method': 'llm_few', 'scoring_mode': 'votes', 'k_shot': 2,
                         'n_runs': 3, 'max_tokens': 64}}
    protocol = {'grids': {'hybrid': [candidate]}, 'max_input_tokens_per_call': 128}
    folds = [dict(repeat=0, fold=0, train_idx=range(20), val_idx=range(5),
                  inner_folds=[(range(10), range(10))] * 2)]
    nodes = build_execution_graph(protocol, folds, stage='nested')
    estimate = summarize_budget(nodes)
    assert estimate['lr_fits'] == 12
    assert estimate['policy_optimizations'] == 3
    assert estimate['logical_llm_calls'] == 3 * (10 * 4 + 20 + 5)
    assert estimate['tokens'] == estimate['logical_llm_calls'] * 192
    limits = {'max_' + key: value for key, value in estimate.items()}
    validate_budget(estimate, limits)
    with pytest.raises(ValueError):
        validate_budget(estimate, {**limits, 'max_tokens': 1})
    with pytest.raises(ValueError):
        validate_budget(estimate, {})


def test_instrumented_selection_with_warm_cache(tmp_path, settings, monkeypatch):
    from collections import Counter
    from dataclasses import replace
    from tests.experiments.test_nested_cv import synthetic_dev
    from tests.models.llm.test_client import Transport
    from appeals.experiments.exp2 import GroupedSelectionProtocol
    from appeals.experiments.preflight import build_inner_folds
    from appeals.models import hybrid, registry
    from appeals.models.encoder import EncoderLR
    from appeals.models.llm.client import LLMClient

    dev = synthetic_dev().iloc[:48].copy()
    dev['text'] = 'synthetic ' + dev.id
    train, val = dev.iloc[:40], dev.iloc[40:]
    inner = build_inner_folds(train, inner_folds=2, seed=42)
    settings = replace(settings, fake_backends=True, llm_base_url='http://unused',
                       llm_api_key='test', llm_model='test')
    transport = Transport()
    client = LLMClient(settings, tmp_path / 'test.sqlite', transport=transport)
    monkeypatch.setattr(registry, '_llm_client', lambda _: client)
    observed = Counter()

    def spy(target, name, metric):
        original = getattr(target, name)
        def counted(*args, **kwargs):
            result = original(*args, **kwargs)
            observed[metric] += 1
            if metric == 'logical_llm_calls':
                observed['tokens'] += result.tokens_in + result.tokens_out
            return result
        monkeypatch.setattr(target, name, counted)
    spy(registry, 'build', 'build')
    spy(EncoderLR, 'fit', 'lr_fits')
    spy(EncoderLR, 'predict_proba', 'predict')
    spy(hybrid, 'fit_routing', 'policy_optimizations')
    spy(client, 'complete', 'logical_llm_calls')
    grid = [{'method': 'hybrid', 'cheap': {'method': 'encoder_lr'},
             'llm': {'method': 'llm_few', 'k_shot': 2, 'scoring_mode': 'votes',
                     'n_runs': 3, 'max_tokens': 64}}]
    schedule = [dict(train_idx=train.index, val_idx=val.index, inner_folds=inner)]
    nodes = build_execution_graph({'grids': {'hybrid': grid}, 'max_input_tokens_per_call': 128},
                                  schedule, stage='curve')
    budget = summarize_budget(nodes)
    for pass_number in range(2):
        observed.clear()
        before = transport.calls
        fitted = GroupedSelectionProtocol(grid, settings, inner_folds=2)(train, folds=inner)
        fitted.predict(val)
        assert observed['lr_fits'] == budget['lr_fits'] == 12
        assert observed['policy_optimizations'] == budget['policy_optimizations'] == 3
        assert 0 < observed['logical_llm_calls'] <= budget['logical_llm_calls']
        assert 0 < observed['tokens'] <= budget['tokens']
        assert observed['build'] == sum(n['operation'] == 'build' for n in nodes) == 27
        assert observed['predict'] > 0
        if pass_number == 0:
            cold = observed.copy()
            assert transport.calls > before
        else:
            assert observed == cold
            assert transport.calls == before


@pytest.mark.parametrize('limits', [{}, dict(max_lr_fits=0, max_policy_optimizations=0,
    max_logical_llm_calls=0, max_tokens=0, max_network_attempts=0)])
def test_budget_is_checked_before_first_build(limits, settings, monkeypatch):
    from appeals.cli import _research_budget
    from appeals.models import registry
    monkeypatch.setattr(registry, 'build', lambda *args: pytest.fail('premature build'))
    with pytest.raises(ValueError, match='budget'):
        _research_budget({'stage_limits': {'dev': limits}}, [
            dict(train_idx=range(8), val_idx=range(2), inner_folds=[(range(4), range(4))])
        ], stage='dev', settings=settings, grids={'encoder_lr': [{'method': 'encoder_lr'}]},
            n_dev=10, final_folds=[[(range(8), range(2))]])


def test_oversized_rendered_prompt_never_reaches_transport(settings):
    from dataclasses import replace
    from appeals.experiments.budget import request_context
    from appeals.models import registry
    prompt = registry.build({'method': 'llm_zero', 'scoring_mode': 'votes'},
                            replace(settings, fake_backends=True))
    with request_context(max_input_tokens=128, context_window=140, count_tokens=lambda _: 126):
        with pytest.raises(ValueError, match='context budget'):
            prompt.score('synthetic')
    assert prompt.client.calls == 0


def test_stage_schedules_are_separate():
    config = {'grids': {'llm_zero': [{'method': 'llm_zero', 'n_runs': 3,
                                     'scoring_mode': 'votes', 'max_tokens': 64}]},
              'max_input_tokens_per_call': 128, 'n_holdout': 10, 'n_dev': 48,
              'scenarios': {'llm_zero': ['a', 'b']}, 'probes': [{'requests': 4}]}
    def counts(stage):
        return summarize_budget(build_execution_graph(config, [], stage=stage))
    assert counts('holdout')['logical_llm_calls'] == 30
    assert counts('exp3')['policy_optimizations'] == 2
    assert counts('exp3')['logical_llm_calls'] == 0
    assert counts('probes')['network_attempts'] == 20
    with pytest.raises(ValueError):
        build_execution_graph({'max_input_tokens_per_call': 128}, [], stage='probes')
