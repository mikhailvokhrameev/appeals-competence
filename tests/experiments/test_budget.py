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
    client = LLMClient(settings, tmp_path / 'test.sqlite', transport=transport, synthetic_transport=True)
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
        from appeals.experiments.execution import execute_job, index_graph
        job = next(n for n in nodes if n['operation'] == 'outer_selection')
        with execute_job(index_graph(nodes), job):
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


def test_curve_admits_all_prepared_methods_before_first_build(settings, monkeypatch):
    from dataclasses import replace
    from tests.experiments.test_nested_cv import synthetic_dev
    from appeals.experiments import exp2
    from appeals.models import registry
    dev = synthetic_dev().iloc[:48]
    ensembles = []
    for method in ('all_cb', 'encoder_lr'):
        selection = exp2.GroupedSelectionProtocol([{'method': method}],
                    replace(settings, fake_backends=True), inner_folds=2)
        ensembles.append(exp2.prepare_learning_curve(dev, outer_folds=[(range(32),range(32,48))],
                         train_sizes=('all',), selection_protocol=selection))
    limits = {k: 0 for k in ('max_lr_fits','max_policy_optimizations','max_logical_llm_calls',
                              'max_tokens','max_network_attempts')}
    monkeypatch.setattr(registry, 'build', lambda *a: pytest.fail('built before full curve admission'))
    with pytest.raises(ValueError, match='curve:.*lr_fits'):
        exp2.evaluate_learning_curves(ensembles, protocol={'synthetic_budget': {'curve': limits}})


def test_bound_exp3_requires_budget_before_optimization(sample_df, sample_split, settings, monkeypatch):
    from dataclasses import replace
    from appeals.eval import harness
    from appeals.experiments import exp3
    settings = replace(settings, fake_backends=True)
    spec = {'method':'tfidf_lr'}
    dev = harness.run_dev(spec, sample_df, sample_split, settings)
    harness.bind_dev_protocol(dev, {'declared_protocol': {}}, [])
    monkeypatch.setattr(exp3, 'fit_three_way', lambda *a, **kw: pytest.fail('premature optimization'))
    with pytest.raises(ValueError, match='exp3:.*budget'):
        harness.bind_three_way_policies(spec, dev, sample_df, sample_split, settings,
            [{'x':.9,'y_max':.1,'basis':'synthetic'}], lock_dir=settings.data_dir / 'locks')


def test_direct_probe_requires_own_admission_and_context(settings, tmp_path):
    from dataclasses import replace
    from tests.models.llm.test_client import Transport
    from appeals.models.llm.client import LLMClient
    from appeals.experiments.budget import request_context
    transport = Transport()
    settings = replace(settings, llm_base_url='http://unused', llm_api_key='test', llm_model='test')
    client = LLMClient(settings, tmp_path / 'cache.sqlite', transport=transport, synthetic_transport=True)
    with request_context(max_input_tokens=128, context_window=192, count_tokens=lambda _: 3,
                         stage='dev', calls=1):
        with pytest.raises(ValueError, match='probes:'):
            client.supports_logprobs()
    with request_context(max_input_tokens=128, context_window=192, count_tokens=lambda _: 200,
                         stage='probes', calls=1):
        with pytest.raises(ValueError, match='probes:.*context'):
            client.supports_logprobs()
    assert transport.calls == 0


def test_exp3_reserves_incremental_stage_two_calls_separately():
    hybrid = {'method': 'hybrid', 'cheap': {'method': 'encoder_lr'},
              'llm': {'method': 'llm_few','k_shot':2,'scoring_mode':'votes','n_runs':3}}
    config = {'grids': {'hybrid': [hybrid]}, 'n_dev': 48, 'n_holdout': 10,
              'scenarios': {'hybrid': ['a','b']}, 'max_input_tokens_per_call': 128}
    exp3 = summarize_budget(build_execution_graph(config, [], stage='exp3'))
    assert exp3['policy_optimizations'] == 2
    assert exp3['logical_llm_calls'] == 30


def test_technical_probe_schedule_consumes_declared_requests(settings):
    from dataclasses import replace
    from appeals.experiments.budget import run_technical_probes
    from appeals.models.llm.client import FakeLLM
    transport = FakeLLM()
    config = {'synthetic_budget': {'probes': {
        'max_lr_fits': 0, 'max_policy_optimizations': 0, 'max_logical_llm_calls': 2,
        'max_tokens': 384, 'max_network_attempts': 10}},
        'search': {'budget': {'max_input_tokens_per_call': 128}}}
    def request(spec):
        return transport.complete([{'role':'user','content':'synthetic'}],
                                  temperature=.7, logprobs=False, max_tokens=64)
    run_technical_probes(config, settings=replace(settings, fake_backends=True),
                         probes=[{'requests': 2}], request=request)
    assert transport.calls == 2
    with pytest.raises(ValueError, match='probes:.*budget'):
        run_technical_probes(config, settings=replace(settings, fake_backends=True),
                             probes=[{'requests': 3}], request=request)
    assert transport.calls == 2


@pytest.mark.parametrize('admitted,limits,expected', [
    (False, {'max_lr_fits': 1000, 'max_policy_optimizations': 0, 'max_logical_llm_calls': 0,
             'max_tokens': 0, 'max_network_attempts': 0}, 'author admission'),
    (True, {'max_lr_fits': 1, 'max_policy_optimizations': 0, 'max_logical_llm_calls': 0,
             'max_tokens': 0, 'max_network_attempts': 0}, r'lr_fits 90 \(limit 1\)'),
    (True, {}, 'missing.*max_lr_fits')])
def test_direct_nested_requires_admitted_numerical_schedule(settings, monkeypatch, admitted, limits, expected):
    from appeals.experiments.nested_cv import build_nested_folds, evaluate_nested
    from tests.experiments.test_nested_cv import synthetic_dev
    from appeals.models import registry
    dev = synthetic_dev()
    monkeypatch.setattr(registry, 'build', lambda *a: pytest.fail('premature model construction'))
    with pytest.raises(ValueError, match=expected):
        evaluate_nested(dev, folds=build_nested_folds(dev, seed=41),
                        candidates=[{'method':'encoder_lr'}], settings=settings, beta=.5,
                        protocol={'execution_admitted':admitted, 'stage_limits':{'nested':limits}})


def test_two_method_policy_roster_preflight_precedes_any_fit_or_save(sample_df, sample_split, settings, monkeypatch):
    from dataclasses import replace
    from appeals.eval import harness
    from appeals.experiments import exp3
    settings = replace(settings, fake_backends=True)
    names = ['tfidf_lr', 'encoder_lr']
    limits = {'max_lr_fits':0, 'max_policy_optimizations':1, 'max_logical_llm_calls':0,
              'max_tokens':0, 'max_network_attempts':0}
    declared = {'three_outcomes':{'methods': names, 'scenarios':[{'x':.9,'y_max':.1,'basis':'synthetic'}]}, 'synthetic_budget':{'exp3':limits}}
    jobs = []
    for name in names:
        spec = {'method':name}
        dev = harness.run_dev(spec, sample_df, sample_split, settings)
        harness.bind_dev_protocol(dev, {'declared_protocol':declared}, [])
        jobs.append((spec, dev, [{'x':.9,'y_max':.1,'basis':'synthetic'}]))
    files = {p:p.read_bytes() for p in settings.data_dir.rglob('protocol.json')}
    monkeypatch.setattr(exp3, 'fit_three_way', lambda *a, **kw: pytest.fail('premature scenario fit'))
    for spec, dev, cases in jobs:
        with pytest.raises(ValueError, match='complete declared'):
            harness.bind_three_way_policies(spec, dev, sample_df, sample_split, settings, cases,
                                            lock_dir=settings.data_dir / 'locks')
    with pytest.raises(ValueError, match=r'policy_optimizations 2 \(limit 1\)'):
        harness.bind_three_way_policy_batch(jobs, sample_df, sample_split, settings,
                                            lock_dir=settings.data_dir / 'locks')
    assert files == {p:p.read_bytes() for p in settings.data_dir.rglob('protocol.json')}


@pytest.mark.parametrize('synthetic_transport,expected_calls,expected_error', [
    (True, 5, r'network attempt 6 exceeds per-request limit 5'),
    (False, 0, r'real transport requires explicit real-stage admission')])
def test_probe_transport_enforces_backend_and_actual_retries(settings,tmp_path,synthetic_transport,
                                                            expected_calls, expected_error):
    from dataclasses import replace
    from tests.models.llm.test_client import Transport, StatusError
    from appeals.models.llm.client import LLMClient
    from appeals.experiments.budget import run_technical_probes
    transport = Transport(StatusError(503))
    settings = replace(settings, fake_backends=True, llm_base_url='http://unused',
                       llm_api_key='test', llm_model='test')
    limits = {'max_lr_fits':0, 'max_policy_optimizations':0, 'max_logical_llm_calls':1,
              'max_tokens':192, 'max_network_attempts':5}
    protocol = {'execution_admitted':False, 'synthetic_budget':{'probes':limits},
                'search':{'budget':{'max_input_tokens_per_call':128}}}
    client = LLMClient(settings, tmp_path/'cache.sqlite', transport=transport,
                       synthetic_transport=synthetic_transport, max_retries=6,
                       sleep=lambda seconds: None)
    def request(_):
        return client.complete([{'role':'user','content':'synthetic'}],temperature=0)
    with pytest.raises(ValueError, match=expected_error):
        run_technical_probes(protocol, settings=settings, probes=[{'requests':1}], request=request)
    assert transport.calls == expected_calls


def test_single_method_requires_all_sealed_scenarios(sample_df, sample_split, settings, monkeypatch):
    from dataclasses import replace
    from appeals.eval import harness
    from appeals.experiments import exp3

    settings = replace(settings, fake_backends=True)
    spec = {'method': 'tfidf_lr'}
    cases = [{'x': .9, 'y_max': .1, 'basis': 'synthetic A'},
             {'x': .8, 'y_max': .2, 'basis': 'synthetic B'}]
    limits = {'max_lr_fits': 0, 'max_policy_optimizations': 1, 'max_logical_llm_calls': 0,
              'max_tokens': 0, 'max_network_attempts': 0}
    declared = {'three_outcomes': {'methods': [spec['method']], 'scenarios': cases},
                'synthetic_budget': {'exp3': limits}}
    dev = harness.run_dev(spec, sample_df, sample_split, settings)
    harness.bind_dev_protocol(dev, {'declared_protocol': declared}, [])
    files = {p: p.read_bytes() for p in settings.data_dir.rglob('protocol.json')}
    state = dict(dev.final_state)
    monkeypatch.setattr(exp3, 'fit_three_way', lambda *a, **kw: pytest.fail('premature scenario fit'))
    lock_dir = settings.data_dir / 'locks'
    for supplied in (cases[:1], cases[1:], [], [cases[0], {**cases[1], 'y_max': .3}]):
        with pytest.raises(ValueError, match='scenarios differ'):
            harness.bind_three_way_policies(spec, dev, sample_df, sample_split, settings,
                                            supplied, lock_dir=lock_dir)
    with pytest.raises(ValueError, match=r'policy_optimizations 2 \(limit 1\)'):
        harness.bind_three_way_policies(spec, dev, sample_df, sample_split, settings,
                                        cases, lock_dir=lock_dir)
    assert files == {p: p.read_bytes() for p in settings.data_dir.rglob('protocol.json')}
    assert dev.final_state == state


@pytest.mark.parametrize('failure', ['restore', 'invalid scenario', 'optimization'])
def test_exp3_batch_preflights_and_publishes_as_one_unit(sample_df, sample_split, settings,
                                                       monkeypatch, failure):
    from dataclasses import replace
    from pathlib import Path
    from appeals.eval import harness
    from appeals.experiments import exp3

    settings = replace(settings, fake_backends=True)
    names = ['tfidf_lr', 'encoder_lr']
    cases = [{'x': .9, 'y_max': .1, 'basis': 'synthetic'}]
    limits = {'max_lr_fits': 0, 'max_policy_optimizations': 2, 'max_logical_llm_calls': 0,
              'max_tokens': 0, 'max_network_attempts': 0}
    scenarios = dict.fromkeys(names, cases)
    if failure == 'invalid scenario':
        scenarios[names[1]] = [{**cases[0], 'y_max': -1}]
    declared = {'three_outcomes': {'methods': names, 'scenarios': scenarios},
                'synthetic_budget': {'exp3': limits}}
    jobs = []
    for name in names:
        spec = {'method': name}
        dev = harness.run_dev(spec, sample_df, sample_split, settings)
        harness.bind_dev_protocol(dev, {'declared_protocol': declared}, [])
        jobs.append((spec, dev, scenarios[name]))
    states = [dict(dev.final_state) for _, dev, _ in jobs]
    frozen = settings.data_dir / 'frozen'
    files = {p: p.read_bytes() for p in frozen.rglob('*') if p.is_file()}
    original_fit = exp3.fit_three_way
    calls = []

    def tracked_fit(*args, **kwargs):
        calls.append(kwargs['basis'])
        if failure == 'optimization' and len(calls) == 2:
            raise ValueError('synthetic optimization failure')
        return original_fit(*args, **kwargs)

    def bind(items):
        return harness.bind_three_way_policy_batch(items, sample_df, sample_split, settings,
                                                   lock_dir=settings.data_dir / 'locks')

    monkeypatch.setattr(exp3, 'fit_three_way', tracked_fit)
    if failure == 'restore':
        model = Path(states[1]['directory']) / 'model.pkl'
        model.write_bytes(b'corrupted synthetic snapshot')
        try:
            with pytest.raises(harness.HarnessError, match='frozen model integrity failure'):
                bind(jobs)
        finally:
            model.write_bytes(files[model])
    else:
        expected = 'invalid scenario' if failure == 'invalid scenario' else 'synthetic optimization failure'
        with pytest.raises((ValueError, harness.HarnessError), match=expected):
            bind(jobs)
    assert len(calls) == (2 if failure == 'optimization' else 0)
    assert states == [dev.final_state for _, dev, _ in jobs]
    assert files == {p: p.read_bytes() for p in frozen.rglob('*') if p.is_file()}

    if failure != 'invalid scenario':
        stale_jobs = [(spec, replace(dev, final_state=state.copy()), scenarios[name])
                      for (spec, dev, _), name, state in zip(jobs, names, states)]
        bind(jobs)
        calls_after_commit = len(calls)
        bind(stale_jobs)
        assert len(calls) == calls_after_commit
        assert [dev.final_state for _, dev, _ in stale_jobs] == [dev.final_state for _, dev, _ in jobs]


@pytest.mark.parametrize('holdout_first', [True, False])
def test_policy_freeze_and_holdout_reservation_serialize(sample_df, sample_split, settings,
                                                         monkeypatch, holdout_first):
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    from threading import Event
    from appeals.eval import harness

    spec = {'method': 'tfidf_lr'}
    dev = harness.run_dev(spec, sample_df, sample_split, settings)
    cases = [{'x': .9, 'y_max': .1, 'basis': 'synthetic'}]
    locks = settings.data_dir / 'locks'
    frozen = settings.data_dir / 'frozen'
    first_inside, contender_blocked, release = Event(), Event(), Event()
    fits = []
    reserve = harness.reserve_holdout
    fit = harness._fit_policy_inputs
    flock = harness.fcntl.flock

    def pause():
        first_inside.set()
        assert release.wait(10)

    def observed_reserve(*args, **kwargs):
        if holdout_first:
            pause()
        return reserve(*args, **kwargs)

    def observed_fit(*args, **kwargs):
        fits.append(1)
        if not holdout_first:
            pause()
        return fit(*args, **kwargs)

    def observed_flock(fd, operation):
        if (first_inside.is_set() and not release.is_set()
                and operation == harness.fcntl.LOCK_EX
                and harness.os.fstat(fd).st_ino == frozen.stat().st_ino):
            with pytest.raises(BlockingIOError):
                flock(fd, operation | harness.fcntl.LOCK_NB)
            contender_blocked.set()
        return flock(fd, operation)

    monkeypatch.setattr(harness, 'reserve_holdout', observed_reserve)
    monkeypatch.setattr(harness, '_fit_policy_inputs', observed_fit)
    monkeypatch.setattr(harness.fcntl, 'flock', observed_flock)

    def holdout():
        return harness.prepare_holdout(spec, dev, sample_df, sample_split, settings, locks)

    def bind():
        return harness.bind_three_way_policies(spec, dev, sample_df, sample_split, settings, cases,
                                               lock_dir=locks)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(holdout if holdout_first else bind)
        try:
            assert first_inside.wait(10)
            second = pool.submit(bind if holdout_first else holdout)
            assert contender_blocked.wait(10)
        finally:
            release.set()
        if holdout_first:
            pending = first.result()
            with pytest.raises(harness.HoldoutLockedError):
                second.result()
            assert fits == []
            assert not list(frozen.glob('policies-*'))
        else:
            first.result()
            pending = second.result()
            assert fits == [1]
            assert pending.three_way_artifact.protocol_hash == dev.final_state['protocol_hash']
        assert (Path(dev.final_state['directory']) / 'holdout-opened.json').exists()
        pending.reservation.finish('failed')


def test_real_holdout_requires_verified_token_counter(settings):
    from dataclasses import replace

    from appeals.experiments.budget import (
        VerifiedProbeContext, check_request_context, stage_graph, stage_request_context,
    )
    from appeals.experiments.execution import BudgetError

    settings = replace(settings, fake_backends=False)
    inputs = {
        "grids": {"llm_zero": [{"method": "llm_zero", "scoring_mode": "votes", "n_runs": 3}]},
        "n_holdout": 1,
    }
    protocol = {
        "execution_admitted": True,
        "search": {"budget": {"max_input_tokens_per_call": 128}},
        "stage_limits": {"holdout": {
            "max_lr_fits": 0, "max_policy_optimizations": 0,
            "max_logical_llm_calls": 3, "max_tokens": 576, "max_network_attempts": 15,
        }},
    }
    with pytest.raises(BudgetError, match="verified token counter required"):
        stage_graph(protocol, [], stage="holdout", settings=settings, **inputs)

    context = VerifiedProbeContext(192, lambda messages: 129, "test-tokenizer")
    assert stage_graph(protocol, [], stage="holdout", settings=settings,
                       probe_context=context, **inputs)
    with stage_request_context(protocol, settings, "holdout", probe_context=context):
        assert stage_graph(protocol, [], stage="holdout", settings=settings, **inputs)
        with stage_request_context(protocol, settings, "holdout"):
            with pytest.raises(BudgetError, match="request exceeds context budget"):
                check_request_context([], 64)
