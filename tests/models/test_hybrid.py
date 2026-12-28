import dataclasses

import numpy as np
import pandas as pd
import pytest

from appeals.models import registry
from appeals.models.base import CostLog
from appeals.models.hybrid import Hybrid

EMPTY = pd.DataFrame({"id": [], "banks": [], "category": []})
META3 = pd.DataFrame({"id": ["s1", "s2", "s3"], "banks": [False] * 3, "category": ["синт"] * 3})


class Const:
    """Дешёвый метод с заданными оценками; запоминает, на чём обучался."""

    name = "const"

    def __init__(self, scores):
        self.scores = np.array(scores, dtype=float)
        self.cost = CostLog(seconds=1.0)
        self.fitted = None

    def fit(self, texts, labels, meta):
        self.fitted = list(texts)
        return self

    def predict_proba(self, texts, meta):
        return self.scores[: len(texts)].copy()

    def frozen_state(self):
        return {"kind": "const"}


class Spy:
    """«LLM»: одна оценка на всё; запоминает тексты и id, списывает по вызову на обращение."""

    name = "spy"

    def __init__(self, score):
        self.score = score
        self.seen, self.seen_ids, self.fitted = [], [], None
        self.cost = CostLog()

    def fit(self, texts, labels, meta):
        self.fitted = list(texts)
        return self

    def predict_proba(self, texts, meta):
        self.seen.extend(texts)
        assert meta is None
        self.cost.llm_calls += len(texts)
        return np.full(len(texts), self.score, dtype=float)

    def frozen_state(self):
        return {"prompt_sha": "p", "examples_sha": "e"}


def test_learned_routing_uses_only_group_train_and_returns_decisions():
    from appeals.eval.routing import RoutingPolicy
    class MemorizationGuard(Spy):
        def predict_proba(self, texts, meta):
            assert not set(texts) & set(self.fitted)
            return np.array([float(int(t) % 2) for t in texts])
    meta = pd.DataFrame({'id': list(map(str, range(12))), 'group': np.arange(12)})
    h = Hybrid(MemorizationGuard(.5), MemorizationGuard(.5), n_splits=3)
    h.fit(list(map(str, range(12))), np.tile([0, 1], 6), meta)
    assert isinstance(h.policy, RoutingPolicy)
    assert h.frozen_state()['score_kind'] == 'decision'


def test_policy_limits_second_stage_and_rejects_incomplete():
    from appeals.eval.routing import RoutingPolicy
    h = Hybrid(Const([.1, .3, .7]), Spy(.6))
    h.policy = RoutingPolicy(.3, .7, .6)
    assert h.predict_proba(['a', 'b', 'c'], META3).tolist() == [0, 1, 1]
    assert h.llm.seen == ['b']
    h.llm.score = np.nan
    with pytest.raises(ValueError, match='incomplete'):
        h.predict_proba(['a', 'b', 'c'], META3)


def test_stage_scores_remain_separate_from_decisions():
    from appeals.eval.routing import RoutingPolicy
    h = Hybrid(Const([.1, .3, .7]), Spy(.6))
    h.policy = RoutingPolicy(.3, .7, .6)
    h.predict_proba(['a', 'b', 'c'], META3)
    assert h.stage_log['first_score'].tolist() == [.1, .3, .7]
    assert h.stage_log['decision'].tolist() == [0, 1, 1]
    assert h.stage_log['second_score'].isna().tolist() == [True, False, True]
    assert 's1' not in str(h.frozen_state())


@pytest.mark.parametrize('method', ['hybrid', 'cascade'])
def test_outer_val_holdout_and_duplicate_groups_never_enter_routing_fit(method, settings, tmp_path, monkeypatch):
    from contextlib import ExitStack
    from appeals.data.split import Split
    from appeals.eval.harness import run_dev, prepare_holdout
    import appeals.models.hybrid as hybrid_module

    # Two distinct texts in every group: row-only splitting must fail this test.
    ids = [str(i) for i in range(32)]
    groups = {item: int(item) // 2 for item in ids}
    df = pd.DataFrame({'id': ids, 'text': ids, 'label': [groups[i] % 2 for i in ids],
                       'banks': False, 'category': 'synthetic'})
    dev_ids, holdout_ids = ids[:24], ids[24:]
    folds = []
    for fold in range(3):
        val = [i for i in dev_ids if groups[i] % 3 == fold]
        folds.append(([i for i in dev_ids if i not in val], val))
    split = Split(holdout_ids, dev_ids, [folds], 93, groups=groups)
    allowed_scopes = [set(train) for train, _ in folds] + [set(dev_ids)]
    scope = {'index': -1}
    fits, optimizer_inputs = [], []

    class Component:
        def __init__(self, stage):
            self.stage, self.cost = stage, CostLog()
        def fit(self, texts, labels, meta):
            assert meta is None
            observed = set(texts)
            assert observed <= allowed_scopes[scope['index']]
            assert not observed & set(holdout_ids)
            self.train_groups = {groups[t] for t in texts}
            fits.append((scope['index'], self.stage, observed))
            return self
        def predict_proba(self, texts, meta):
            assert {groups[t] for t in texts}.isdisjoint(self.train_groups)
            return np.array([(int(text) + 1) / 100 for text in texts])
        def frozen_state(self):
            return {'score_kind': 'uncalibrated_score'}

    original_build = registry.build
    def scoped_build(spec, settings):
        if spec['method'] == method:
            scope['index'] += 1
        return original_build(spec, settings)
    monkeypatch.setattr(registry, 'build', scoped_build)
    original_optimizer = hybrid_module.fit_routing
    def optimizer(y, first, second, costs, beta):
        decoded = [str(round(score * 100) - 1) for score in first]
        assert set(decoded) == allowed_scopes[scope['index']]
        assert set(decoded).isdisjoint(holdout_ids)
        np.testing.assert_array_equal(y, [groups[i] % 2 for i in decoded])
        np.testing.assert_array_equal(first, second)
        optimizer_inputs.append(set(decoded))
        return original_optimizer(y, first, second, costs, beta)
    monkeypatch.setattr(hybrid_module, 'fit_routing', optimizer)
    if method == 'hybrid':
        spec = {'method': method, 'cheap': {'method': 'encoder_lr'},
                'llm': {'method': 'llm_few', 'k_shot': 2}}
        components = ['encoder_lr', 'llm_few']
        spec['llm']['prompt'] = registry.DEFAULT_PROMPT
    else:
        spec = {'method': method, 'first_stage_spec': {'method': 'llm_zero', 'scoring': 'votes'},
                'second_stage_spec': {'method': 'llm_verify', 'scoring': 'votes'}}
        components = ['llm_zero', 'llm_verify']
        spec['first_stage_spec']['prompt'] = registry.DEFAULT_PROMPT
        spec['second_stage_spec']['prompt'] = registry.DEFAULT_VERIFY_PROMPT
    with ExitStack() as stack:
        for stage, name in enumerate(components):
            stack.enter_context(registry.override(name, lambda settings, _stage=stage, **kw: Component(_stage)))
        import dataclasses
        synthetic_settings = dataclasses.replace(settings, fake_backends=True)
        result = run_dev(spec, df, split, synthetic_settings)
        pending = prepare_holdout(spec, result, df, split, synthetic_settings, tmp_path)
        pending.reservation.finish('failed')
    assert optimizer_inputs == allowed_scopes
    for index, allowed in enumerate(allowed_scopes):
        for stage in (0, 1):
            stage_fits = [observed for phase, component, observed in fits if phase == index and component == stage]
            assert len(stage_fits) == 4  # three inner fits and final outer-train fit
            assert stage_fits[-1] == allowed
            assert all(observed < allowed for observed in stage_fits[:-1])
