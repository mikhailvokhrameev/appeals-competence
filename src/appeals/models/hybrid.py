"""Two independent score scales joined by a train-only learned routing policy."""
from __future__ import annotations
from copy import deepcopy
from dataclasses import asdict
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from appeals.eval.routing import apply_routing, fit_routing
from appeals.models.base import CostLog
from appeals.experiments.execution import planned


class Hybrid:
    name = 'hybrid'

    def __init__(self, cheap, llm, *, n_splits=3, seed=20261022, beta=.5,
                 cheap_factory=None, llm_factory=None):
        self.cheap, self.llm = cheap, llm
        self.n_splits, self.seed, self.beta = n_splits, seed, beta
        self._factories = (cheap_factory, llm_factory)
        self.policy = None
        self._stage_log = []
        self.training_cost = CostLog()
        self.stage_counts = {'n': 0, 'llm': 0, 'llm_fallback': 0}

    @property
    def cost(self):
        return CostLog().add(self.training_cost).add(self.cheap.cost).add(self.llm.cost)

    def fit(self, texts, labels, meta):
        labels = np.asarray(labels)
        if meta is None or 'group' not in meta:
            raise ValueError('learned routing requires original groups')
        if len(meta) != len(texts) or len(labels) != len(texts):
            raise ValueError('routing training shape mismatch')
        if meta['group'].isna().any() or meta['group'].nunique() < self.n_splits:
            raise ValueError('insufficient original groups for routing')
        splitter = StratifiedGroupKFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed)
        scores = np.full((len(texts), 2), np.nan)
        second_cost = np.zeros((len(texts), 2))
        for j, (train, val) in enumerate(splitter.split(texts, labels, meta['group'])):
            if len(np.unique(labels[train])) != 2:
                raise ValueError('inner training fold needs both classes')
            for stage, original in enumerate((self.cheap, self.llm)):
                factory = self._factories[stage]
                prefix = f'{stage}/fold-{j}'
                component = (planned(prefix + '/build', 'build', 0, factory)
                             if factory is not None else deepcopy(original))
                op = 'lr_fit' if getattr(component, 'name', '') in {'encoder_lr', 'tfidf_lr'} else 'fit'
                planned(prefix, op, len(train), component.fit, [texts[i] for i in train],
                        labels[train], meta.iloc[train].reset_index(drop=True))
                # Per-row costs are required for exact lexicographic policy selection.
                for i in val:
                    before = deepcopy(component.cost)
                    prediction = np.asarray(planned(f'{stage}/oof', 'predict', 1, component.predict_proba,
                                                    [texts[i]], meta.iloc[[i]].reset_index(drop=True)))
                    if prediction.shape != (1,) or not np.isfinite(prediction).all():
                        raise ValueError('incomplete component OOF responses')
                    scores[i, stage] = prediction[0]
                    after = component.cost
                    if stage == 1:
                        second_cost[i] = [after.llm_calls - before.llm_calls,
                                          after.tokens_in + after.tokens_out - before.tokens_in - before.tokens_out]
                self.training_cost.add(component.cost)
        self.policy = planned("route", "policy_optimization", len(labels), fit_routing,
                              labels, scores[:, 0], scores[:, 1], second_cost, self.beta)
        # Scores and labels remain memory-only; never included in frozen_state.
        self.oof_stage_scores = scores
        for stage, component in enumerate((self.cheap, self.llm)):
            op = 'lr_fit' if getattr(component, 'name', '') in {'encoder_lr', 'tfidf_lr'} else 'fit'
            planned(f'{stage}/refit', op, len(texts), component.fit, texts, labels, meta)
        return self

    def predict_proba(self, texts, meta):
        if self.policy is None:
            raise ValueError('routing policy has not been fitted')
        first = np.asarray(planned('0', 'predict', len(texts), self.cheap.predict_proba, texts, meta), float)
        if first.shape != (len(texts),) or not np.isfinite(first).all():
            raise ValueError('incomplete first-stage responses')
        routed = (first >= self.policy.low) & (first < self.policy.high)
        idx = np.flatnonzero(routed)
        second = np.full(len(texts), np.nan)
        self.stage_counts['n'] += len(texts)
        self.stage_counts['llm'] += len(idx)
        if len(idx):
            values = np.asarray(planned('1', 'predict', len(idx), self.llm.predict_proba,
                                        [texts[i] for i in idx], meta.iloc[idx].reset_index(drop=True)), float)
            if values.shape != (len(idx),) or not np.isfinite(values).all():
                self.stage_counts['llm_fallback'] += len(idx)
                raise ValueError('incomplete second-stage responses')
            second[idx] = values
        decision = apply_routing(first, second, self.policy)
        for i in range(len(texts)):
            self._stage_log.append({'id': meta.iloc[i]['id'], 'first_score': first[i],
                                    'second_score': second[i], 'decision': int(decision[i])})
        return decision

    @property
    def stage_log(self):
        """Private in-memory per-row artifact; caller must keep exports outside git."""
        return pd.DataFrame(self._stage_log, columns=['id', 'first_score', 'second_score', 'decision'])

    def frozen_state(self):
        return {'score_kind': 'decision', 'routing_optimizer': 'exact_group_oof',
                'routing_policy': asdict(self.policy) if self.policy else None,
                'routing': {'n_splits': self.n_splits, 'seed': self.seed, 'beta': self.beta},
                'cheap': self.cheap.frozen_state(), 'llm': self.llm.frozen_state()}

    def stage_summary(self):
        n = self.stage_counts['n']
        return {f'{k}_share': v / n if n else 0. for k, v in self.stage_counts.items() if k != 'n'}
