"""Paired outer evaluation on a dev-only frame; no holdout loader or split accepted."""
from numbers import Integral
import numpy as np
import pandas as pd
from appeals.eval.metrics import binary_metrics


def learning_curve(dev, *, outer_folds, train_sizes, selection_protocol,
                   stage='dev', seed=42, beta=.5):
    """Evaluate a complete inner selection procedure on whole-group prefixes.

    ``selection_protocol(train)`` must perform grouped inner OOF selection and refit,
    returning a frozen object with ``predict(val)``. The callback receives only a
    copy of the selected outer training subset, including for few-shot methods.
    Folds contain positional indices relative to dev. Results are descriptive fold
    estimates, not independent replicates for a t interval.
    """
    if stage != 'dev' or dev.attrs.get('stage', 'dev') != 'dev':
        raise ValueError('learning curve requires dev only')
    if not {'group', 'label'} <= set(dev) or dev.empty:
        raise ValueError('nonempty labeled grouped dev required')
    sizes = tuple(train_sizes)
    if any(s != 'all' and (type(s) is not int or s <= 0) for s in sizes):
        raise ValueError('invalid training size')
    rows=[]
    for fold, (train_idx, val_idx) in enumerate(outer_folds):
        ti, vi = list(train_idx), list(val_idx)
        if (not ti or not vi or len(set(ti)) != len(ti) or len(set(vi)) != len(vi)
                or set(ti) & set(vi) or any((not isinstance(i, Integral) or isinstance(i, (bool, np.bool_))) or i < 0 or i >= len(dev) for i in ti+vi)):
            raise ValueError('invalid outer fold')
        train, val = dev.iloc[ti], dev.iloc[vi]
        if set(train.group) & set(val.group):
            raise ValueError('outer group leakage')
        # No supplied fold may split a group, including groups omitted from a fold.
        for subset in (train, val):
            if any((dev.group == g).sum() != (subset.group == g).sum() for g in subset.group.unique()):
                raise ValueError('partial outer group')
        groups=train.group.unique().copy()
        np.random.default_rng(seed+fold).shuffle(groups)
        for size in sizes:
            base={'fold':fold,'size':size,'actual_size':0,'validation_size':len(val),
                  'status':'unavailable'}
            if size != 'all' and size > len(train):
                rows.append(base); continue
            selected=[]
            for group in groups:
                selected.append(group)
                if size != 'all' and train.group.isin(selected).sum() >= size:
                    break
            subset=train[train.group.isin(selected)].copy()
            frozen=selection_protocol(subset)
            predictions=np.asarray(frozen.predict(val.copy()))
            if predictions.shape != (len(val),) or not np.isin(predictions,[0,1]).all():
                raise ValueError('frozen procedure must return binary predictions')
            rows.append({**base,'actual_size':len(subset),'status':'evaluated',
                         **binary_metrics(val.label.to_numpy(), predictions,beta)})
    return pd.DataFrame(rows)


class GroupedSelectionProtocol:
    """Executable inner grouped OOF adapter using the experiment-1 model contract.

    The finite candidate list and fold count are declared before outer evaluation.
    Models, including few-shot examples and learned routing, see only inner train;
    after exact selection the chosen specification is refitted on outer train.
    No holdout reservation, artifact freeze or loader is involved.
    """
    def __init__(self, candidates, settings, *, inner_folds=5, seed=42, beta=.5):
        import copy
        if not candidates or type(inner_folds) is not int or inner_folds<2:
            raise ValueError('finite candidates and at least two inner folds required')
        self.candidates=copy.deepcopy(candidates)
        self.settings=settings
        self.inner_folds=inner_folds
        self.seed=seed
        self.beta=beta

    def __call__(self, train):
        import json
        from appeals.eval.selection import validate_candidates
        candidates = validate_candidates(self.candidates)
        from sklearn.model_selection import StratifiedGroupKFold
        from appeals.data.split import Split
        from appeals.eval.harness import run_dev, _part, _indexed, _predict, _validate_decisions, _require_finite
        from appeals.models import registry
        if set(train.label)!={0,1} or train.group.nunique()<self.inner_folds:
            raise ValueError('insufficient classes/groups for declared inner CV')
        train=train.copy()
        train['id']=train.id.astype(str)
        ids=train.id.to_numpy()
        strata=train.label.astype(int)*2+train.banks.astype(int)
        splitter=StratifiedGroupKFold(n_splits=self.inner_folds,shuffle=True,random_state=self.seed)
        folds=[]
        for tr,va in splitter.split(train,strata,train.group):
            if set(train.iloc[tr].label)!={0,1} or set(train.iloc[va].label)!={0,1}:
                raise ValueError('declared inner CV lacks a class; no fallback allowed')
            folds.append((ids[tr].tolist(),ids[va].tolist()))
        split=Split([],ids.tolist(),[folds],self.seed,groups=dict(zip(ids,train.group)))
        results=[run_dev(spec,train,split,self.settings,self.beta,freeze_final=False)
                 for spec in candidates]
        winner=min(results,key=lambda r:(-r.dev_metrics['fbeta'],r.cost.llm_calls,
            r.cost.tokens_in+r.cost.tokens_out,json.dumps(r.selected_spec,sort_keys=True)))
        model=registry.build(winner.selected_spec,self.settings)
        model.fit(*_part(_indexed(train,split),split.dev_ids))
        threshold=winner.threshold
        class FrozenPredictor:
            def predict(self, val):
                val=val.copy();val['id']=val.id.astype(str)
                texts=val.text.astype(str).tolist()
                meta=val[['id','banks','category','group']].reset_index(drop=True)
                scores=_predict(model,texts,meta)
                _require_finite(scores, 'outer validation')
                _validate_decisions(scores, winner.score_kind)
                return scores.astype(int) if threshold is None else scores>=threshold
        return FrozenPredictor()
