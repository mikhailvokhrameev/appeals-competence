import pandas as pd
from appeals.experiments import exp2


def test_nested_curve_pairs_validation_and_never_exposes_it_to_selection():
    df = pd.DataFrame({'id':range(12), 'group': [i//2 for i in range(12)],
                       'label':[0,1]*6})
    calls=[]
    def select(train):
        ids=set(train.id); calls.append(ids)
        class Frozen:
            def predict(self, val):
                assert not ids & set(val.id)
                return val.label.to_numpy()
        return Frozen()
    folds=[(list(range(8)),list(range(8,12))), (list(range(4,12)),list(range(4)))]
    result=exp2.learning_curve(df, outer_folds=folds, train_sizes=(3,8,9),
                               selection_protocol=select)
    assert result.actual_size.tolist()==[4,8,0,4,8,0]
    assert result.status.tolist()==['evaluated','evaluated','unavailable']*2
    assert result.fbeta.dropna().tolist()==[1.]*4
    assert len(calls)==4
    assert calls[0] <= calls[1] and calls[2] <= calls[3]


def test_non_dev_rejected_before_selector():
    import pytest
    df=pd.DataFrame({'id':[0,1], 'group':[0,1], 'label':[0,1]})
    with pytest.raises(ValueError, match='dev'):
        exp2.learning_curve(df, outer_folds=[([0],[1])], train_sizes=(1,),
                            selection_protocol=lambda _: 1/0, stage='holdout')


def test_outer_validation_identical_for_all_sizes_and_methods():
    df=pd.DataFrame({'id':range(12),'group':range(12),'label':[0,1]*6})
    observed=[]
    def select(train):
        class Frozen:
            def predict(self,val):
                observed.append(tuple(val.id))
                return [0]*len(val)
        return Frozen()
    for _method in ('lexical','few-shot'):
        exp2.learning_curve(df, outer_folds=[(list(range(8)),list(range(8,12)))],
                           train_sizes=(2,4,'all'),selection_protocol=select)
    assert observed==[(8,9,10,11)]*6


def test_group_overlap_aborts_before_any_tuning():
    import pytest
    df=pd.DataFrame({'id':[0,1], 'group':[1,1], 'label':[0,1]})
    with pytest.raises(ValueError,match='group'):
        exp2.learning_curve(df,outer_folds=[([0],[1])],train_sizes=(1,),
                           selection_protocol=lambda _:1/0)


def test_builtin_grouped_selection_protocol_runs_inner_oof_and_refits(tmp_path):
    from appeals.config import Settings
    df=pd.DataFrame({'id':[str(i) for i in range(16)], 'group':range(16),
                     'label':[0,1]*8, 'banks':[False]*16, 'category':['synthetic']*16,
                     'text':['synthetic alpha' if i%2 else 'synthetic beta' for i in range(16)]})
    protocol=exp2.GroupedSelectionProtocol([{'method':'all_cb'}], Settings(data_dir=tmp_path, cache_dir=tmp_path), inner_folds=2)
    out=exp2.learning_curve(df,outer_folds=[(list(range(12)),list(range(12,16)))],
                           train_sizes=('all',),selection_protocol=protocol)
    assert out.iloc[0].precision==.5
    assert out.iloc[0].recall==1.


def test_sklearn_outer_indices_work_and_boolean_indices_are_rejected():
    import pytest
    from sklearn.model_selection import StratifiedGroupKFold
    df=pd.DataFrame({'group':range(12),'label':[0,1]*6})
    class Frozen:
        def predict(self,val):
            return np.zeros(len(val),dtype=int)
    import numpy as np
    folds=StratifiedGroupKFold(3).split(df,df.label,df.group)
    result=exp2.learning_curve(df,outer_folds=folds,train_sizes=('all',),
                               selection_protocol=lambda train:Frozen())
    assert len(result)==3
    with pytest.raises(ValueError,match='fold'):
        exp2.learning_curve(df,outer_folds=[([True],[False])],train_sizes=('all',),
                           selection_protocol=lambda train:Frozen())


import numpy as np
import pytest

@pytest.mark.parametrize('bad,kind', [(np.nan,'uncalibrated_score'), (np.inf,'uncalibrated_score'), (-.1,'uncalibrated_score'), (1.1,'uncalibrated_score'), (.3,'decision')])
def test_outer_scores_rejected_after_valid_inner_oof(bad, kind, settings, monkeypatch):
    from appeals.models import registry
    from appeals.models.base import CostLog
    from appeals.eval.harness import HarnessError
    df=pd.DataFrame({'id':[str(i) for i in range(16)], 'group':range(16),
                     'label':[0,1]*8, 'banks':False, 'category':'synthetic', 'text':[str(i) for i in range(16)]})
    class Model:
        cost=CostLog()
        def fit(self,*args): return self
        def frozen_state(self): return {'score_kind':kind}
        def predict_proba(self,texts,meta):
            return np.array([bad if int(t)>=12 else int(t)%2 for t in texts])
    monkeypatch.setattr(registry,'build',lambda *args:Model())
    protocol=exp2.GroupedSelectionProtocol([{'method':'all_cb'}],settings,inner_folds=2)
    with pytest.raises(HarnessError):
        exp2.learning_curve(df,outer_folds=[(list(range(12)),list(range(12,16)))],train_sizes=('all',),selection_protocol=protocol)


def test_nested_seed_search_rejected_before_fit(settings,monkeypatch):
    from appeals.eval.harness import HarnessError
    from appeals.models import registry
    df=pd.DataFrame({'id':[str(i) for i in range(12)],'group':range(12),'label':[0,1]*6,'banks':False,'category':'synthetic','text':'synthetic'})
    def forbidden(*args): raise AssertionError('training must not begin')
    monkeypatch.setattr(registry,'build',forbidden)
    candidates=[{'method':'hybrid','cheap':{'method':'encoder_lr','seed':seed},'llm':{'method':'llm_few','k_shot':2}} for seed in (1,2)]
    with pytest.raises(HarnessError,match='seed'):
        exp2.GroupedSelectionProtocol(candidates,settings,inner_folds=2)(df)


def test_fractions_use_each_outer_train_and_keep_whole_group_prefixes():
    assert exp2.fractional_train_sizes(11) == (3, 6, 9, 'all')
    dev = pd.DataFrame({
        'id': range(17), 'group': [0]*4 + [1]*7 + [2]*6,
        'label': [0, 1]*8 + [0],
    })
    folds = [
        dict(repeat=1, fold=2, train_idx=range(11), val_idx=range(11, 17)),
        dict(repeat=2, fold=0, train_idx=range(4, 17), val_idx=range(4)),
    ]
    calls = []

    def select(train):
        class Frozen:
            def predict(self, val):
                calls.append((set(train.id), tuple(val.id)))
                return val.label.to_numpy()
        return Frozen()

    for method in ('zero-shot', 'few-shot'):
        result = exp2.learning_curve(
            dev, outer_folds=folds, train_sizes=exp2.fractional_train_sizes,
            selection_protocol=select,
        )
        assert result.target_size.tolist() == [3, 6, 9, 'all', 4, 7, 10, 'all'], method
        assert result.repeat.tolist() == [1]*4 + [2]*4
        assert result.fold.tolist() == [2]*4 + [0]*4
        assert result.actual_size.iloc[0] > 3
        for prefix_calls in (calls[-8:-4], calls[-4:]):
            assert all(a[0] <= b[0] for a, b in zip(prefix_calls, prefix_calls[1:]))
    expected_validation = [tuple(range(11, 17))]*4 + [tuple(range(4))]*4
    assert [val for _, val in calls] == expected_validation*2


def test_preflight_reports_every_ineligible_prefix_before_any_fit(settings, monkeypatch):
    from appeals.models import registry

    dev = pd.DataFrame({
        'id': range(80), 'group': [i//2 for i in range(80)],
        'label': [0, 1]*40, 'banks': False,
    })

    dev.loc[dev.group == 29, 'label'] = 0

    def forbidden(*args):
        pytest.fail('model construction started before preflight completed')

    monkeypatch.setattr(registry, 'build', forbidden)
    protocol = exp2.GroupedSelectionProtocol([{'method': 'all_cb'}], settings)
    with pytest.raises(ValueError) as exc:
        exp2.learning_curve(
            dev, outer_folds=[(range(60), range(60, 80))],
            train_sizes=('all', 9, 4), selection_protocol=protocol,
            k_values=(2, 4, 8),
        )
    assert 'target_size=9 actual_size=10: inner fold' in str(exc.value)
    assert 'target_size=4' in str(exc.value)
