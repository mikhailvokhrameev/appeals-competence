import numpy as np
import pytest
from appeals.experiments import exp3
from appeals.experiments.protocol import freeze_protocol


def test_three_outcomes_fit_on_stage_scores_and_frozen_evaluation():
    scores=np.array([[.1,.1],[.4,.1],[.6,.9],[.9,.9]])
    policy=exp3.fit_three_way([0,0,1,1], scores, x=1., y_max=0.,
                             basis='research scenario', stage='dev')
    assert policy.auto_share_dev==1.
    frozen=freeze_protocol({'scenarios':[{'x':1.,'y_max':0.,'basis':'research scenario'}]},
                           {'three_way':[policy.to_dict()]}, {})
    with pytest.raises(ValueError,match='reserved'):
        exp3.operating_points(frozen,scores,labels=[0,0,1,1])


def test_missing_target_stratum_is_unavailable_and_flow_has_no_quality():
    assert exp3.poststratified_metrics([1], ['a'], ['keep'],
        {'a':9,'b':1}, assumptions_confirmed=True)['status']=='unavailable'
    result=exp3.flow_estimate(['keep','cut','review','review'])
    assert result=={'shares':{'keep':.25,'cut':.25,'review':.5}}


def test_quality_constraints_require_basis_and_no_holdout_fitting():
    with pytest.raises(ValueError):
        exp3.fit_three_way([0,1], [.1,.9], x=.95,y_max=.05,basis='')
    with pytest.raises(ValueError):
        exp3.fit_three_way([0,1], [.1,.9], x=1,y_max=0,basis='research',stage='holdout')


def test_stage_provenance_routes_only_unresolved_branch():
    p=exp3.ThreeWayPolicy(((.2,.8),(.3,.7)),1.,0.,'research',0.)
    scores=[[.1,.9],[.9,.1],[.5,.1],[.5,.9],[.5,.5]]
    assert exp3.apply_three_way(scores,p).tolist()==['cut','keep','cut','keep','review']
    assert exp3.flow_estimate(exp3.apply_three_way(scores,p))['shares']=={
        'keep':.4,'cut':.4,'review':.2}


def test_positive_strata_weights_are_not_renormalized_after_dropping_empty_strata():
    result=exp3.poststratified_metrics([1,0],['a','b'],['keep','keep'],
                                      {'a':1,'b':9}, assumptions_confirmed=True)
    assert result['precision_keep']==.1
    assert exp3.poststratified_metrics([1],['a'],['keep'],{'a':1},
                                      assumptions_confirmed=False)['status']=='unavailable'


def test_binary_policy_output_is_not_accepted_as_stage_probability():
    with pytest.raises(ValueError):
        exp3.fit_three_way([0,1],[0,1],x=1,y_max=0,basis='research',score_kind='decision')


def test_zero_target_mass_does_not_produce_nan_quality():
    result=exp3.poststratified_metrics([1,0],['a','b'],['keep','review'],
                                      {'a':0,'b':1}, assumptions_confirmed=True)
    assert result['precision_keep'] is None


def test_unrouted_second_scores_may_be_missing_but_routed_must_exist():
    p=exp3.ThreeWayPolicy(((.2,.8),(.3,.7)),1.,0.,'research',0.)
    assert exp3.apply_three_way([[.1,np.nan],[.9,np.nan],[.5,.5]],p).tolist()==['cut','keep','review']
    with pytest.raises(ValueError,match='second'):
        exp3.apply_three_way([[.5,np.nan]],p)


def test_exact_optimizer_matches_brute_force_global_objective():
    from itertools import product
    rng=np.random.default_rng(99)
    for _ in range(5):
        y=rng.integers(0,2,6)
        scores=rng.choice([.1,.4,.8],size=(6,2))
        x,ymax=.8,.2
        choices=[]
        for col in scores.T:
            b=np.r_[-np.inf,np.unique(col),np.inf]
            choices.append([(float(l),float(h)) for l in b for h in b if l<=h])
        candidates=[]
        for bounds in product(*choices):
            d=exp3.apply_three_way(scores,exp3.ThreeWayPolicy(bounds,x,ymax,'research',0.))
            keep,cut=d=='keep',d=='cut'
            if keep.any() and y[keep].mean()<x or cut.any() and y[cut].mean()>ymax:
                continue
            routed=((scores[:,0]>=bounds[0][0]) & (scores[:,0]<bounds[0][1])).sum()
            candidates.append((-(keep|cut).sum(),routed,bounds))
        expected=min(candidates)
        p=exp3.fit_three_way(y,scores,x=x,y_max=ymax,basis='research')
        d=exp3.apply_three_way(scores,p)
        assert (-(d!='review').sum(),((scores[:,0]>=p.boundaries[0][0]) &
                                    (scores[:,0]<p.boundaries[0][1])).sum(),p.boundaries)==expected


def test_exact_optimizer_400_unique_scores_uses_cumulative_search():
    import time
    rng=np.random.default_rng(101)
    scores=rng.random((400,2));y=rng.integers(0,2,400)
    before=time.monotonic()
    p=exp3.fit_three_way(y,scores,x=.9,y_max=.1,basis='synthetic scale check')
    elapsed=time.monotonic()-before
    assert 0<=p.auto_share_dev<=1
    assert elapsed<20, 'exact search must be practical on 400 rows'


@pytest.mark.parametrize('labels,want', [([0,0,0],['cut']*3),([1,1,1],['keep']*3)])
def test_single_stage_optimizer_has_no_hidden_first_stage(labels,want):
    p=exp3.fit_three_way(labels,[.1,.5,.9],x=1.,y_max=0.,basis='research')
    assert exp3.apply_three_way([.1,.5,.9],p).tolist()==want
