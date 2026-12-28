"""Synthetic final-run integration, stage routing, immutable reservation linkage."""
import json
from pathlib import Path
import numpy as np
import pytest
from appeals.eval import harness
from appeals.experiments import exp3
from appeals.experiments.protocol import atomic_json, freeze_protocol

SCENARIOS=[{'x':.9,'y_max':.1,'basis':'synthetic research scenario'}]


def prepared(sample_df,sample_split,settings):
    spec={'method':'tfidf_lr'}
    dev=harness.run_dev(spec,sample_df,sample_split,settings,freeze_final=False)
    harness.finalize_dev(spec,dev,sample_df,sample_split,settings,.5,n_boot=5,
                         three_way_scenarios=SCENARIOS)
    return spec,dev


def test_final_runner_checkpoint_is_only_operating_points_input(sample_df,sample_split,settings,tmp_path,monkeypatch):
    spec,dev=prepared(sample_df,sample_split,settings)
    monkeypatch.setattr(exp3,'fit_three_way',lambda *a,**kw:pytest.fail('holdout policy tuning forbidden'))
    result=harness.run_holdout(spec,dev,sample_df,sample_split,settings,tmp_path/'locks',n_boot=5)
    points=exp3.operating_points(result.three_way_artifact)
    assert len(points)==1
    assert points.iloc[0].keep_share+points.iloc[0].cut_share+points.iloc[0].review_share==pytest.approx(1.)
    artifact=result.three_way_artifact
    checkpoint=json.loads((artifact.reservation_directory/'scores.json').read_text())
    assert [r['id'] for r in checkpoint['three_way']]==sample_split.holdout_ids
    assert all(r['provenance']==['first'] for r in checkpoint['three_way'])
    assert checkpoint['binding']['data_hash']==result.reservation.state['data_hash']
    checkpoint['three_way'].reverse()
    atomic_json(artifact.reservation_directory/'scores.json',checkpoint)
    with pytest.raises(ValueError,match='checkpoint|order'):
        exp3.operating_points(artifact)


def test_new_self_consistent_seal_after_holdout_is_rejected(sample_df,sample_split,settings,tmp_path):
    spec,dev=prepared(sample_df,sample_split,settings)
    result=harness.run_holdout(spec,dev,sample_df,sample_split,settings,tmp_path/'locks',n_boot=5)
    artifact=result.three_way_artifact
    seal=json.loads((artifact.seal_directory/'protocol.json').read_text())
    seal['selection']['three_way'][0]['x']=.1
    forged=freeze_protocol(seal['config'],seal['selection'],seal['artifacts'])
    directory=tmp_path/'forged';atomic_json(directory/'protocol.json',forged)
    (directory/'model.pkl').write_bytes((artifact.seal_directory/'model.pkl').read_bytes())
    changed=exp3.ThreeWayArtifact(artifact.reservation_directory,directory,forged['protocol_hash'])
    with pytest.raises(ValueError,match='reservation'):
        exp3.operating_points(changed)
    with pytest.raises(harness.HoldoutLockedError):
        harness.bind_three_way_policies(spec,dev,sample_df,sample_split,settings,SCENARIOS,
                                       lock_dir=tmp_path/'locks')


def test_partial_checkpoint_recovers_without_repredicting_rows(sample_df,sample_split,settings,tmp_path,monkeypatch):
    spec,dev=prepared(sample_df,sample_split,settings)
    original=harness._predict;calls=[]
    def fail(model,texts,meta):
        calls.extend(meta.id)
        if len(calls)==3:
            raise RuntimeError('synthetic interruption')
        return original(model,texts,meta)
    with monkeypatch.context() as patch:
        patch.setattr(harness,'_predict',fail)
        with pytest.raises(RuntimeError):
            harness.run_holdout(spec,dev,sample_df,sample_split,settings,tmp_path/'locks',n_boot=5)
    saved=set(calls[:2]);resumed=[]
    def resume(model,texts,meta):
        assert not set(meta.id)&saved
        resumed.extend(meta.id)
        return original(model,texts,meta)
    monkeypatch.setattr(harness,'_predict',resume)
    result=harness.run_holdout(spec,dev,sample_df,sample_split,settings,tmp_path/'locks',n_boot=5)
    assert len(resumed)==len(sample_split.holdout_ids)-2
    assert len(exp3.operating_points(result.three_way_artifact))==1


def test_three_way_final_prediction_fetches_only_its_own_missing_second_scores():
    from appeals.models.base import CostLog
    class Component:
        cost=CostLog()
        def predict_proba(self,texts,meta):
            assert texts==['middle']
            return [.9]
    class Hybrid:
        llm=Component()
        stage_log=__import__('pandas').DataFrame([
            {'first_score':.1,'second_score':np.nan},
            {'first_score':.5,'second_score':np.nan},
            {'first_score':.9,'second_score':np.nan}])
    import pandas as pd
    p=exp3.ThreeWayPolicy(((.2,.8),(.3,.7)),.9,.1,'research',0.)
    rows=exp3.predict_frozen_three_way(Hybrid(),['low','middle','high'],
        pd.DataFrame({'id':['a','b','c']}),[p],binary_scores=[0,0,1])
    assert [r['decisions'] for r in rows]==[['cut'],['keep'],['keep']]
    assert [r['provenance'] for r in rows]==[['first'],['second'],['first']]
    assert rows[0]['stage_scores'][1] is None and rows[2]['stage_scores'][1] is None


@pytest.mark.parametrize('interrupt',[False,True])
@pytest.mark.parametrize('policy_count',[1,2])
def test_real_hybrid_runner_uses_three_way_route_outside_binary_band(
        sample_df,sample_split,settings,tmp_path,monkeypatch,interrupt,policy_count):
    from appeals.models.hybrid import Hybrid
    from appeals.models.base import CostLog
    from appeals.eval.routing import RoutingPolicy
    from appeals.models import registry
    labels=dict(zip(sample_df.text,sample_df.label))
    class Component:
        def __init__(self,second=False):
            self.second=second;self.cost=CostLog()
        def fit(self,texts,y,meta):
            return self
        def predict_proba(self,texts,meta):
            if self.second:
                self.cost.llm_calls+=len(texts)
                return np.array([.9 if labels[i] else .1 for i in texts])
            return np.full(len(texts),.5)
        def frozen_state(self):
            return {'score_kind':'uncalibrated_score','second':self.second}
    class SyntheticHybrid(Hybrid):
        def __init__(self,settings=None):
            super().__init__(Component(),Component(True))
        def fit(self,*args):
            super().fit(*args)
            # A controlled binary protocol never requests stage two. The separately
            # fitted three-way protocol must learn a different route from stage OOF.
            self.policy=RoutingPolicy(.4,.4,.5)
            return self
    scenarios=[dict(SCENARIOS[0],basis='synthetic scenario '+str(i)) for i in range(policy_count)]
    with registry.override('synthetic_three_way_hybrid',SyntheticHybrid):
        spec={'method':'synthetic_three_way_hybrid'}
        dev=harness.run_dev(spec,sample_df,sample_split,settings,freeze_final=False)
        harness.finalize_dev(spec,dev,sample_df,sample_split,settings,.5,n_boot=5,
                             three_way_scenarios=scenarios)
        if interrupt:
            original=harness._predict
            seen=[]
            def fail(model,texts,meta,**kwargs):
                seen.extend(meta.id)
                if len(seen)==3:
                    raise RuntimeError('synthetic counter interruption')
                return original(model,texts,meta,**kwargs)
            with monkeypatch.context() as patch:
                patch.setattr(harness,'_predict',fail)
                with pytest.raises(RuntimeError):
                    harness.run_holdout(spec,dev,sample_df,sample_split,settings,tmp_path/'locks',n_boot=5)
            partial=json.loads(next((tmp_path/'locks').rglob('scores.json')).read_text())
            assert partial['routing']['actual']['second_rows']==2
            assert partial['routing']['actual']['llm_calls']==2
            assert partial['stages']['llm']==2
            assert partial['routing']['binary']['second_rows']==0
            assert all(p['second_rows']==2 for p in partial['routing']['three_way'])
            saved={r['id'] for r in partial['three_way']}
            def resume(model,texts,meta,**kwargs):
                assert not set(meta.id)&saved
                return original(model,texts,meta,**kwargs)
            monkeypatch.setattr(harness,'_predict',resume)
        result=harness.run_holdout(spec,dev,sample_df,sample_split,settings,tmp_path/'locks',n_boot=5)
    checkpoint=json.loads((result.three_way_artifact.reservation_directory/'scores.json').read_text())
    assert all(r['provenance']==['second']*policy_count for r in checkpoint['three_way'])
    assert all(r['stage_scores'][1] is not None for r in checkpoint['three_way'])
    assert result.cost.llm_calls==len(sample_split.holdout_ids)
    assert result.metrics['stages']['llm_share']==1.
    assert result.metrics['routing']['binary']['second_share']==0.
    assert len(result.metrics['routing']['three_way'])==policy_count
    assert all(p['second_share']==1. for p in result.metrics['routing']['three_way'])
    assert result.metrics['routing']['actual']['second_share']==1.
    assert result.metrics['routing']['actual']['llm_calls']==result.cost.llm_calls
    assert checkpoint['routing']==result.metrics['routing']
    points=exp3.operating_points(result.three_way_artifact)
    assert points.iloc[0].precision_keep==1.
    assert points.iloc[0].cb_share_cut==0.


def test_row_order_remains_checked_even_with_updated_checkpoint_digest(sample_df,sample_split,settings,tmp_path):
    from appeals.experiments.protocol import digest
    spec,dev=prepared(sample_df,sample_split,settings)
    result=harness.run_holdout(spec,dev,sample_df,sample_split,settings,tmp_path/'locks',n_boot=5)
    artifact=result.three_way_artifact
    directory=artifact.reservation_directory
    checkpoint=json.loads((directory/'scores.json').read_text())
    checkpoint['three_way'].reverse()
    atomic_json(directory/'scores.json',checkpoint)
    state=json.loads((directory/'reservation.json').read_text())
    state['checkpoint_hash']=digest(checkpoint)
    atomic_json(directory/'reservation.json',state)
    with pytest.raises(ValueError,match='order'):
        exp3.operating_points(artifact)


@pytest.mark.parametrize('order',['context_first','policies_first'])
def test_policy_binding_preserves_frozen_context_and_selection_in_both_orders(
        order,sample_df,sample_split,settings,tmp_path):
    from pathlib import Path
    import copy
    spec={'method':'tfidf_lr'}
    dev=harness.run_dev(spec,sample_df,sample_split,settings,n_boot=5)
    context={'bootstrap':{'n_boot':5},'candidates':[{'method':'tfidf_lr'}],
             'budget':{'maximum_calls':17},'author_scenario':'synthetic'}
    selection=[{'spec':spec,'criterion':'Fbeta','status':'selected'}]
    if order=='context_first':
        harness.bind_dev_protocol(dev,context,selection)
        before=json.loads((Path(dev.final_state['directory'])/'protocol.json').read_text())
        prior_state=copy.deepcopy(dev.final_state)
        harness.bind_three_way_policies(spec,dev,sample_df,sample_split,settings,SCENARIOS,
                                        lock_dir=tmp_path/'locks')
        after=json.loads((Path(dev.final_state['directory'])/'protocol.json').read_text())
        assert after['config']['experiment']==before['config']['experiment']
        assert after['selection']['selection_results']==before['selection']['selection_results']
        assert after['artifacts']==before['artifacts']
        assert dev.final_state['context']==prior_state['context']
    else:
        harness.bind_three_way_policies(spec,dev,sample_df,sample_split,settings,SCENARIOS,
                                        lock_dir=tmp_path/'locks')
        before=json.loads((Path(dev.final_state['directory'])/'protocol.json').read_text())
        harness.bind_dev_protocol(dev,context,selection)
        after=json.loads((Path(dev.final_state['directory'])/'protocol.json').read_text())
        assert after['selection']['three_way']==before['selection']['three_way']
        assert after['config']['scenarios']==before['config']['scenarios']
        assert after['artifacts']==before['artifacts']
    assert after['config']['experiment']==context
    assert after['selection']['selection_results']==selection
    expected_context=copy.deepcopy(context)
    dev.final_state['context']['budget']['maximum_calls']=18
    with pytest.raises(harness.HarnessError,match='context'):
        harness.prepare_holdout(spec,dev,sample_df,sample_split,settings,tmp_path/'locks',n_boot=5)
    assert not (tmp_path/'locks').exists()
    dev.final_state['context']=expected_context
    result=harness.run_holdout(spec,dev,sample_df,sample_split,settings,tmp_path/'locks',n_boot=5)
    assert len(exp3.operating_points(result.three_way_artifact))==1


def test_direct_refinalize_cannot_discard_bound_research_context(sample_df,sample_split,settings):
    spec={'method':'tfidf_lr'}
    dev=harness.run_dev(spec,sample_df,sample_split,settings,n_boot=5)
    harness.bind_dev_protocol(dev,{'bootstrap':{'n_boot':5},'budget':17},[{'selected':spec}])
    with pytest.raises(harness.HarnessError,match='context|bind_three_way'):
        harness.finalize_dev(spec,dev,sample_df,sample_split,settings,.5,n_boot=5,
                             three_way_scenarios=SCENARIOS)


@pytest.mark.parametrize("legacy_batch", [False, True])
def test_old_dev_copy_cannot_open_holdout_after_policy_publication(legacy_batch, sample_df, sample_split, settings, tmp_path):
    from copy import deepcopy

    spec = {"method": "tfidf_lr"}
    dev = harness.run_dev(spec, sample_df, sample_split, settings, n_boot=5)
    stale = deepcopy(dev)
    locks = tmp_path / "locks"
    harness.bind_three_way_policies(spec, dev, sample_df, sample_split, settings, SCENARIOS, lock_dir=locks)
    if legacy_batch:
        next((settings.data_dir / "frozen").glob("policies-*/sources.json")).unlink()
    with pytest.raises(harness.HarnessError, match="superseded"):
        harness.prepare_holdout(spec, stale, sample_df, sample_split, settings, locks, n_boot=5)
    assert not locks.exists()
    if legacy_batch:
        updated = [dict(SCENARIOS[0], basis="updated synthetic scenario")]
        harness.bind_three_way_policies(spec, dev, sample_df, sample_split, settings, updated, lock_dir=locks)
        result = harness.run_holdout(spec, dev, sample_df, sample_split, settings, locks, n_boot=5)
        assert result.three_way_artifact.protocol_hash == dev.final_state["protocol_hash"]


def test_reservation_blocks_binding_after_open_marker_failure(sample_df, sample_split, settings, tmp_path, monkeypatch):
    spec = {"method": "tfidf_lr"}
    dev = harness.run_dev(spec, sample_df, sample_split, settings, n_boot=5)
    locks = tmp_path / "locks"
    writer = harness.atomic_json

    def fail_marker(path, content):
        if path.name == "holdout-opened.json":
            raise OSError("marker failure")
        writer(path, content)

    monkeypatch.setattr(harness, "atomic_json", fail_marker)
    with pytest.raises(OSError, match="marker failure"):
        harness.prepare_holdout(spec, dev, sample_df, sample_split, settings, locks, n_boot=5)
    assert next(locks.rglob("access.jsonl")).stat().st_size
    monkeypatch.setattr(harness, "_fit_policy_inputs", lambda *args: pytest.fail("optimization after reservation"))
    with pytest.raises(harness.HoldoutLockedError, match="reservation"):
        harness.bind_three_way_policies(spec, dev, sample_df, sample_split, settings, SCENARIOS, lock_dir=locks)


@pytest.fixture
def legacy_policy_chain(sample_df, sample_split, settings, tmp_path):
    from copy import deepcopy

    spec = {"method": "tfidf_lr"}
    dev = harness.run_dev(spec, sample_df, sample_split, settings, n_boot=5)
    snapshots = [deepcopy(dev)]
    locks = tmp_path / "locks"
    for basis in ("synthetic policy B", "synthetic policy C"):
        scenarios = [dict(SCENARIOS[0], basis=basis)]
        harness.bind_three_way_policies(spec, dev, sample_df, sample_split, settings, scenarios, lock_dir=locks)
        snapshots.append(deepcopy(dev))
    batches = [Path(item.final_state["directory"]).parent for item in snapshots[1:]]
    index = {batch.name: json.loads((batch / "sources.json").read_text()) for batch in batches}
    return spec, snapshots, batches, index, locks


@pytest.mark.parametrize("mixed", [False, True])
def test_legacy_policy_chain_accepts_only_verified_terminal_snapshot(
    legacy_policy_chain, sample_df, sample_split, settings, mixed,
):
    spec, snapshots, batches, index, locks = legacy_policy_chain
    root = settings.data_dir / "frozen"
    for batch in batches[:1] if mixed else batches:
        (batch / "sources.json").unlink()
    if mixed:
        del index[batches[1].name]
    harness.atomic_json(root / "legacy-policy-sources.json", index)
    for stale in snapshots[:-1]:
        with pytest.raises(harness.HarnessError, match="superseded"):
            harness.prepare_holdout(spec, stale, sample_df, sample_split, settings, locks, n_boot=5)
        assert not locks.exists()
    terminal = snapshots[-1]
    result = harness.run_holdout(spec, terminal, sample_df, sample_split, settings, locks, n_boot=5)
    assert result.three_way_artifact.protocol_hash == terminal.final_state["protocol_hash"]
    with pytest.raises(harness.HoldoutLockedError):
        harness.run_holdout(spec, terminal, sample_df, sample_split, settings, locks, n_boot=5)


@pytest.mark.parametrize("damage", ["missing", "fork", "cycle", "manifest", "seal", "absent",
                                           "wrong_order", "duplicate_key", "modern_source", "modern_manifest"])
def test_invalid_legacy_policy_lineage_fails_closed(
    legacy_policy_chain, sample_df, sample_split, settings, monkeypatch, damage,
):
    spec, snapshots, batches, index, locks = legacy_policy_chain
    root = settings.data_dir / "frozen"
    modern = damage.startswith("modern_")
    for batch in batches[:1] if modern else batches:
        (batch / "sources.json").unlink()
    a, b, c = [item.final_state["protocol_hash"] for item in snapshots]
    if damage == "missing":
        del index[batches[1].name]
    elif damage == "fork":
        index[batches[1].name] = {a: c}
    elif damage == "cycle":
        index[batches[0].name] = {c: b}
    elif damage == "manifest":
        index[batches[0].name] = {a: c}
    elif damage == "seal":
        path = Path(snapshots[1].final_state["directory"]) / "protocol.json"
        seal = json.loads(path.read_text())
        seal["config"]["scenarios"] = []
        harness.atomic_json(path, seal)
    elif damage == "wrong_order":
        index[batches[0].name] = {c: b}
        index[batches[1].name] = {a: c}
    elif modern:
        del index[batches[1].name]
        if damage == "modern_source":
            harness.atomic_json(batches[1] / "sources.json", {"0" * 64: c})
        else:
            (batches[1] / "manifest.json").unlink()
    recovery = root / "legacy-policy-sources.json"
    if damage == "duplicate_key":
        raw = json.dumps(index)
        recovery.write_text('{' + json.dumps(batches[0].name) + ': {}, ' + raw[1:])
    elif damage != "absent":
        harness.atomic_json(recovery, index)
    monkeypatch.setattr(harness, "_fit_policy_inputs", lambda *args: pytest.fail("unexpected optimization"))
    message = "superseded" if damage == "absent" else "legacy policy lineage"
    with pytest.raises(harness.HarnessError, match=message):
        terminal = snapshots[1] if modern or damage == "wrong_order" else snapshots[-1]
        harness.prepare_holdout(spec, terminal, sample_df, sample_split, settings, locks, n_boot=5)
    assert not locks.exists()
