"""Independent three-outcome training on dev stage OOF scores and frozen evaluation.

All score matrices and per-row provenance are private artifacts, outside git.
Binary policy decisions must never be passed as stage probability scores.
"""
from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd
from appeals.experiments.protocol import digest


@dataclass(frozen=True)
class ThreeWayPolicy:
    boundaries: tuple
    x: float
    y_max: float
    basis: str
    auto_share_dev: float

    def to_dict(self):
        return asdict(self)


def _scores(scores, *, complete=True):
    a=np.asarray(scores,dtype=float)
    if a.ndim==1:
        a=a[:,None]
    if a.ndim!=2 or not len(a) or a.shape[1] not in (1,2) or np.isinf(a[:,0]).any() or (complete and not np.isfinite(a).all()):
        raise ValueError('complete one- or two-stage scores required')
    return a


def apply_three_way(scores, policy):
    a=_scores(scores, complete=False)
    if len(policy.boundaries)!=a.shape[1]:
        raise ValueError('stage provenance mismatch')
    decisions=np.full(len(a),'review',dtype='<U6')
    for stage,(low,high) in enumerate(policy.boundaries):
        pending=decisions=='review'
        pending &= np.isfinite(a[:,stage])
        if stage:
            pending &= np.isfinite(a[:,0])
        decisions[pending & (a[:,stage]<low)]='cut'
        decisions[pending & (a[:,stage]>=high)]='keep'
    return decisions


def flow_estimate(decisions):
    d=np.asarray(decisions)
    if d.ndim!=1 or not len(d) or not np.isin(d,['keep','cut','review']).all():
        raise ValueError('nonempty three-way decisions required')
    return {'shares':{name:float(np.mean(d==name)) for name in ('keep','cut','review')}}


def branch_quality(y, decisions, weights=None):
    y=np.asarray(y)
    if y.shape!=decisions.shape or not np.isin(y,[0,1]).all():
        raise ValueError('aligned binary labels required')
    w=np.ones(len(y)) if weights is None else weights
    keep,cut=decisions=='keep',decisions=='cut'
    return {'precision_keep':float(np.sum(w[keep]*y[keep])/w[keep].sum()) if w[keep].sum()>0 else None,
            'cb_share_cut':float(np.sum(w[cut]*y[cut])/w[cut].sum()) if w[cut].sum()>0 else None}


def evaluate_three_way(labels, scores, policy):
    """Evaluate frozen decisions and common flow and quality metrics."""
    decisions = apply_three_way(scores, policy)
    return decisions, {**flow_estimate(decisions)['shares'], **branch_quality(labels, decisions)}


def _lexicographic_min_index(*keys):
    """Linear reductions, retaining canonical ties without sorting candidates."""
    active=np.arange(len(keys[0]))
    for key in keys:
        active=active[key[active]==np.min(key[active])]
        if len(active)==1:
            break
    return int(active[0])


def _boundaries(unique, strict):
    if strict:
        # Distinct thresholds may describe the same partition between observations.
        unique = np.union1d(unique, np.nextafter(unique, np.inf))
    return np.r_[-np.inf, unique, np.inf]


def fit_three_way(labels, stage_oof_scores, *, x, y_max, basis, stage='dev',
                  score_kind='stage_score', strict=False):
    """Exact maximum automatic share; each branch has its own reachable boundaries.

    A second stage is invoked only for first-stage review. Complete train-OOF
    scores for both stages permit exact policy search without binary-score mixing.
    Callers must obtain OOF scores with all upstream selection nested in train.
    The nested profile uses strict bounds and requires both automatic branches
    to be nonempty. Missing scores handled by this profile stay with the operator.
    """
    if (stage!='dev' or score_kind=='decision' or not basis.strip()
            or not 0<=x<=1 or not 0<=y_max<=1):
        raise ValueError('dev scores and explicit scenario basis required')
    a=_scores(stage_oof_scores, complete=not strict)
    if np.isinf(a).any():
        raise ValueError('infinite stage scores are invalid')
    branch_quality(labels,np.full(len(a),'review'))
    # Histogram over the two score ranks gives sufficient counts for every
    # routed rectangle. For fixed first-stage bounds, cut and keep constraints
    # depend on separate prefixes/suffixes of the routed second scores. A prefix
    # maximum finds the largest feasible cut for every keep boundary in O(m).
    # All first-stage boundary pairs are considered: O(u^2 v), O(uv) memory.
    y=np.asarray(labels, dtype=int)
    if a.shape[1]==1:
        finite = np.flatnonzero(np.isfinite(a[:,0]))
        order = finite[np.argsort(a[finite,0], kind='stable')]
        bounds = _boundaries(np.unique(a[order,0]), strict)
        counts = np.searchsorted(a[order,0], bounds, side='left')
        positives = np.r_[0, np.cumsum(y[order])][counts]
        keep_count = len(order) - counts
        cut_valid = positives <= y_max * counts
        keep_valid = positives[-1] - positives >= x * keep_count
        if strict:
            cut_valid &= counts > 0
            keep_valid &= keep_count > 0
        low, high = np.where(np.triu(cut_valid[:,None] & keep_valid[None,:], k=int(strict)))
        if not len(low):
            return None
        auto = counts[low] + keep_count[high]
        chosen=_lexicographic_min_index(-auto,low,high)
        i,j=int(low[chosen]),int(high[chosen])
        return ThreeWayPolicy(((float(bounds[i]),float(bounds[j])),),x,y_max,basis,
                              float(auto[chosen]/len(y)))
    # Missing first-stage scores never enter either stage. Missing second-stage
    # scores count toward the route size but never toward cut or keep there.
    first_valid = np.isfinite(a[:,0])
    first, second = a[first_valid].T
    target = y[first_valid]
    unique = [np.unique(first), np.unique(second[np.isfinite(second)])]
    bounds = [_boundaries(u, strict) for u in unique]
    offsets = [np.searchsorted(u, b, side='left') for u, b in zip(unique, bounds, strict=True)]
    first_rank = np.searchsorted(unique[0], first)
    second_rank = np.searchsorted(unique[1], second)
    shape = (len(unique[0]), len(unique[1]) + 1)
    histogram = np.zeros(shape, dtype=np.int64)
    positives = np.zeros_like(histogram)
    np.add.at(histogram, (first_rank, second_rank), 1)
    np.add.at(positives, (first_rank, second_rank), target)

    def cumulative(grid):
        padded = np.pad(grid.cumsum(0).cumsum(1), ((1,0), (1,0)))
        totals = padded[offsets[0], -1]
        return padded[np.ix_(*offsets)], totals

    count, first_count = cumulative(histogram)
    positive, first_positive = cumulative(positives)
    n = len(a)
    m = len(bounds[1])
    index = np.arange(m)[None,:]
    best_key=None; best=None
    for left in range(len(bounds[0])):
        right=np.arange(left + int(strict),len(bounds[0]))
        if not len(right):
            continue
        routed=first_count[right]-first_count[left]
        cut_count=count[right]-count[left]
        cut_positive=positive[right]-positive[left]
        outside_cut=first_count[left]; outside_cut_positive=first_positive[left]
        outside_keep=len(first)-first_count[right]
        outside_keep_positive=first_positive[-1]-first_positive[right]
        cut_valid=(cut_positive+outside_cut_positive <= y_max*(cut_count+outside_cut))
        if strict:
            cut_valid &= cut_count + outside_cut > 0
        # Encoding maximizes number cut, then minimizes lower boundary index.
        encoded=np.where(cut_valid,cut_count*(m+1)+(m-index),-1)
        prefix=np.maximum.accumulate(encoded,axis=1)
        if strict:
            prefix = np.pad(prefix[:, :-1], ((0, 0), (1, 0)), constant_values=-1)
        lower=m-(prefix % (m+1))
        best_cut=prefix//(m+1)
        keep_count=cut_count[:, -1:] - cut_count
        keep_positive=(positive[right,-1]-positive[left,-1])[:,None]-cut_positive
        keep_valid=(keep_positive+outside_keep_positive[:,None] >=
                    x*(keep_count+outside_keep[:,None]))
        if strict:
            keep_valid &= keep_count + outside_keep[:,None] > 0
        automatic=outside_cut+outside_keep[:,None]+best_cut+keep_count
        valid=keep_valid & (prefix>=0)
        # Per-left vectorized winner; exact lexicographic tie order matches brute force.
        rr,hh=np.where(valid)
        if not len(rr):
            continue
        chosen=_lexicographic_min_index(-automatic[rr,hh],routed[rr],right[rr],lower[rr,hh],hh)
        r,h=int(rr[chosen]),int(hh[chosen])
        l=int(lower[r,h]); rfirst=int(right[r])
        boundary=((float(bounds[0][left]),float(bounds[0][rfirst])),
                  (float(bounds[1][l]),float(bounds[1][h])))
        key=(-int(automatic[r,h]),int(routed[r]),boundary)
        if best_key is None or key<best_key:
            best_key=key
            best=ThreeWayPolicy(boundary,x,y_max,basis,float(automatic[r,h]/n))
    return best


@dataclass(frozen=True)
class ThreeWayArtifact:
    """Reference to private runner-produced state, not caller-provided scores."""
    reservation_directory: object
    seal_directory: object
    protocol_hash: str


def predict_frozen_three_way(model, texts, meta, policies, *, binary_scores):
    """Reuse binary stage logs; fetch second scores only for the union of frozen routes."""
    if not policies:
        return []
    two_stage=any(len(p.boundaries)==2 for p in policies)
    if two_stage:
        log=model.stage_log.iloc[-len(texts):]
        if len(log)!=len(texts):
            raise ValueError('missing stage provenance')
        first=log.first_score.to_numpy(float)
        second=log.second_score.to_numpy(float).copy()
        binary_routed=np.isfinite(second)
        if hasattr(model, "policy"):
            binary_routed |= (first >= model.policy.low) & (first < model.policy.high)
        needed=np.zeros(len(texts),dtype=bool)
        for p in policies:
            if len(p.boundaries)!=2:
                raise ValueError('inconsistent frozen stage counts')
            low,high=p.boundaries[0]
            needed |= (first>=low)&(first<high)
        missing=np.flatnonzero(needed & ~binary_routed)
        if len(missing):
            if hasattr(model,'stage_counts'):
                model.stage_counts['llm']+=len(missing)
            from appeals.experiments.execution import planned
            values=np.asarray(planned("additional-second", "predict", len(missing), model.llm.predict_proba, [texts[i] for i in missing],
                None),float)
            if values.shape!=(len(missing),):
                if hasattr(model,'stage_counts'):
                    model.stage_counts['llm_fallback']+=len(missing)
                raise ValueError('incomplete second-stage responses')
            second[missing]=values
        scores=np.column_stack((first,second))
    else:
        scores=np.asarray(binary_scores,float)[:,None]
        binary_routed=np.zeros(len(texts),dtype=bool)
    outcomes=[apply_three_way(scores,p) for p in policies]
    rows=[]
    for i in range(len(texts)):
        provenance=[]
        for p in policies:
            low,high=p.boundaries[0]
            provenance.append('second' if len(p.boundaries)==2 and low<=scores[i,0]<high else 'first')
        rows.append({'id':str(meta.iloc[i]['id']),
                     'stage_scores':[float(v) if np.isfinite(v) else None for v in scores[i]],
                     'decisions':[str(d[i]) for d in outcomes], 'provenance':provenance,
                     'binary_provenance':'second' if binary_routed[i] else 'first'})
    return rows


def routing_counts(rows, n_policies):
    """Separate policy demand from union execution; shared responses count once.

    Logical LLM calls include both stages, votes and retries according to CostLog;
    second_rows counts routed originals, never logical calls or policy overlaps.
    """
    n=len(rows)
    def summary(count):
        return {'n':n,'second_rows':count,'second_share':count/n if n else 0.}
    binary=[r['binary_provenance']=='second' for r in rows]
    three_way=[[r['provenance'][j]=='second' for r in rows] for j in range(n_policies)]
    union=[binary[i] or any(route[i] for route in three_way) for i in range(n)]
    return {'binary':summary(sum(binary)),
            'three_way':[summary(sum(route)) for route in three_way],
            'actual':{**summary(sum(union)),'llm_calls':sum(r['llm_calls'] for r in rows)}}


def operating_points(artifact, *unprotected, **kwargs):
    """Read only completed, reserved checkpoint scores under their original frozen seal.

    Local private files are trusted state (same trust boundary as 16J model pickles).
    Content hashes detect modification/reordering; this is not a security boundary
    against an owner deliberately rewriting reservation, seal and all checkpoints.
    """
    import json
    import hashlib
    from pathlib import Path
    if not isinstance(artifact,ThreeWayArtifact) or unprotected or kwargs:
        raise ValueError('reserved checkpoint artifact required; unprotected scores/labels rejected')
    directory=Path(artifact.reservation_directory)
    seal_directory=Path(artifact.seal_directory)
    state=json.loads((directory/'reservation.json').read_text())
    if state.get('protocol_hash')!=artifact.protocol_hash:
        raise ValueError('reservation protocol mismatch')
    seal=json.loads((seal_directory/'protocol.json').read_text())
    if (digest({k:v for k,v in seal.items() if k!='protocol_hash'})!=artifact.protocol_hash
            or seal.get('protocol_hash')!=artifact.protocol_hash):
        raise ValueError('frozen protocol hash mismatch')
    if hashlib.sha256((seal_directory/'model.pkl').read_bytes()).hexdigest()!=seal['artifacts']['snapshot_sha256']:
        raise ValueError('frozen model checksum mismatch')
    checkpoint=json.loads((directory/'scores.json').read_text())
    if not state.get('checkpoint_hash') or digest(checkpoint)!=state['checkpoint_hash']:
        raise ValueError('checkpoint checksum mismatch')
    binding=checkpoint.get('binding',{})
    expected={'protocol_hash':artifact.protocol_hash,'data_hash':state['data_hash'],
              'split_hash':state['split_hash'],'snapshot_sha256':seal['artifacts']['snapshot_sha256'],
              'row_ids':state.get('row_ids')}
    if binding!=expected or binding!=state.get('binding'):
        raise ValueError('reservation/data/model/row order binding mismatch')
    if seal['config']['data']!=state['data_hash'] or seal['config']['split']!=state['split_hash']:
        raise ValueError('frozen dataset/split mismatch')
    rows=checkpoint.get('three_way',[])
    if [r['id'] for r in rows]!=expected['row_ids'] or len(checkpoint['scores'])!=len(rows):
        raise ValueError('checkpoint row order/completeness mismatch')
    scenarios=seal['config'].get('scenarios',[])
    policies=seal['selection'].get('three_way',[])
    if not policies or len(scenarios)!=len(policies):
        raise ValueError('frozen scenarios and policies required')
    records=[]
    labels=np.asarray([r['label'] for r in rows])
    scores=np.array([r['stage_scores'] for r in rows],float)
    for index,(scenario,raw) in enumerate(zip(scenarios,policies)):
        p=ThreeWayPolicy(**raw)
        if any(scenario.get(k)!=getattr(p,k) for k in ('x','y_max','basis')):
            raise ValueError('scenario mismatch')
        d=apply_three_way(scores,p)
        if d.tolist()!=[r['decisions'][index] for r in rows]:
            raise ValueError('checkpoint decisions differ from frozen policy')
        records.append({'x':p.x,'y_max':p.y_max,'basis':p.basis,
                        **{k+'_share':v for k,v in flow_estimate(d)['shares'].items()},
                        **branch_quality(labels,d)})
    return pd.DataFrame(records)


def poststratified_metrics(labels, strata, decisions, target_sizes, *, assumptions_confirmed=False):
    """Transfer requires a complete target-stratum census and justified within-stratum transport."""
    if (not assumptions_confirmed or not target_sizes
            or any(not np.isfinite(v) or v<0 for v in target_sizes.values())
            or sum(target_sizes.values())<=0):
        return {'status':'unavailable','reason':'target sizes and transport assumptions required'}
    strata=np.asarray(strata); d=np.asarray(decisions)
    if strata.shape!=d.shape or len(labels)!=len(d) or not np.isin(d,['keep','cut','review']).all():
        raise ValueError('aligned strata, labels and decisions required')
    if any(v>0 and not np.any(strata==k) for k,v in target_sizes.items()):
        return {'status':'unavailable','reason':'nonzero target stratum has no labeled observations'}
    if set(strata)-set(target_sizes):
        return {'status':'unavailable','reason':'incomplete target census'}
    weights=np.array([target_sizes[k]/np.sum(strata==k) for k in strata])
    return {'status':'estimated_under_assumptions',**branch_quality(labels,d,weights)}
