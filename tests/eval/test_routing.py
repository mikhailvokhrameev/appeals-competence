"""Independent exhaustive oracle catches omitted routing boundaries and cost ties."""
import itertools
import numpy as np
import pytest
from sklearn.metrics import fbeta_score


def test_exact_search_matches_exhaustive_oracle():
    from appeals.eval.routing import fit_routing, apply_routing
    rng = np.random.default_rng(93)
    for _ in range(12):
        y = rng.integers(0, 2, 7)
        a = rng.choice([.1, .4, .8], 7)
        b = rng.choice([.2, .6, .9], 7)
        costs = np.column_stack([rng.integers(1, 4, 7), rng.integers(2, 9, 7)])
        bounds = [-np.inf, *np.unique(a), np.inf]
        thresholds = [-np.inf, *np.unique(b), np.inf]
        oracle = []
        for lo, hi, t in itertools.product(bounds, bounds, thresholds):
            if lo > hi:
                continue
            routed = (a >= lo) & (a < hi)
            pred = np.where(a < lo, 0, np.where(a >= hi, 1, b >= t))
            oracle.append((-fbeta_score(y, pred, beta=.5, zero_division=0),
                           *costs[routed].sum(axis=0), lo, hi, t))
        policy = fit_routing(y, a, b, costs, beta=.5)
        pred = apply_routing(a, b, policy)
        routed = (a >= policy.low) & (a < policy.high)
        actual = (-fbeta_score(y, pred, beta=.5, zero_division=0),
                  *costs[routed].sum(axis=0), policy.low, policy.high, policy.second_threshold)
        assert actual == min(oracle)


def test_routing_boundaries_and_fail_closed():
    from appeals.eval.routing import RoutingPolicy, apply_routing
    p = RoutingPolicy(.3, .7, .6)
    assert apply_routing([.1, .3, .7], [np.nan, .6, np.nan], p).tolist() == [0, 1, 1]
    with pytest.raises(ValueError):
        apply_routing([.4], [np.nan], p)
    with pytest.raises(ValueError):
        RoutingPolicy(.7, .3, .5)


def test_equal_quality_prefers_no_second_stage_calls():
    from appeals.eval.routing import fit_routing
    policy = fit_routing([1, 1, 1], [.2, .5, .8], [1., 1., 1.], [1, 1, 1], beta=.5)
    assert policy.low == policy.high == -np.inf
