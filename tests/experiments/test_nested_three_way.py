import numpy as np

from appeals.experiments.exp3 import ThreeWayPolicy, apply_three_way, fit_three_way
from appeals.experiments.nested_three_way import evaluate_scenarios, fit_scenarios


SCENARIOS = [{"min_keep_precision": 1.0, "max_cb_among_cut": 0.0}]


def test_frozen_boundaries_and_refusals():
    policy = ThreeWayPolicy(((.2, .8), (.1, .9)), 1, 0, "synthetic", .5)
    scores = [[.1, .95], [.2, .1], [.2, np.nan], [.8, 0], [.8, .5], [np.nan, 1]]
    assert apply_three_way(scores, policy).tolist() == ["cut", "review", "review", "keep", "keep", "review"]


def test_inner_fit_and_external_violations():
    scores = [0, 0, 1, 1, np.nan]
    labels = [0, 0, 1, 1, 1]
    cases = fit_scenarios(labels, scores, SCENARIOS)
    inner, = evaluate_scenarios(labels, scores, cases)
    assert inner["automatic_coverage"] == cases[0]["policy"]["auto_share_dev"] == .8
    outer, = evaluate_scenarios([1, 1, 0, 0, 1], scores, cases)
    assert outer["violations"] == ["min_keep_precision", "max_cb_among_cut"]
    assert outer["counts"] == {"keep": 2, "cut": 2, "review": 1}
    assert outer["cut_share_cb"] == 2 / 3
    assert outer["cut_share_not_cb"] == 0


def test_empty_branch_and_unattainable_scenario():
    cases = fit_scenarios([0, 1], [.5, .5], SCENARIOS)
    assert cases[0]["status"] == "infeasible"
    assert evaluate_scenarios([0, 1], [.5, .5], cases)[0]["status"] == "infeasible"
    control, = evaluate_scenarios([1], None, fit_scenarios(None, None, SCENARIOS, control=True))
    assert control["counts"] == {"keep": 1, "cut": 0, "review": 0}
    assert control["cb_share_cut"] == control["cut_share_not_cb"] == "—"
    assert control["violations"] == ["max_cb_among_cut"]


def test_routed_fit_uses_only_available_scores_on_each_stage():
    scores = [[.5, 0], [.5, 1], [.5, np.nan], [np.nan, 1]]
    labels = [0, 1, 1, 1]
    policy = fit_three_way(labels, scores, x=1, y_max=0, basis="synthetic", strict=True)
    assert policy.auto_share_dev == .5
    assert all(low < high for low, high in policy.boundaries)
    assert apply_three_way(scores, policy).tolist() == ["cut", "keep", "review", "review"]


def test_frozen_policy_can_have_an_empty_external_branch():
    cases = fit_scenarios([0, 1], [0, 1], SCENARIOS)
    outer, = evaluate_scenarios([1], [1], cases)
    assert outer["policy"] == cases[0]["policy"]
    assert outer["counts"] == {"keep": 1, "cut": 0, "review": 0}
    assert outer["cb_share_cut"] == "—"
    assert outer["violations"] == ["max_cb_among_cut"]


def test_unselected_configuration_is_distinct_from_infeasible_scenario():
    cases = fit_scenarios([0, 1], None, SCENARIOS)
    outer, = evaluate_scenarios([0, 1], None, cases)
    assert outer["status"] == "no_selected_variant"
    assert outer["policy"] is None
