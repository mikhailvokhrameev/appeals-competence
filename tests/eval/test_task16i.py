import numpy as np
import pytest
from appeals.eval.metrics import binary_metrics
from appeals.eval import bootstrap


def test_metrics_report_both_classes_and_undefined_precision():
    m = binary_metrics([1, 0], [0, 0])
    assert np.isnan(m['precision'])
    assert m['confusion_counts'] == {'tp': 0, 'fp': 0, 'fn': 1, 'tn': 1}
    assert m['class_0']['recall'] == 1
    assert m['macro_f1'] == pytest.approx(1 / 3)


def test_exact_swaps_whole_group_and_identical_predictions():
    test = bootstrap.paired_group_permutation
    assert test([1, 0], [1, 0], [1, 0], ['a', 'b'], beta=.5, n_permutations=8, seed=1)['pvalue'] == 1
    r = test([1, 0], [1, 0], [0, 1], ['a', 'a'], beta=.5, n_permutations=8, seed=1)
    assert r['pvalue'] == 1
    assert r['draws'] == 2 and r['exact']


def test_holm_counts_entire_family():
    r = bootstrap.holm_adjust({'a': .01, 'b': .03, 'c': .04, 'd': .9}, .05)
    assert r['a']['adjusted_pvalue'] == .04
    assert r['b']['adjusted_pvalue'] == .09
    assert not r['b']['reject']


def test_fbeta_gain_does_not_imply_accuracy_gain():
    y = [1, 1, 1, 1, 1, 0, 0]
    a = binary_metrics(y, [1, 1, 0, 0, 0, 0, 0])
    b = binary_metrics(y, [1, 1, 1, 1, 1, 1, 1])
    assert a['fbeta'] > b['fbeta']
    assert a['accuracy'] < b['accuracy']


def test_exact_threshold_is_not_limited_to_coarse_plot_grid():
    from appeals.eval.metrics import best_threshold
    assert best_threshold([0, 1], [.501, .502]) == .502


def test_monte_carlo_seed_correction_and_resolution():
    r = bootstrap.paired_group_permutation([1, 0, 1], [1, 0, 1], [0, 1, 0],
                                         ['a', 'b', 'c'], beta=.5, n_permutations=3, seed=4)
    assert not r['exact'] and r['draws'] == 3
    assert r['resolution'] == .25
    assert r['pvalue'] >= .25
    assert r == bootstrap.paired_group_permutation([1, 0, 1], [1, 0, 1], [0, 1, 0],
                                                  ['a', 'b', 'c'], beta=.5, n_permutations=3, seed=4)


def test_empty_subgroup_has_explicit_undefined_interval_diagnostics():
    from appeals.eval.harness import _metrics_with_ci
    empty = np.array([], dtype=float)
    m = _metrics_with_ci(empty, empty, None, empty, .5, 5, 1)
    assert m['interval_diagnostics']['precision']['n_valid'] == 0
    assert m['interval_diagnostics']['precision']['denominator'] == 0
    assert np.isnan(m['precision'][0])


def test_negative_subgroup_keeps_zero_precision_and_fbeta_resamples():
    from appeals.eval.harness import _metrics_with_ci
    m = _metrics_with_ci(np.array([0, 0]), np.array([1, 0]), None,
                         np.array(['a', 'a']), .5, 12, 1)
    assert m['precision'] == [0, 0, 0]
    assert m['fbeta'] == [0, 0, 0]
    assert m['n_boot_valid']['precision'] == 12
    assert m['n_boot_valid']['fbeta'] == 12
    assert m['n_boot_valid']['recall'] == 0
    assert np.isnan(m['recall'][0])


def test_resample_definability_is_metric_specific():
    from appeals.eval.harness import _stats
    stats = _stats(np.array([1, 0, 0]), np.array([1, 1, 0]),
                   np.array([1, 1, 0]), .5)
    assert stats['precision'](np.array([1])) == 0
    assert stats['fbeta'](np.array([1])) == 0
    assert np.isnan(stats['recall'](np.array([1])))
    assert np.isnan(stats['precision'](np.array([2])))
    assert stats['fbeta'](np.array([2])) == 0


def test_fbeta_diagnostics_use_count_formula_denominator():
    from appeals.eval.harness import _metrics_with_ci
    m = _metrics_with_ci(np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0]), None,
                         np.arange(4), .5, 12, 1)
    d = m['interval_diagnostics']['fbeta']
    assert d['denominator'] == 2.5  # 1.25 TP + FP + .25 FN
    assert d['denominator_definition'] == '(1+beta^2)*TP + FP + beta^2*FN'
    assert d['confusion_counts'] == {'tp': 1, 'fp': 1, 'fn': 1, 'tn': 1}
