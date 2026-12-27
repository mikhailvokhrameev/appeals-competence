import warnings

import numpy as np
import pytest

from appeals.eval.bootstrap import group_bootstrap_ci, mcnemar, paired_bootstrap_diff


def test_ci_contains_point_estimate():
    y = np.r_[np.ones(80), np.zeros(20)]
    est, lo, hi = group_bootstrap_ci(lambda idx: y[idx].mean(), 100, np.arange(100))
    assert lo <= est == 0.8 <= hi and hi - lo < 0.25


def test_groups_resampled_whole():
    # 2 группы по 50 одинаковых значений → ресэмпл даёт только 0, 0.5 или 1
    y = np.r_[np.ones(50), np.zeros(50)]
    g = np.r_[np.zeros(50), np.ones(50)]
    est, lo, hi = group_bootstrap_ci(lambda idx: y[idx].mean(), 100, g, n_boot=200)
    assert lo in (0.0, 0.5) and hi in (0.5, 1.0)


def test_resample_is_concatenation_of_whole_groups():
    g = np.array(["a", "a", "b", "c", "c", "c"])
    seen = []

    def stat(idx):
        seen.append(np.asarray(idx).copy())
        return 0.0

    group_bootstrap_ci(stat, 6, g, n_boot=50)
    sizes = {"a": {0, 1}, "b": {2}, "c": {3, 4, 5}}
    members = list(sizes.values())
    for idx in seen[1:]:  # seen[0] — полная выборка
        rest = list(idx)
        while rest:
            block = next(m for m in members if rest[0] in m)
            assert set(rest[: len(block)]) == block
            rest = rest[len(block) :]


def test_deterministic_for_seed():
    y = np.random.default_rng(0).integers(0, 2, 60).astype(float)
    g = np.arange(60) // 3
    r1 = group_bootstrap_ci(lambda i: y[i].mean(), 60, g, seed=7)
    r2 = group_bootstrap_ci(lambda i: y[i].mean(), 60, g, seed=7)
    r3 = group_bootstrap_ci(lambda i: y[i].mean(), 60, g, seed=8)
    assert r1 == r2 and r1 != r3


def test_nan_resamples_are_ignored_without_warnings():
    y = np.r_[np.ones(5), np.zeros(95)]

    def stat(idx):
        return float(y[idx].mean()) if y[idx].sum() > 0 else float("nan")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        est, lo, hi = group_bootstrap_ci(stat, 100, np.arange(100), n_boot=300)
    assert est == pytest.approx(0.05) and 0 < lo <= hi


def test_all_nan_resamples_give_nan_bounds():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        est, lo, hi = group_bootstrap_ci(
            lambda idx: float("nan"), 10, np.arange(10), n_boot=20
        )
    assert np.isnan(est) and np.isnan(lo) and np.isnan(hi)


def test_paired_diff_uses_same_resamples():
    y = np.random.default_rng(1).integers(0, 2, 80).astype(float)
    g = np.arange(80) // 2
    d, lo, hi = paired_bootstrap_diff(lambda i: y[i].mean(), lambda i: y[i].mean(), 80, g)
    assert d == 0.0 and lo == 0.0 and hi == 0.0


def test_paired_diff_detects_shift():
    y = np.random.default_rng(2).integers(0, 2, 200).astype(float)
    d, lo, hi = paired_bootstrap_diff(
        lambda i: y[i].mean() + 0.3, lambda i: y[i].mean(), 200, np.arange(200)
    )
    assert d == pytest.approx(0.3) and lo == pytest.approx(0.3) and hi == pytest.approx(0.3)


def test_mcnemar_identical_models():
    y = np.array([1, 0, 1])
    a = np.array([1, 0, 0])
    assert mcnemar(y, a, a) == {"b": 0, "c": 0, "pvalue": 1.0}


def test_mcnemar_known_value():
    # b=10, c=0 → p = 2 * 0.5**10
    y = np.ones(10, dtype=int)
    a = np.ones(10, dtype=int)  # A верна на всех
    b = np.zeros(10, dtype=int)  # B неверна на всех
    res = mcnemar(y, a, b)
    assert res["b"] == 10 and res["c"] == 0
    assert res["pvalue"] == pytest.approx(2 * 0.5**10)


def test_mcnemar_direction_and_types():
    y = np.array([1, 1, 0, 0])
    a = np.array([1, 0, 1, 0])  # верна: 0, 3
    b = np.array([0, 1, 0, 0])  # верна: 1, 2, 3
    res = mcnemar(y, a, b)
    assert res == {"b": 1, "c": 2, "pvalue": res["pvalue"]}
    assert type(res["b"]) is int and type(res["c"]) is int and type(res["pvalue"]) is float


def test_valid_resample_count_reported():
    y = np.r_[np.ones(5), np.zeros(95)]

    def stat(idx):
        return float(y[idx].mean()) if y[idx].sum() > 0 else float("nan")

    est, lo, hi, n_valid = group_bootstrap_ci(stat, 100, np.arange(100), n_boot=300, return_n_valid=True)
    assert (est, lo, hi) == group_bootstrap_ci(stat, 100, np.arange(100), n_boot=300)
    assert 0 < n_valid < 300
    *_, n_all = group_bootstrap_ci(lambda i: y[i].mean(), 100, np.arange(100), n_boot=50, return_n_valid=True)
    assert n_all == 50
    *_, n_diff = paired_bootstrap_diff(stat, stat, 100, np.arange(100), n_boot=300, return_n_valid=True)
    assert n_diff == n_valid


def test_mcnemar_skips_p_for_dependent_observations(monkeypatch):
    import appeals.eval.bootstrap as bootstrap

    def forbidden(*args, **kwargs):
        raise AssertionError('p-value must not be computed')

    monkeypatch.setattr(bootstrap, 'binomtest', forbidden)
    y = [1, 1, 0, 0]
    a, b = [1, 0, 0, 1], [0, 1, 0, 0]
    for options, reason in [({'groups': [1, 1, 2, 3]}, 'repeated_groups'),
                            ({'groups': [1, 2, 3, 4], 'dependent': True}, 'known_dependence')]:
        result = mcnemar(y, a, b, **options)
        assert (result['b'], result['c']) == (1, 2)
        assert result['pvalue'] is None
        assert result['independent_rows'] is False
        assert result['reason'] == reason


def test_mcnemar_unique_groups_retains_exact_test():
    result = mcnemar([1, 1, 1, 1], [1, 1, 1, 1], [0, 0, 0, 0], groups=[1, 2, 3, 4])
    assert result['pvalue'] == 0.125
    assert mcnemar([1], [1], [1], groups=[1])['pvalue'] == 1.0
