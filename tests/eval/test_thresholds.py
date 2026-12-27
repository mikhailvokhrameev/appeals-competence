import math

import numpy as np
import pytest

from appeals.eval.thresholds import (
    ThreeWay,
    apply_three_way,
    three_way_metrics,
    three_way_thresholds,
)


def test_three_way_respects_constraints():
    y = np.array([0, 0, 1, 0, 1, 1, 1, 1])
    p = np.array([0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95])
    tw = three_way_thresholds(y, p, min_keep_precision=1.0, max_cb_in_cut=0.0)
    out = apply_three_way(p, tw)
    m = three_way_metrics(y, out)
    assert tw.feasible and m["keep_precision"] == 1.0 and m["cut_cb_share"] == 0.0
    assert m["auto_share"] == pytest.approx(6 / 8)
    assert m["review_share"] == pytest.approx(2 / 8)


def test_three_way_infeasible_sends_all_to_review():
    y = np.array([0, 1, 0, 1])
    p = np.array([0.9, 0.9, 0.9, 0.9])
    tw = three_way_thresholds(y, p, min_keep_precision=0.99, max_cb_in_cut=0.0)
    assert not tw.feasible and set(apply_three_way(p, tw)) == {"review"}
    assert tw.t_low == -math.inf and tw.t_high == math.inf


def test_three_way_one_side_may_be_empty():
    # вырезать нечего: отрицательные выше положительных, но «отсекать» без потерь нельзя
    y = np.array([1, 1, 0, 1])
    p = np.array([0.1, 0.2, 0.3, 0.9])
    tw = three_way_thresholds(y, p, min_keep_precision=1.0, max_cb_in_cut=0.0)
    out = apply_three_way(p, tw)
    assert tw.feasible
    assert list(out) == ["review", "review", "review", "keep"]
    assert tw.t_low == -math.inf


def test_three_way_requires_low_below_high():
    y = np.array([0, 1])
    p = np.array([0.2, 0.8])
    tw = three_way_thresholds(y, p, min_keep_precision=1.0, max_cb_in_cut=0.0)
    assert tw.t_low < tw.t_high
    assert list(apply_three_way(p, tw)) == ["cut", "keep"]


def test_three_way_ties_never_in_both_sets():
    y = np.array([0, 1, 1])
    p = np.array([0.5, 0.5, 0.5])
    tw = three_way_thresholds(y, p, min_keep_precision=0.0, max_cb_in_cut=1.0)
    assert tw.t_low < tw.t_high
    assert len(set(apply_three_way(p, tw))) == 1


def test_three_way_matches_bruteforce():
    rng = np.random.default_rng(0)
    for _ in range(30):
        n = int(rng.integers(5, 40))
        y = rng.integers(0, 2, n)
        p = np.round(rng.random(n), 1)
        px, qy = float(rng.choice([0.6, 0.8, 1.0])), float(rng.choice([0.0, 0.2, 0.4]))
        tw = three_way_thresholds(y, p, px, qy)
        vals = np.unique(p)
        best = 0
        for hi in [*vals, math.inf]:
            for lo in [-math.inf, *vals]:
                if not lo < hi:
                    continue
                keep, cut = p >= hi, p <= lo
                if keep.any() and y[keep].mean() < px:
                    continue
                if cut.any() and y[cut].mean() > qy:
                    continue
                best = max(best, int(keep.sum() + cut.sum()))
        got = three_way_metrics(y, apply_three_way(p, tw))["auto_share"]
        assert got == pytest.approx(best / n)
        assert tw.feasible == (best > 0)


def test_three_way_metrics_empty_sets_give_nan():
    y = np.array([0, 1])
    m = three_way_metrics(y, np.array(["review", "review"]))
    assert m["auto_share"] == 0.0 and m["review_share"] == 1.0
    assert math.isnan(m["keep_precision"]) and math.isnan(m["cut_cb_share"])


def test_apply_three_way_values():
    tw = ThreeWay(t_low=0.3, t_high=0.7, feasible=True)
    out = apply_three_way(np.array([0.1, 0.3, 0.5, 0.7, 0.9]), tw)
    assert list(out) == ["cut", "cut", "review", "keep", "keep"]
