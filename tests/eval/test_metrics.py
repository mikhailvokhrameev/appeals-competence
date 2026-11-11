import numpy as np
import pandas as pd
import pytest

from appeals.eval.metrics import (
    best_threshold,
    binary_metrics,
    poststratified_metrics,
    pr_auc,
    precision_keep_curve,
    recall_at_precision,
)


def test_fbeta_half_weights_precision():
    y = np.array([1, 1, 1, 0])
    yhat = np.array([1, 0, 0, 0])
    m = binary_metrics(y, yhat, beta=0.5)
    assert m["precision"] == 1.0 and m["recall"] == pytest.approx(1 / 3)
    assert m["fbeta"] == pytest.approx(1.25 * (1 / 3) / (0.25 + 1 / 3))
    assert m["f1"] == pytest.approx(0.5)
    assert m["keep_share"] == 0.25


def test_trivial_all_cb_scores():
    y = np.array([1, 1, 1, 0])
    m = binary_metrics(y, np.ones(4, int))
    assert m["precision"] == 0.75 and m["keep_share"] == 1.0


def test_no_predicted_positives_gives_undefined_precision_without_warnings(recwarn):
    y = np.array([1, 0, 1])
    m = binary_metrics(y, np.zeros(3, int))
    assert np.isnan(m["precision"]) and m["recall"] == 0.0
    assert m["f1"] == 0.0 and m["fbeta"] == 0.0 and m["keep_share"] == 0.0
    assert len(recwarn) == 0


def test_best_threshold_prefers_higher_on_tie():
    assert best_threshold(np.array([0, 1, 1]), np.array([0.2, 0.8, 0.9])) == 0.8


def test_best_threshold_real_tie_takes_higher():
    # t=0.9: TP=1, FP=0, FN=3; t=0.7: TP=2, FP=1, FN=2 — обе дают F0.5 = 0.625, ниже — меньше.
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 1, 1])
    p = np.array([0.9, 0.8, 0.7, 0.3, 0.3, 0.3, 0.3, 0.3, 0.1, 0.1])
    f = {t: binary_metrics(y, (p >= t).astype(int), beta=0.5)["fbeta"] for t in (0.9, 0.7)}
    assert f[0.9] == pytest.approx(f[0.7]) == pytest.approx(0.625)
    assert best_threshold(y, p, beta=0.5) == 0.9


def test_best_threshold_maximizes_fbeta():
    # t=0.9 даёт точность 1, полноту 1/2; t=0.4 — точность 2/3, полноту 1.
    y = np.array([0, 1, 0, 1])
    p = np.array([0.1, 0.9, 0.4, 0.4 + 1e-9])
    t = best_threshold(y, p, beta=0.5)
    yhat = (p >= t).astype(int)
    best = binary_metrics(y, yhat, beta=0.5)["fbeta"]
    for cand in p:
        assert best >= binary_metrics(y, (p >= cand).astype(int), beta=0.5)["fbeta"] - 1e-12


def test_pr_auc_perfect_and_matches_average_precision():
    y = np.array([0, 0, 1, 1])
    assert pr_auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    # ранжирование 1,0,1,0: AP = (1/1 + 2/3) / 2
    assert pr_auc(np.array([1, 0, 1, 0]), np.array([0.9, 0.8, 0.7, 0.1])) == pytest.approx(5 / 6)


def test_recall_at_precision():
    y = np.array([0, 0, 1, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.5, 0.8, 0.9])
    assert recall_at_precision(y, p, 1.0) == pytest.approx(2 / 3)
    assert recall_at_precision(y, p, 0.5) == pytest.approx(1.0)


def test_recall_at_precision_unreachable_is_zero():
    y = np.array([0, 1])
    p = np.array([0.9, 0.1])
    assert recall_at_precision(y, p, 0.99) == 0.0


def test_precision_keep_curve():
    y = np.array([0, 1, 1, 0])
    p = np.array([0.1, 0.4, 0.8, 0.6])
    df = precision_keep_curve(y, p)
    assert list(df.columns) == ["threshold", "precision", "keep_share"]
    assert isinstance(df, pd.DataFrame)
    assert df["threshold"].tolist() == [0.1, 0.4, 0.6, 0.8]
    assert df["keep_share"].tolist() == [1.0, 0.75, 0.5, 0.25]
    assert df["precision"].tolist() == pytest.approx([0.5, 2 / 3, 0.5, 1.0])


def test_poststratification_reweights():
    # страт A: точность 1.0, страт B: 0.5; в генсовокупности B в 3 раза больше
    y = np.array([1, 1, 0, 0, 1, 0, 1, 0])
    yhat = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    strata = np.array(["A"] * 4 + ["B"] * 4)
    pop = {"A": 100, "B": 300}
    m = poststratified_metrics(y, yhat, strata, pop)
    # веса: A = 100/4 = 25, B = 300/4 = 75
    # TP = 2*25 + 1*75 = 125; FP = 0*25 + 1*75 = 75; FN = 0*25 + 1*75 = 75
    assert m["precision"] == pytest.approx(125 / 200)
    assert m["recall"] == pytest.approx(125 / 200)
    assert m["precision"] == pytest.approx(0.25 * 1.0 + 0.75 * 0.5)
    assert m["precision"] != pytest.approx(binary_metrics(y, yhat)["precision"])
    b2 = 0.25
    assert m["fbeta"] == pytest.approx((1 + b2) * 0.625 * 0.625 / (b2 * 0.625 + 0.625))


def test_poststratification_unknown_stratum_raises():
    with pytest.raises(KeyError):
        poststratified_metrics(np.array([1]), np.array([1]), np.array(["Z"]), {"A": 5})
