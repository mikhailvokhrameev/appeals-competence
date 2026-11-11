"""Метрики бинарной классификации; класс «ЦБ» = 1 — положительный.

Precision без положительных предсказаний не определена (NaN).
F-метрики используют счётчики и конвенцию zero_division=0.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve


def _ratio(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0


def _fbeta(precision: float, recall: float, beta: float) -> float:
    b2 = beta**2
    return _ratio((1 + b2) * precision * recall, b2 * precision + recall)


def _prf(tp: float, fp: float, fn: float, beta: float) -> tuple[float, float, float, float]:
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    return precision, recall, _fbeta(precision, recall, 1.0), _fbeta(precision, recall, beta)


def binary_metrics(y, yhat, beta: float = 0.5) -> dict:
    """Точность, полнота, F1, Fβ и доля оставленных (`yhat == 1`)."""
    y = np.asarray(y).astype(int)
    yhat = np.asarray(yhat).astype(int)
    tp = float(np.sum((y == 1) & (yhat == 1)))
    fp = float(np.sum((y == 0) & (yhat == 1)))
    fn = float(np.sum((y == 1) & (yhat == 0)))
    precision, recall, f1, fbeta = _prf(tp, fp, fn, beta)
    tn = float(np.sum((y == 0) & (yhat == 0)))
    p0, r0, f0, _ = _prf(tn, fn, fp, beta)
    return {
        "confusion_counts": dict(tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn)),
        "class_0": dict(precision=p0 if tn + fn else float("nan"), recall=r0, f1=f0),
        "class_1": dict(precision=precision if tp + fp else float("nan"), recall=recall, f1=f1),
        "macro_f1": (f0 + f1) / 2,
        "accuracy": _ratio(tp + tn, len(y)),
        "precision_denominator": int(tp + fp),
        "precision": precision if tp + fp else float("nan"),
        "recall": recall,
        "f1": f1,
        "fbeta": fbeta,
        "keep_share": float(np.mean(yhat == 1)) if len(yhat) else 0.0,
    }


def average_precision(y, p) -> float:
    """Average precision (не трапецеидальная площадь)."""
    return float(average_precision_score(np.asarray(y).astype(int), np.asarray(p, dtype=float)))


def recall_at_precision(y, p, min_precision: float) -> float:
    """Максимальная полнота при точности не ниже `min_precision`; 0.0, если недостижимо."""
    y = np.asarray(y).astype(int)
    if y.sum() == 0:
        return 0.0
    precision, recall, _ = precision_recall_curve(y, np.asarray(p, dtype=float))
    ok = precision >= min_precision
    return float(recall[ok].max()) if ok.any() else 0.0


def threshold_counts(y: np.ndarray, p: np.ndarray):
    """Уникальные p (по возрастанию) и для каждого порога t (`p >= t`): число оставленных и TP."""
    vals, inv = np.unique(p, return_inverse=True)
    n_at = np.bincount(inv, minlength=len(vals))
    pos_at = np.bincount(inv, weights=y, minlength=len(vals))
    keep_n = np.cumsum(n_at[::-1])[::-1]
    keep_tp = np.cumsum(pos_at[::-1])[::-1]
    return vals, keep_n, keep_tp


def precision_keep_curve(y, p) -> pd.DataFrame:
    """Точность и доля оставленных для `yhat = p >= t` по уникальным t (по возрастанию)."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    vals, keep_n, keep_tp = threshold_counts(y, p)
    return pd.DataFrame(
        {"threshold": vals, "precision": keep_tp / keep_n, "keep_share": keep_n / len(y)}
    )


def best_threshold(y, p, beta: float = 0.5) -> float:
    """Порог `t` (`yhat = p >= t`) с максимумом Fβ по уникальным значениям `p`.

    При равенстве Fβ выбирается больший порог.
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    if len(y) == 0:
        raise ValueError("пустой набор: порог выбрать не из чего")
    vals, keep_n, keep_tp = threshold_counts(y, p)
    vals = np.append(vals, np.nextafter(float(p.max()), np.inf))
    keep_n = np.append(keep_n, 0)
    keep_tp = np.append(keep_tp, 0)
    total_pos = y.sum()
    precision = np.divide(keep_tp, keep_n, out=np.zeros_like(keep_tp), where=keep_n > 0)
    recall = keep_tp / total_pos if total_pos > 0 else np.zeros_like(precision)
    b2 = beta**2
    den = b2 * precision + recall
    score = np.divide((1 + b2) * precision * recall, den, out=np.zeros_like(den), where=den > 0)
    best = score.max()
    return float(vals[np.flatnonzero(score >= best)[-1]])


def poststratified_metrics(
    y, yhat, strata, population_counts: Mapping, beta: float = 0.5
) -> dict:
    """Метрики с постстратификацией: вес примера страта s равен `N_s / n_s`.

    `strata` — метка страта каждого примера, `population_counts` — размер страта `N_s`
    в генеральной совокупности. Точность, полнота и Fβ считаются по взвешенным TP/FP/FN;
    `keep_share` — взвешенная доля оставленных.
    """
    y = np.asarray(y).astype(int)
    yhat = np.asarray(yhat).astype(int)
    strata = np.asarray(strata)
    weights = np.zeros(len(y), dtype=float)
    for s in np.unique(strata):
        if s not in population_counts:
            raise KeyError(f"нет размера страта {s!r} в population_counts")
        mask = strata == s
        weights[mask] = population_counts[s] / mask.sum()
    tp = float(np.sum(weights * ((y == 1) & (yhat == 1))))
    fp = float(np.sum(weights * ((y == 0) & (yhat == 1))))
    fn = float(np.sum(weights * ((y == 1) & (yhat == 0))))
    precision, recall, f1, fbeta = _prf(tp, fp, fn, beta)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fbeta": fbeta,
        "keep_share": _ratio(float(np.sum(weights * (yhat == 1))), float(weights.sum())),
    }


# Совместимость со старыми агрегатами и вызывающим кодом.
pr_auc = average_precision
