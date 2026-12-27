"""Два порога решения: «оставить» / «отсечь» / «на проверку» (три исхода)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from appeals.eval.metrics import threshold_counts


@dataclass(frozen=True)
class ThreeWay:
    """`p >= t_high` — оставить, `p <= t_low` — отсечь, иначе — на проверку.

    `feasible=False` (пороги ±inf): ни одно обращение не решается автоматически.
    """

    t_low: float
    t_high: float
    feasible: bool


def three_way_thresholds(
    y, p, min_keep_precision: float = 0.95, max_cb_in_cut: float = 0.05
) -> ThreeWay:
    """Пара порогов с максимальной долей автоматически решённых при ограничениях.

    Ограничения: точность среди `p >= t_high` не ниже `min_keep_precision`, доля «ЦБ»
    среди `p <= t_low` не выше `max_cb_in_cut`. Кандидаты — уникальные значения `p`;
    любая сторона может быть пустой (`t_high = +inf`, `t_low = -inf`) и тогда
    ограничение выполняется тривиально; требуется `t_low < t_high`. Если лучшая доля
    автоматически решённых равна 0, возвращается `ThreeWay(-inf, +inf, False)`.
    При равной доле берётся наименьший `t_high`.
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    n = len(y)
    infeasible = ThreeWay(-math.inf, math.inf, False)
    if n == 0:
        return infeasible

    vals, keep_n, keep_tp = threshold_counts(y, p)
    # Верхняя сторона: кандидаты t_high = vals[i] (и +inf с пустым множеством).
    high_ok = keep_tp / keep_n >= min_keep_precision
    high_vals = np.append(vals[high_ok], math.inf)
    high_cnt = np.append(keep_n[high_ok], 0)
    # Нижняя сторона: кандидаты t_low = vals[i] (и -inf с пустым множеством); p <= t_low.
    cut_n = n - np.append(keep_n[1:], 0)
    cut_pos = y.sum() - np.append(keep_tp[1:], 0)
    low_ok = cut_pos / cut_n <= max_cb_in_cut
    low_vals = np.concatenate(([-math.inf], vals[low_ok]))
    low_cnt = np.concatenate(([0], cut_n[low_ok]))
    # С ростом t_low множество отсечённых растёт, поэтому для каждого t_high лучший
    # допустимый t_low — наибольший из тех, что строго меньше t_high.
    idx = np.searchsorted(low_vals, high_vals, side="left") - 1
    auto = high_cnt + low_cnt[idx]
    best = auto.max()
    if best == 0:
        return infeasible
    i = int(np.flatnonzero(auto == best)[0])
    return ThreeWay(t_low=float(low_vals[idx[i]]), t_high=float(high_vals[i]), feasible=True)


def apply_three_way(p, tw: ThreeWay) -> np.ndarray:
    """Исход для каждого обращения: `"keep"`, `"cut"` или `"review"`."""
    p = np.asarray(p, dtype=float)
    out = np.full(len(p), "review", dtype=object)
    out[p <= tw.t_low] = "cut"
    out[p >= tw.t_high] = "keep"
    return out.astype(str)


def three_way_metrics(y, outcomes) -> dict:
    """Доли исходов и качество автоматических решений.

    `keep_precision` — доля «ЦБ» среди «keep», `cut_cb_share` — доля «ЦБ» среди «cut».
    Если соответствующее множество пусто, значение — NaN (а не 0 или 1).
    """
    y = np.asarray(y).astype(int)
    outcomes = np.asarray(outcomes)
    n = len(y)
    keep, cut = outcomes == "keep", outcomes == "cut"
    return {
        "auto_share": float(np.mean(keep | cut)) if n else 0.0,
        "keep_precision": float(y[keep].mean()) if keep.any() else math.nan,
        "cut_cb_share": float(y[cut].mean()) if cut.any() else math.nan,
        "review_share": float(np.mean(outcomes == "review")) if n else 0.0,
    }
