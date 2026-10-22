"""Групповой бутстреп для произвольной статистики и парные сравнения методов.

Ресэмплируются группы целиком (почти-дубли держим вместе, иначе интервал оптимистичен);
интервал — процентильный. Статистика может вернуть NaN на вырожденном ресэмпле
(например, без положительных примеров): такие ресэмплы пропускаются; их число видно через
`return_n_valid=True` (четвёртый элемент — сколько ресэмплов из `n_boot` вошло в интервал).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np
from scipy.stats import binomtest

Stat = Callable[[np.ndarray], float]


def _resamples(
    n_items: int, groups: np.ndarray, n_boot: int, seed: int
) -> Iterator[np.ndarray]:
    """Индексы `n_boot` ресэмплов: выбираются группы с возвращением, их индексы склеиваются."""
    groups = np.asarray(groups)
    if groups.shape != (n_items,):
        raise ValueError(f"groups: ожидалась форма ({n_items},), получена {groups.shape}")
    _, inverse = np.unique(groups, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    counts = np.bincount(inverse)
    starts = np.cumsum(counts) - counts
    n_groups = len(counts)
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        drawn = rng.integers(0, n_groups, n_groups)
        lens = counts[drawn]
        offsets = np.cumsum(lens) - lens
        pos = np.arange(lens.sum()) + np.repeat(starts[drawn] - offsets, lens)
        yield order[pos]


def _interval(values: list[float], alpha: float) -> tuple[float, float, int]:
    """(нижняя, верхняя, число не-NaN ресэмплов)."""
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return float("nan"), float("nan"), 0
    lo, hi = np.percentile(arr, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi), int(arr.size)


def _result(head: float, values: list[float], alpha: float, return_n_valid: bool) -> tuple:
    lo, hi, n_valid = _interval(values, alpha)
    return (head, lo, hi, n_valid) if return_n_valid else (head, lo, hi)


def group_bootstrap_ci(
    stat: Stat,
    n_items: int,
    groups: np.ndarray,
    n_boot: int = 2000,
    seed: int = 20261022,
    alpha: float = 0.05,
    return_n_valid: bool = False,
) -> tuple:
    """(оценка на полной выборке, нижняя, верхняя граница) процентильного интервала.

    С `return_n_valid=True` — ещё число ресэмплов, где статистика не NaN.
    """
    estimate = float(stat(np.arange(n_items)))
    values = [float(stat(idx)) for idx in _resamples(n_items, groups, n_boot, seed)]
    return _result(estimate, values, alpha, return_n_valid)


def paired_bootstrap_diff(
    stat_a: Stat,
    stat_b: Stat,
    n_items: int,
    groups: np.ndarray,
    n_boot: int = 2000,
    seed: int = 20261022,
    alpha: float = 0.05,
    return_n_valid: bool = False,
) -> tuple:
    """Интервал разности `stat_a − stat_b` на общих ресэмплах: (разность на полной, нижняя, верхняя).

    С `return_n_valid=True` — ещё число ресэмплов, где разность не NaN.
    """
    full = np.arange(n_items)
    diff = float(stat_a(full)) - float(stat_b(full))
    values = [
        float(stat_a(idx)) - float(stat_b(idx))
        for idx in _resamples(n_items, groups, n_boot, seed)
    ]
    return _result(diff, values, alpha, return_n_valid)


def mcnemar(y, yhat_a, yhat_b) -> dict:
    """Точный двусторонний тест МакНемара по несогласным парам.

    b — A верен, B неверен; c — A неверен, B верен. Без несогласных пар p-value = 1.0.
    """
    y = np.asarray(y)
    ok_a = np.asarray(yhat_a) == y
    ok_b = np.asarray(yhat_b) == y
    b = int(np.sum(ok_a & ~ok_b))
    c = int(np.sum(~ok_a & ok_b))
    if b + c == 0:
        return {"b": b, "c": c, "pvalue": 1.0}
    return {"b": b, "c": c, "pvalue": float(binomtest(b, b + c, 0.5).pvalue)}
