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


def mcnemar(y, yhat_a, yhat_b, *, groups=None, dependent=False) -> dict:
    """Точный двусторонний тест МакНемара по несогласным парам.

    b — A верен, B неверен; c — A неверен, B верен. Без несогласных пар p-value = 1.0.
    Уникальность групп не доказывает независимость: её необходимо обосновать отдельно.
    """
    y = np.asarray(y)
    ok_a = np.asarray(yhat_a) == y
    ok_b = np.asarray(yhat_b) == y
    b = int(np.sum(ok_a & ~ok_b))
    c = int(np.sum(~ok_a & ok_b))
    if groups is not None:
        groups = np.asarray(groups)
        if groups.shape != y.shape:
            raise ValueError("groups must match labels")
        repeated = len(np.unique(groups)) != len(y)
        independent = not (repeated or dependent)
        metadata = {"independent_rows": None if independent else False, "valid_group_evidence": None if independent else False,
                    "reason": "repeated_groups" if repeated else "known_dependence" if dependent else None}
        if not independent:
            return {"b": b, "c": c, "pvalue": None, **metadata}
    else:
        metadata = {}
        if dependent:
            return {"b": b, "c": c, "pvalue": None, "independent_rows": False,
                    "valid_group_evidence": False, "reason": "known_dependence"}
    if b + c == 0:
        return {"b": b, "c": c, "pvalue": 1.0, **metadata}
    return {"b": b, "c": c, "pvalue": float(binomtest(b, b + c, 0.5).pvalue), **metadata}


def paired_group_permutation(y, pred_a, pred_b, groups, *, beta, n_permutations, seed):
    """Two-sided F-beta test under exchangeability of paired independent groups."""
    from appeals.eval.metrics import binary_metrics
    y, a, b, groups = map(np.asarray, (y, pred_a, pred_b, groups))
    if y.ndim != 1 or not len(y) or any(v.shape != y.shape for v in (a, b, groups)):
        raise ValueError("paired arrays must have the same nonempty shape")
    if n_permutations < 1 or beta <= 0:
        raise ValueError("positive beta and permutation budget required")
    _, inverse = np.unique(groups, return_inverse=True)
    g = int(inverse.max()) + 1
    def difference(x, z):
        return binary_metrics(y, x, beta)['fbeta'] - binary_metrics(y, z, beta)['fbeta']
    observed = difference(a, b)
    exact = 2 ** g <= n_permutations
    draws = 2 ** g if exact else n_permutations
    rng = np.random.default_rng(seed)
    # Group-level sufficient counts avoid rescoring every record on every draw.
    def counts(pred):
        return np.array([np.bincount(inverse, weights=mask, minlength=g) for mask in
                         ((y == 1) & (pred == 1), (y == 0) & (pred == 1),
                          (y == 1) & (pred == 0))]).T
    ca, cb = counts(a), counts(b)
    base_a, base_b, delta = ca.sum(axis=0), cb.sum(axis=0), cb - ca
    def fscore(c):
        tp, fp, fn = c.T
        den = (1 + beta**2) * tp + fp + beta**2 * fn
        return np.divide((1 + beta**2) * tp, den, out=np.zeros_like(tp), where=den > 0)
    extreme = 0
    for start in range(0, draws, 2048):
        size = min(2048, draws - start)
        if exact:
            swaps = ((np.arange(start, start + size)[:, None] >> np.arange(g)) & 1)
        else:
            swaps = rng.integers(0, 2, (size, g))
        change = swaps @ delta
        values = fscore(base_a + change) - fscore(base_b - change)
        extreme += int(np.sum(np.abs(values) >= abs(observed) - 1e-14))
    p = extreme / draws if exact else (extreme + 1) / (draws + 1)
    return dict(difference=observed, pvalue=p, draws=draws, exact=exact,
                n_groups=g, seed=seed, resolution=1 / (draws if exact else draws + 1),
                monte_carlo_se=0.0 if exact else float(np.sqrt(p * (1-p) / draws)),
                null_hypothesis='paired predictions exchangeable within independent groups',
                metric='fbeta', alternative='two_sided')


def holm_adjust(pvalues: dict[str, float], alpha: float) -> dict:
    """Holm step-down adjustment over the entire prespecified family."""
    if not 0 < alpha < 1 or any(not np.isfinite(p) or not 0 <= p <= 1 for p in pvalues.values()):
        raise ValueError("invalid p-values or alpha")
    result, previous = {}, 0.0
    for i, (key, p) in enumerate(sorted(pvalues.items(), key=lambda item: item[1])):
        previous = min(1.0, max(previous, (len(pvalues) - i) * p))
        result[key] = dict(pvalue=p, adjusted_pvalue=previous, reject=previous <= alpha)
    return result
