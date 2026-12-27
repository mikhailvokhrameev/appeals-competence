"""Exact train-OOF routing search using cumulative confusion counts.

Cost is either one logical-call count per row or an (n, 2) array of
(logical calls, tokens). Canonical order is numeric (low, high, threshold).
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class RoutingPolicy:
    low: float
    high: float
    second_threshold: float

    def __post_init__(self):
        if any(np.isnan(x) for x in (self.low, self.high, self.second_threshold)) or self.low > self.high:
            raise ValueError("invalid routing boundaries")


def apply_routing(first_scores, second_scores, policy: RoutingPolicy) -> np.ndarray:
    first = np.asarray(first_scores, dtype=float)
    second = np.asarray(second_scores, dtype=float)
    if first.ndim != 1 or first.shape != second.shape or not np.isfinite(first).all():
        raise ValueError("invalid routing scores")
    routed = (first >= policy.low) & (first < policy.high)
    if not np.isfinite(second[routed]).all():
        raise ValueError("incomplete second-stage responses")
    result = (first >= policy.high).astype(int)
    result[routed] = second[routed] >= policy.second_threshold
    return result


def fit_routing(y, first_scores, second_scores, second_cost, beta: float) -> RoutingPolicy:
    y = np.asarray(y)
    first, second = np.asarray(first_scores, float), np.asarray(second_scores, float)
    cost = np.asarray(second_cost, float)
    if cost.ndim == 1:
        cost = np.column_stack((cost, np.zeros(len(cost))))
    if (y.ndim != 1 or not len(y) or first.shape != y.shape or second.shape != y.shape
            or cost.shape != (len(y), 2) or not np.isin(y, [0, 1]).all()
            or not np.isfinite(first).all() or not np.isfinite(second).all()
            or not np.isfinite(cost).all() or (cost < 0).any()
            or not np.isfinite(beta) or beta <= 0):
        raise ValueError("invalid routing training inputs")
    order = np.argsort(first, kind="stable")
    a, b, labels, costs = first[order], second[order], y[order], cost[order]
    bounds = np.r_[-np.inf, np.unique(a), np.inf]
    cuts = np.searchsorted(a, bounds, side="left")
    positive_prefix = np.r_[0, np.cumsum(labels)]
    cost_prefix = np.vstack((np.zeros(2), np.cumsum(costs, axis=0)))
    positives = int(y.sum())
    best_key, best = None, None
    for threshold in np.r_[-np.inf, np.unique(b), np.inf]:
        pred = b >= threshold
        tp_prefix = np.r_[0, np.cumsum(pred & (labels == 1))]
        fp_prefix = np.r_[0, np.cumsum(pred & (labels == 0))]
        for i, low in enumerate(bounds):
            left = cuts[i]
            # Vectorized exact evaluation of every upper boundary for this lower bound.
            right = cuts[i:]
            tp = positives - positive_prefix[right] + tp_prefix[right] - tp_prefix[left]
            fp = len(y) - right - (positives - positive_prefix[right]) + fp_prefix[right] - fp_prefix[left]
            denominator = (1 + beta**2) * tp + beta**2 * (positives - tp) + fp
            quality = np.divide((1 + beta**2) * tp, denominator,
                                out=np.zeros_like(tp, dtype=float), where=denominator != 0)
            routed_cost = cost_prefix[right] - cost_prefix[left]
            j = np.lexsort((bounds[i:], routed_cost[:, 1], routed_cost[:, 0], -quality))[0]
            key = (-quality[j], *routed_cost[j], low, bounds[i+j], threshold)
            if best_key is None or key < best_key:
                best_key = key
                best = RoutingPolicy(float(low), float(bounds[i+j]), float(threshold))
    return best
