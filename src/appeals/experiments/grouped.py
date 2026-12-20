"""Component dependencies and frozen decisions for the grouped profile."""

import numpy as np

from appeals.eval.routing import RoutingPolicy, apply_routing

BASE_METHODS = ("all_cb", "tfidf_lr", "encoder_lr")
COMPONENTS = (("llm_zero", "classify_v1", 0), ("llm_few", "classify_v1", 4),
              ("llm_verify", "verify_v1", 0))
VOTES = 3
MAX_OUTPUT_TOKENS = 64
ROUTES = {"cascade": ["llm_zero", "llm_verify"], "hybrid": ["encoder_lr", "llm_few"]}


def components_for(methods):
    """Return unique components in the order they are first needed."""
    return tuple(dict.fromkeys(stage for name in methods for stage in ROUTES.get(name, [name])))


def combine_scores(methods, component_scores, records):
    """Apply frozen decisions to a complete or selected set of methods."""
    scores = {}
    for name in components_for(methods):
        if name not in component_scores:
            raise ValueError(f"{name}: отсутствуют оценки зафиксированного компонента")
        values = np.asarray(component_scores[name], dtype=float)
        if (values.shape != (records,) or not np.isfinite(values).all()
                or ((values < 0) | (values > 1)).any()
                or (name == "all_cb" and not np.equal(values, 1).all())):
            raise ValueError(f"{name}: получены некорректные оценки")
        scores[name] = values
    results = {}
    for name, frozen in methods.items():
        if name in ROUTES:
            first, second = (scores[stage] for stage in ROUTES[name])
            route = RoutingPolicy(**{key: float(value) for key, value in frozen["policy"].items()})
            routed = (first >= route.low) & (first < route.high)
            decisions = apply_routing(first, second, route)
            results[name] = {"decisions": decisions.tolist(), "routed": int(routed.sum())}
        else:
            values = scores[name]
            threshold = frozen["threshold"]
            decisions = values.astype(int) if threshold is None else (values >= threshold).astype(int)
            results[name] = {"decisions": decisions.tolist()}
    return results


def fit_route(labels, first, second, beta):
    from appeals.eval.routing import fit_routing

    return fit_routing(labels, first, second, np.full(len(labels), VOTES), beta)
