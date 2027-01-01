"""Component dependencies and frozen decisions for the grouped profile."""

import numpy as np

from appeals.eval.routing import RoutingPolicy, apply_routing
from appeals.experiments.protocol import digest
from appeals.models.llm.client import MAX_OUTPUT_TOKENS, VOTES

BASE_METHODS = ("all_cb", "tfidf_lr", "encoder_lr")
COMPONENTS = (("llm_zero", "classify_v1", 0), ("llm_few", "classify_v1", 4),
              ("llm_verify", "verify_v1", 0))
ROUTES = {"cascade": ["llm_zero", "llm_verify"], "hybrid": ["encoder_lr", "llm_few"]}


def comparison_plan(methods, protocol):
    """The roster, routes and declared statistics sealed before holdout."""
    return {"methods": sorted(methods), "routes": ROUTES,
            "statistics": protocol["statistics"], "controls": protocol["comparison_controls"]}


def valid_base_checkpoint(saved, state, binding):
    """Check that the checkpoint was published for this reserved scoring request."""
    return (state.get("base_request") == binding
            and state.get("base_checkpoint_hash") == digest(saved)
            and saved.get("binding") == binding
            and saved.get("protocol_hash") == state["protocol_hash"]
            and saved.get("methods_hash") == digest(saved["methods"])
            and set(saved["methods"]) == set(BASE_METHODS))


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


def fit_three_outcome_scenarios(labels, matrix, scenarios):
    """Fit and serialize the same scenario policies for both grouped executors."""
    from appeals.experiments.exp3 import fit_three_way

    fitted = []
    for scenario in scenarios:
        policy = fit_three_way(labels, matrix, **scenario).to_dict()
        policy["boundaries"] = [[value if np.isfinite(value) else str(value) for value in pair]
                                for pair in policy["boundaries"]]
        fitted.append(policy)
    return fitted


def standalone_calls(name, records, routed=0):
    """Logical votes for independent use of the frozen binary or three-way route."""
    first, *second = ROUTES.get(name, [name])
    calls = records if first not in BASE_METHODS else 0
    if second and second[0] not in BASE_METHODS:
        calls += routed
    return VOTES * calls
