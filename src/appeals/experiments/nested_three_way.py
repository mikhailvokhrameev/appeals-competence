"""Fit policies on inner predictions and report frozen three-outcome evaluations."""

import numpy as np

from appeals.experiments.exp3 import ThreeWayPolicy, apply_three_way, branch_quality, fit_three_way


def fit_scenarios(labels, scores, scenarios, *, control=False):
    cases = []
    for scenario in scenarios:
        policy = None
        if scores is not None:
            policy = fit_three_way(
                labels, scores, x=scenario["min_keep_precision"],
                y_max=scenario["max_cb_among_cut"], basis="nested inner predictions",
                strict=True,
            )
        status = "infeasible"
        if control:
            status = "control"
        elif scores is None:
            status = "no_selected_variant"
        elif policy is not None:
            status = "fitted"
        raw = policy.to_dict() if policy else None
        if raw is not None:
            raw["boundaries"] = [
                [value if np.isfinite(value) else str(value) for value in pair]
                for pair in policy.boundaries
            ]
        cases.append({"scenario": scenario, "status": status, "policy": raw})
    return cases


def _metrics(labels, decisions):
    def share(numerator, denominator):
        return numerator / denominator if denominator else "—"

    quality = branch_quality(labels, decisions)
    counts = {name: int(np.count_nonzero(decisions == name)) for name in ("keep", "cut", "review")}
    cut = decisions == "cut"
    cb = labels == 1
    cut_cb = int(np.count_nonzero(cut & cb))
    n_cb = int(np.count_nonzero(cb))
    return {
        "counts": counts,
        "manual_share": share(counts["review"], len(labels)),
        "automatic_coverage": share(counts["keep"] + counts["cut"], len(labels)),
        **{name: "—" if value is None else value for name, value in quality.items()},
        "cut_share_cb": share(cut_cb, n_cb),
        "cut_share_not_cb": share(counts["cut"] - cut_cb, len(labels) - n_cb),
        "missed_cb": cut_cb,
    }


def evaluate_scenarios(labels, scores, cases):
    labels = np.asarray(labels)
    results = []
    for case in cases:
        status = case["status"]
        if status == "infeasible":
            results.append(case)
            continue
        if status == "control":
            decisions = np.full(len(labels), "keep")
        elif status == "no_selected_variant":
            decisions = np.full(len(labels), "review")
        else:
            raw = case["policy"]
            boundaries = tuple(tuple(map(float, pair)) for pair in raw["boundaries"])
            decisions = apply_three_way(scores, ThreeWayPolicy(**{**raw, "boundaries": boundaries}))

        metrics = _metrics(labels, decisions)
        if status == "fitted" and len(boundaries) == 2:
            first = np.asarray(scores, dtype=float)[:, 0]
            low, high = boundaries[0]
            metrics["second_calls"] = int(np.count_nonzero((first >= low) & (first < high)))
        scenario = case["scenario"]
        keep, cut = metrics["precision_keep"], metrics["cb_share_cut"]
        violations = []
        if keep == "—" or keep < scenario["min_keep_precision"]:
            violations.append("min_keep_precision")
        if cut == "—" or cut > scenario["max_cb_among_cut"]:
            violations.append("max_cb_among_cut")
        results.append({**case, **metrics, "violations": violations})
    return results


def summarize_folds(plan, results):
    """Align the nine procedures under each common scenario."""
    by_method = {method: [] for method in plan["procedure_order"]}
    for row in results:
        for method, result in row["procedures"].items():
            by_method[method].append((row, result.get("three_outcomes", [])))

    summaries = []
    for index, scenario in enumerate(plan["scenarios"]):
        procedures = {}
        for method, rows in by_method.items():
            folds = [
                {"repeat": row["repeat"], "fold": row["fold"], "n": len(row["ids"]), **cases[index]}
                for row, cases in rows
                if len(cases) > index and cases[index]["scenario"] == scenario
            ]
            procedures[method] = {
                "complete": len(folds) == len(plan["folds"]),
                "folds": sorted(folds, key=lambda row: (row["repeat"], row["fold"])),
            }
        summaries.append({"scenario": scenario, "procedures": procedures})
    return summaries
