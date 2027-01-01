"""Binary comparison of selected outer decisions on a frozen nested plan."""
import json
from collections import Counter
from pathlib import Path
from fractions import Fraction
from itertools import combinations
from statistics import mean

import numpy as np

import pandas as pd

from appeals.eval.metrics import binary_metrics


def _rate(numerator: int, denominator: int) -> float | str:
    return numerator / denominator if denominator else "—"


def compare(plan: dict, dev: pd.DataFrame, results: list[dict]) -> dict:
    labels = dev.set_index(dev.id.astype(str)).label
    if labels.empty or not labels.index.is_unique or not labels.isin([0, 1]).all():
        raise ValueError("invalid binary labels")
    expected = {(f["repeat"], f["fold"]): set(f["test"]) for f in plan["folds"]}
    rows = []
    decisions_by_method: dict[str, list[list[int]]] = {}
    costs: dict[str, list[dict]] = {}
    for method in plan.get("procedure_order", plan["procedures"]):
        decisions_by_method[method] = []
        costs[method] = []
        repeats: list[dict] = []
        for repeat in range(3):
            predictions = {}
            counts: Counter[str] = Counter()
            reasons: Counter[str] = Counter()
            failures: Counter[str] = Counter()
            refusals = 0
            for result in results:
                if result["repeat"] != repeat or method not in result["procedures"]:
                    continue
                outcome = result["procedures"][method]
                costs[method].append(outcome.get("standalone_cost", outcome.get("cost", {})))
                failures.update(outcome.get("vote_failures", {}))
                for stage in ("first", "second"):
                    failures.update(outcome.get(stage, {}).get("vote_failures", {}))
                ids = result["ids"]
                decisions = outcome["decisions"]
                if len(ids) != len(decisions):
                    reasons["length_mismatch"] += 1
                for key, decision in zip(ids, decisions):
                    counts[key] += 1
                    if key not in expected.get((repeat, result["fold"]), set()):
                        reasons["wrong_fold"] += 1
                    if decision is None:
                        refusals += 1
                        reason = outcome.get("status")
                        if reason != "no_complete_inner_variant":
                            reason = "missing_score"
                        reasons[reason] += 1
                    elif decision not in (0, 1):
                        reasons["invalid_decision"] += 1
                    predictions[key] = decision
            missing = len(set(labels.index) - counts.keys())
            duplicates = sum(n - 1 for n in counts.values())
            summary: dict = dict(repeat=repeat, missing=missing, duplicates=duplicates,
                                 refusals=refusals, vote_failures=dict(failures),
                                 reasons=dict(reasons), fbeta=None)
            if not (missing or duplicates or reasons):
                ordered = [predictions[key] for key in labels.index]
                decisions_by_method[method].append(ordered)
                metrics = binary_metrics(labels, ordered)
                confusion = metrics["confusion_counts"]
                tp, fp, tn, fn = (confusion[k] for k in ("tp", "fp", "tn", "fn"))
                summary.update(fbeta=metrics["fbeta"], confusion_counts=confusion,
                               tn_rate=_rate(tn, tn + fp), fn_rate=_rate(fn, tp + fn))
            repeats.append(summary)
        values: list[float] = [r["fbeta"] for r in repeats if r["fbeta"] is not None]
        rows.append(dict(method=method, repeats=repeats,
                         mean_repeat_fbeta=mean(values) if len(values) == 3 else None))
    complete = all(row["mean_repeat_fbeta"] is not None for row in rows)
    report = dict(status="complete" if complete else "incomplete", rows=rows,
                  pairs=[], selection=None)
    if complete and "statistics" in plan:
        report.update(compare_pairs(plan, labels, decisions_by_method, costs))
    return report


def collect(plan: dict, dev: pd.DataFrame, out: Path) -> dict:
    """Read only the selected decisions produced in this synthetic run."""
    results = []
    for stage in ("baselines", "llm", "routing", "onejev"):
        path = out / stage / "outer.json"
        if path.exists():
            results.extend(json.loads(path.read_text(encoding="utf-8")))
    report = compare(plan, dev, results)
    if "scenarios" in plan:
        from appeals.experiments.nested_three_way import summarize_folds

        report["three_outcomes"] = summarize_folds(plan, results)
    return report


def standalone_cost(entries: list[dict]) -> dict:
    if any(entry.get("llm_calls") is None for entry in entries):
        return dict(llm_calls=None, tokens_in=None)
    calls = sum(entry["llm_calls"] for entry in entries)
    complete = all(not entry["llm_calls"] or (
        entry.get("calls_with_prompt_tokens") == entry["llm_calls"]
        and entry.get("tokens_in") is not None
    ) for entry in entries)
    tokens = sum(entry.get("tokens_in") or 0 for entry in entries) if complete else None
    return dict(llm_calls=calls, tokens_in=tokens)


def repeat_scores(counts: np.ndarray) -> list[Fraction]:
    return [Fraction(int(5 * tp), int(5 * tp + 4 * fp + fn) or 1) for tp, fp, fn in counts]


def mean_scores(counts: np.ndarray) -> list[Fraction]:
    return [mean(repeat_scores(repeats)) for repeats in counts]


def compare_pairs(plan: dict, labels: pd.Series, predictions: dict, costs: dict) -> dict:
    methods = list(predictions)
    bootstrap = plan["statistics"]["bootstrap"]
    groups = [plan["groups"][key] for key in labels.index]
    codes, unique = pd.factorize(np.asarray(groups))
    if (codes < 0).any():
        raise ValueError("missing group")
    y = labels.to_numpy()
    predicted = np.asarray(list(predictions.values()))
    events = np.stack([predicted * y, predicted * (1 - y), (1 - predicted) * y], axis=-1)
    counts = np.zeros((len(unique), len(methods), 3, 3), dtype=np.int64)
    np.add.at(counts, codes, events.transpose(2, 0, 1, 3))

    # One multiplicity per group, shared across every method and repeat.
    rng = np.random.default_rng(bootstrap["seed"])
    weights = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)),
                              size=bootstrap["draws"])
    sampled = (weights @ counts.reshape(len(unique), -1)).reshape(-1, len(methods), 3, 3)
    # Keep exact means through subtraction, including at the zero interval boundary.
    scores = np.asarray([mean_scores(draw) for draw in sampled], dtype=object)
    means = mean_scores(counts.sum(axis=0))
    pairs = []
    for i, j in combinations(range(len(methods)), 2):
        differences = [a - b for a, b in zip(repeat_scores(counts[:, i].sum(axis=0)),
                                            repeat_scores(counts[:, j].sum(axis=0)), strict=True)]
        low, high = np.quantile((scores[:, i] - scores[:, j]).astype(float), [.025, .975]).tolist()
        changed = min(differences) < 0 < max(differences)
        includes_zero = low <= 0 <= high
        pairs.append(dict(left=methods[i], right=methods[j], difference=float(means[i] - means[j]),
                          repeat_differences=list(map(float, differences)), interval=[low, high],
                          sign_change=changed, includes_zero=includes_zero,
                          unstable=changed and includes_zero))
    totals = {method: standalone_cost(costs[method]) for method in methods}
    return dict(pairs=pairs, standalone_costs=totals, bootstrap=bootstrap,
                inference=dict(family="all_pairs", correction="none_descriptive_only",
                               mcnemar="dependent_groups_and_repeats", superiority=False),
                selection=select(methods, means, pairs, totals))


def select(methods: list[str], means: list[Fraction], pairs: list[dict], costs: dict) -> dict:
    leaders = [m for m, score in zip(methods, means, strict=True) if score == max(means)]
    eligible = set(leaders)
    for pair in pairs:
        if pair["unstable"] and {pair["left"], pair["right"]}.intersection(leaders):
            eligible.update([pair["left"], pair["right"]])
    candidates = [m for m in methods if m in eligible]
    result = dict(leaders=leaders, candidates=candidates, method=None, reason="missing_calls")
    if len(candidates) == 1:
        return dict(result, method=leaders[0], reason="maximum_mean")
    if any(costs[m]["llm_calls"] is None for m in candidates):
        return result
    calls = min(costs[m]["llm_calls"] for m in candidates)
    tied = [m for m in candidates if costs[m]["llm_calls"] == calls]
    reason = "llm_calls"
    if len(tied) > 1 and all(costs[m]["tokens_in"] is not None for m in tied):
        tokens = min(costs[m]["tokens_in"] for m in tied)
        tied = [m for m in tied if costs[m]["tokens_in"] == tokens]
        reason = "tokens_in"
    if len(tied) > 1:
        tied_leaders = [m for m in tied if m in leaders]
        if len(tied_leaders) == 1:
            return dict(result, method=tied_leaders[0], reason="leader_on_equal_cost")
        tied = tied_leaders or tied
        reason = "profile_order"
    return dict(result, method=tied[0], reason=reason)
