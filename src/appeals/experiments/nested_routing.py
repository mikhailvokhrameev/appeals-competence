"""Joint selection on pooled inner predictions, with full outer stage controls."""

from contextlib import nullcontext
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from appeals.config import Settings
from appeals.eval.metrics import binary_metrics
from appeals.eval.results import _dumps
from appeals.eval.routing import RoutingPolicy, apply_routing, fit_routing
from appeals.experiments.budget import request_context
from appeals.experiments.nested_baselines import Trial, choose_trial, inner_scores, select_threshold
from appeals.experiments.nested_llm import Predictions
from appeals.experiments.nested_cache import RequestCache, digest
from appeals.experiments.nested_three_way import evaluate_scenarios, fit_scenarios
from appeals.experiments.nested_plan import prepare
from appeals.models.base import CostLog
from appeals.models.registry import build


def select_pair(labels: np.ndarray, pairs: dict, *, costs: dict | None = None) -> dict:
    trials = []
    eligible = {}
    comparable = costs is not None and all(
        item.calls_with_prompt_tokens == item.llm_calls
        for first_cost, rows in costs.values() for item in (first_cost, *rows)
    )
    for variant, (first, second) in pairs.items():
        first, second = np.asarray(first), np.asarray(second)
        trial = {"variant": variant, "policy": None, "fbeta": None}
        trials.append(trial)
        if not (np.isfinite(first).all() and np.isfinite(second).all()):
            continue
        first_cost, rows = costs[variant] if costs is not None else (CostLog(), None)
        second_cost = np.ones(len(labels)) if rows is None else np.asarray([
            (row.llm_calls, row.tokens_in if comparable else 0) for row in rows
        ])
        policy = fit_routing(labels, first, second, second_cost, .5)
        decisions = apply_routing(first, second, policy)
        routed = (first >= policy.low) & (first < policy.high)
        calls = int(routed.sum())
        cost = CostLog(llm_calls=calls) if rows is None else CostLog()
        if rows is not None:
            cost.add(first_cost)
            for use_second, row in zip(routed, rows, strict=True):
                if use_second:
                    cost.add(row)
        tp = int(labels @ decisions)
        quality = Fraction(5 * tp, 4 * int(decisions.sum()) + int(labels.sum()))
        trial.update(
            policy={key: value if np.isfinite(value) else str(value)
                    for key, value in asdict(policy).items()},
            fbeta=float(quality), second_calls=calls,
            first_threshold=select_threshold(labels, first)[0],
            second_threshold=select_threshold(labels, second)[0],
        )
        eligible[variant] = Trial(trial, .5, quality, cost)
    selected = choose_trial(list(eligible.values()), same_token_accounting=comparable).spec if eligible else {
        "variant": None, "policy": None, "fbeta": None,
    }
    return {**selected, "trials": trials}


def _result(labels, decisions):
    complete = np.isfinite(decisions).all()
    return {
        "decisions": [int(d) if np.isfinite(d) else None for d in decisions],
        "metrics": binary_metrics(labels, decisions) if complete else None,
        "status": "complete" if complete else "incomplete",
        "coverage": float(np.isfinite(decisions).mean()),
    }


def evaluate_pair(chosen: dict, labels: np.ndarray, first, second) -> dict:
    first, second = np.asarray(first), np.asarray(second)
    policy = RoutingPolicy(**{key: float(value) for key, value in chosen["policy"].items()})
    routed = (first >= policy.low) & (first < policy.high)
    valid = np.isfinite(first) & (~routed | np.isfinite(second))
    decisions = np.full(len(labels), np.nan)
    decisions[valid] = apply_routing(first[valid], second[valid], policy)
    controls = {}
    for name, scores in (("first", first), ("second", second)):
        threshold = chosen[name + "_threshold"]
        control = np.where(np.isfinite(scores), scores >= threshold, np.nan)
        controls[name] = {"scores": scores.tolist(), **_result(labels, control)}
    baseline = first >= chosen["first_threshold"]
    comparable = valid & routed
    return {
        **_result(labels, decisions), **controls, "routed": routed.tolist(),
        "second_calls": int(routed.sum()), "call_share": float(routed.mean()),
        "corrected": int((comparable & (baseline != labels) & (decisions == labels)).sum()),
        "spoiled": int((comparable & (baseline == labels) & (decisions != labels)).sum()),
    }


def _predict(spec, train, parts, settings, cache):
    predictions = Predictions()
    for part in parts:
        predictions.evaluate(spec, train.drop(index=part), train.loc[part, "text"].tolist(), settings, cache)
    return predictions


def _select(plan, train, parts, settings, cache):
    ids = [row for part in parts for row in part]
    labels = train.loc[ids, "label"].to_numpy()
    stages = {}
    for method in ("llm_zero", "llm_verify", "llm_few"):
        for name, spec in plan["llm_candidates"][method].items():
            stages[method, name] = (spec, _predict(spec, train, parts, settings, cache))

    encoders = []
    encoder_predictions = {}
    for spec in plan["baseline_candidates"]["encoder_lr"]:
        scores, cost = inner_scores(spec, train, parts, settings)
        threshold, quality = select_threshold(labels, scores)
        encoders.append(Trial(spec, threshold, quality, cost))
        encoder_predictions[spec["class_weight"], spec["C"]] = Predictions(scores.tolist(), cost)
    selected = choose_trial(encoders)
    encoder = (selected.spec, encoder_predictions[selected.spec["class_weight"], selected.spec["C"]])

    procedures = {}
    for method in ("cascade", "hybrid"):
        pairs = {}
        components = {}
        costs = {}
        for variant in plan["procedures"][method]:
            if method == "cascade":
                left, right = variant.split("_")
                first, second = stages["llm_zero", left], stages["llm_verify", right]
            else:
                first, second = encoder, stages["llm_few", variant]
            pairs[variant] = (first[1].scores, second[1].scores)
            costs[variant] = (first[1].cost, second[1].per_record)
            components[variant] = {
                name: {"spec": spec, **predictions.diagnostics()}
                for name, (spec, predictions) in zip(("first", "second"), (first, second), strict=True)
            }
        chosen = select_pair(labels, pairs, costs=None if settings.fake_backends else costs)
        for trial in chosen["trials"]:
            trial.update(components[trial["variant"]])
        if method == "hybrid":
            chosen["encoder_trials"] = [{**asdict(trial), "fbeta": float(trial.fbeta)} for trial in encoders]
        if chosen["variant"] is not None:
            chosen.update(components[chosen["variant"]])
        selected_pair = pairs.get(chosen["variant"])
        chosen["three_outcomes"] = fit_scenarios(
            labels, None if selected_pair is None else np.column_stack(selected_pair), plan.get("scenarios", []),
        )
        procedures[method] = chosen
    return procedures


def _outer(chosen, train, test, settings, cache):
    cases = chosen["three_outcomes"]
    if chosen["variant"] is None:
        return {
            "status": "no_complete_inner_variant", "decisions": [None] * len(test), "metrics": None,
            "three_outcomes": evaluate_scenarios(test.label, None, cases),
        }
    predictions = {}
    for name in ("first", "second"):
        spec = chosen[name]["spec"]
        stage = Predictions()
        if spec["method"] == "encoder_lr":
            model = build(spec, settings).fit(train.text.tolist(), train.label.to_numpy(), None)
            stage.scores = model.predict_proba(test.text.tolist(), None).tolist()
            stage.cost = model.cost
        else:
            stage.evaluate(spec, train, test.text.tolist(), settings, cache)
        predictions[name] = stage
    scores = np.column_stack([predictions[name].scores for name in ("first", "second")])
    three_outcomes = evaluate_scenarios(test.label, scores, cases)
    result = evaluate_pair(chosen, test.label.to_numpy(), predictions["first"].scores,
                           predictions["second"].scores)
    for name, stage in predictions.items():
        result[name].update(stage.diagnostics())
    standalone = CostLog()
    standalone.add(predictions["first"].cost)
    for routed, cost in zip(result["routed"], predictions["second"].per_record, strict=True):
        if routed:
            standalone.add(cost)
    result["standalone_cost"] = {
        "llm_calls": standalone.llm_calls, "tokens_in": standalone.tokens_in,
        "tokens_out": standalone.tokens_out, "seconds": standalone.seconds + standalone.historical_seconds,
        "calls_with_prompt_tokens": standalone.calls_with_prompt_tokens,
        "calls_with_completion_tokens": standalone.calls_with_completion_tokens,
    }
    return {**result, "three_outcomes": three_outcomes}


def run_routing(plan: dict, dev: pd.DataFrame, destination: Path, cache: RequestCache | None = None,
                *, settings: Settings | None = None) -> None:
    if destination.exists():
        raise ValueError("требуется новый каталог результата")
    if settings is None:
        if plan["kind"] != "synthetic_plan":
            raise ValueError("требуются настройки защищённого запуска")
        settings = Settings(data_dir=destination, cache_dir=destination / "cache", fake_backends=True)
    if (plan["kind"] == "synthetic_plan") != settings.fake_backends:
        raise ValueError("режим плана и моделей различается")
    dev = dev.assign(id=dev.id.astype(str)).sort_values("id").set_index("id")
    selections, results = [], []
    context = request_context(
        max_input_tokens=8192, context_window=8192 + 64, stage="nested-routing-smoke",
        count_tokens=lambda messages: sum(len(m["content"].split()) for m in messages),
    ) if settings.fake_backends else nullcontext()
    with context:
        for fold in plan["folds"]:
            train = dev.drop(index=fold["test"])
            test = dev.loc[fold["test"]]
            selected = _select(plan, train, fold["inner"], settings, cache)
            key = {"repeat": fold["repeat"], "fold": fold["fold"]}
            selections.append({**key, "procedures": selected})
            results.append({
                **key, "ids": fold["test"],
                "procedures": {
                    method: _outer(chosen, train, test, settings, cache) for method, chosen in selected.items()
                },
            })
    with TemporaryDirectory(dir=destination.parent) as staging:
        staged = Path(staging)
        (staged / "selections.json").write_text(_dumps(selections), encoding="utf-8")
        (staged / "outer.json").write_text(_dumps(results), encoding="utf-8")
        staged.rename(destination)


def execute(root: Path, config: Path, out: Path, data: dict) -> None:
    plan, dev = prepare(root, config, out, data)
    with RequestCache(out, digest(plan)) as cache:
        run_routing(plan, dev, out / "routing", cache)
