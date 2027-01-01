"""Paired OneJev sensitivity and inner selection on the synthetic nested plan."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from appeals.config import Settings
from appeals.eval.metrics import average_precision, best_threshold, binary_metrics
from appeals.experiments.nested_cache import RequestCache, digest, onejev_key
from appeals.experiments.nested_three_way import evaluate_scenarios, fit_scenarios
from appeals.experiments.nested_plan import prepare
from appeals.models.onejev import OneJev, synthetic_onejev


def paired_scores(ids, first, last) -> dict:
    """Compare two complete, ordered series of (appeal ID, semantic CB score)."""
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("expected nonempty unique OneJev IDs")
    scores = []
    for rows in (first, last):
        if [row[0] for row in rows] != ids:
            raise ValueError("missing or reordered OneJev results")
        values = np.asarray([row[1] for row in rows], dtype=float)
        if values.shape != (len(ids),) or not np.all((0 <= values) & (values <= 1)):
            raise ValueError("invalid OneJev scores")
        scores.append(values)
    delta = scores[1] - scores[0]
    return {
        "n": len(ids),
        "mean_delta_cb_last_minus_first": float(np.mean(delta)),
        "mean_absolute_delta": float(np.mean(np.abs(delta))),
        "max_absolute_delta": float(np.max(np.abs(delta))),
    }


def execute(root: Path, config: Path, out: Path, data: dict, *, include_average: bool) -> None:
    if (out / "onejev").exists():
        raise ValueError("укажите новый каталог результата OneJev")
    plan, dev = prepare(root, config, out, data, include_onejev_average=include_average)
    run_onejev(plan, dev, out)


def run_onejev(plan: dict, dev: pd.DataFrame, out: Path, *, local: OneJev | None = None,
                cache_directory: Path | None = None) -> None:
    synthetic = plan["kind"] == "synthetic_plan"
    if synthetic != (local is None):
        raise ValueError("режим плана и OneJev различается")
    destination = out / "onejev"
    include_average = plan["include_onejev_average"]
    dev = dev.assign(id=dev.id.astype(str)).sort_values("id").set_index("id")
    ids = dev.index.tolist()
    settings = Settings(data_dir=out / "_state", cache_dir=out / "_state/cache", fake_backends=True)
    rows_by_variant = {}
    calls = 0
    hits = 0
    with RequestCache(cache_directory or out, digest(plan)) as cache:
        for variant in plan["onejev_definitions"]:
            question, order = variant.split("/")
            model = (
                synthetic_onejev(settings, question_version=question, order=order)
                if local is None else OneJev(
                    port=local.port, timeout=local.timeout, max_chars=local.max_chars, llama_port=local.llama_port,
                    question_version=question, order=order,
                )
            )
            rows = []
            for appeal_id, text in dev.text.items():
                key = onejev_key(variant, text)
                score, hit = cache.fetch(key, lambda: model.predict_proba([text], None).item())
                rows.append((appeal_id, score))
                hits += int(hit)
            rows_by_variant[question, order] = rows
            calls += model.cost.llm_calls
        totals = cache.totals("OneJev")
    if calls + hits != plan["onejev_unique_stub_requests"]:
        raise ValueError("unexpected number of OneJev requests")
    questions = list(dict.fromkeys(question for question, _ in rows_by_variant))
    for question in questions:
        paired_scores(ids, rows_by_variant[question, "cb_first"], rows_by_variant[question, "cb_last"])

    candidates = plan["onejev_candidates"]
    # These fixed prompts have no fitted state. Score each unique request once;
    # determine thresholds and choose candidates strictly on inner validation rows.
    by_variant = {variant: dict(rows) for variant, rows in rows_by_variant.items()}
    scores = []
    for candidate in candidates:
        component_scores = [by_variant[candidate["question"], order] for order in candidate["orders"]]
        scores.append({
            appeal_id: float(np.mean([values[appeal_id] for values in component_scores]))
            for appeal_id in ids
        })
    folds = []
    outer = []
    table_rows = []
    predictions_by_repeat: dict[int, dict[str, bool]] = {}
    for fold in plan["folds"]:
        inner = [appeal_id for part in fold["inner"] for appeal_id in part]
        test = fold["test"]
        y_inner, y_test = dev.loc[inner, "label"], dev.loc[test, "label"]
        results = []
        predictions = []
        for candidate, series in zip(candidates, scores, strict=True):
            inner_scores = np.asarray([series[appeal_id] for appeal_id in inner])
            threshold = best_threshold(y_inner, inner_scores)
            inner_fbeta = binary_metrics(y_inner, inner_scores >= threshold, .5)["fbeta"]
            test_scores = np.asarray([series[appeal_id] for appeal_id in test])
            decisions = test_scores >= threshold
            predictions.append(decisions)
            metrics = binary_metrics(y_test, decisions, .5)
            results.append({
                **candidate, "threshold": threshold, "inner_fbeta": inner_fbeta,
                "outer_fbeta": metrics["fbeta"], "outer_macro_f1": metrics["macro_f1"],
                "outer_ap": average_precision(y_test, test_scores),
                "outer_confusion_counts": metrics["confusion_counts"],
            })
        winner = min(range(len(results)), key=lambda i: (-results[i]["inner_fbeta"], candidates[i]["calls_per_appeal"], i))
        chosen_scores = scores[winner]
        cases = fit_scenarios(y_inner, [chosen_scores[i] for i in inner], plan.get("scenarios", []))
        repeat_predictions = predictions_by_repeat.setdefault(fold["repeat"], {})
        repeat_predictions.update(zip(test, predictions[winner].tolist(), strict=True))
        sensitivity = {}
        fold_key = {"repeat": fold["repeat"], "fold": fold["fold"]}
        decisions = predictions[winner].astype(int).tolist()
        cost = {"llm_calls": len(test) * candidates[winner]["calls_per_appeal"]}
        outer.append({**fold_key, "ids": test, "procedures": {
            "onejev": {
                "decisions": decisions, "cost": cost,
                "three_outcomes": evaluate_scenarios(y_test, [chosen_scores[i] for i in test], cases),
            }
        }})
        for question in questions:
            first = by_variant[question, "cb_first"]
            last = by_variant[question, "cb_last"]
            stats = paired_scores(test, [(i, first[i]) for i in test], [(i, last[i]) for i in test])
            sensitivity[question] = stats
            table_rows.append({**fold_key, "question": question, **stats})
        folds.append({**fold_key, "selected_candidate": winner, "candidates": results,
                      "sensitivity": sensitivity, "three_outcomes": cases})
    repeats = []
    for repeat, predictions_by_id in sorted(predictions_by_repeat.items()):
        metrics = binary_metrics(dev.loc[ids, "label"], [predictions_by_id[i] for i in ids], .5)
        repeats.append({"repeat": repeat, "fbeta": metrics["fbeta"], "confusion_counts": metrics["confusion_counts"]})
    payload = {
        "data": "synthetic" if synthetic else "protected", "backend": "stub" if synthetic else "local", "beta": .5, "split_hash": plan["split_hash"],
        "include_average": include_average, "variant_definitions": plan["onejev_definitions"],
        "candidates": candidates, ("synthetic_requests" if synthetic else "score_requests"): calls + hits, "attempts": calls, "cache_hits": hits,
        "cumulative_cost": totals, "folds": folds,
        "repeats": repeats, "mean_repeat_fbeta": float(np.mean([row["fbeta"] for row in repeats])),
        "tie_break": ["calls_per_appeal", "candidate_order"],
        "comparable_input_tokens": None,
    }
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    with TemporaryDirectory(dir=out) as staging:
        staged = Path(staging)
        with (staged / "onejev-sensitivity.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table_rows[0]))
            writer.writeheader()
            writer.writerows(table_rows)
        (staged / "onejev-nested.json").write_text(encoded, encoding="utf-8")
        (staged / "outer.json").write_text(json.dumps(outer), encoding="utf-8")
        staged.rename(destination)
