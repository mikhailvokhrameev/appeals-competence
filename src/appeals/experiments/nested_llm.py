"""Synthetic nested selection of standalone LLM procedures."""

from contextlib import nullcontext
from collections import Counter
from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from appeals.config import Settings
from appeals.eval.metrics import binary_metrics
from appeals.eval.results import _dumps
from appeals.experiments.budget import request_context
from appeals.experiments.nested_baselines import Trial, choose_trial, select_threshold
from appeals.experiments.nested_cache import CachedVotes, RequestCache, digest
from appeals.experiments.nested_three_way import evaluate_scenarios, fit_scenarios
from appeals.experiments.nested_plan import prepare
from appeals.experiments.nested_transport import NestedLLMClient
from appeals.models.base import CostLog
from appeals.models.llm.prompting import LLMPrompt
from appeals.models.registry import build


@dataclass
class Predictions:
    scores: list[float] = field(default_factory=list)
    cost: CostLog = field(default_factory=CostLog)
    vote_failures: Counter[str] = field(default_factory=Counter)
    per_record: list[CostLog] = field(default_factory=list)

    def evaluate(self, spec: dict, fit: pd.DataFrame, texts: list[str], settings: Settings,
                 cache: RequestCache | None = None) -> None:
        model = build(spec, settings)
        if not isinstance(model, LLMPrompt):
            raise ValueError("expected a standalone LLM prompt")
        if cache is not None:
            if not settings.fake_backends:
                raise ValueError("синтетический кэш несовместим с рабочим API")
            model.client = CachedVotes(cache)
        if not settings.fake_backends and not isinstance(model.client, NestedLLMClient):
            raise ValueError("требуется рабочий клиент защищённого запуска")
        model.fit(fit.text.tolist(), fit.label.to_numpy(), fit.reset_index()[["id"]])
        for text in texts:
            model.cost = CostLog()
            self.scores.append(model.score(text))
            self.per_record.append(model.cost)
            self.cost.add(model.cost)
        self.vote_failures.update(model.vote_failures)

    def diagnostics(self) -> dict:
        scored = int(np.isfinite(self.scores).sum())
        return {
            "cost": asdict(self.cost), "vote_failures": dict(self.vote_failures),
            "n_scored": scored, "n_missing": len(self.scores) - scored,
            "coverage": scored / len(self.scores),
        }


def _select(specs: dict, variants: list[str], train: pd.DataFrame, parts: list[list[str]], settings: Settings,
            cache: RequestCache | None = None, *, scenarios=()) -> dict:
    trials = []
    eligible = {}
    inner_scores = {}
    ids = [appeal_id for part in parts for appeal_id in part]
    labels = train.loc[ids, "label"].to_numpy()
    for variant in variants:
        spec = specs[variant]
        predictions = Predictions()
        for part in parts:
            predictions.evaluate(spec, train.drop(index=part), train.loc[part, "text"].tolist(), settings, cache)
        inner_scores[variant] = predictions.scores
        diagnostics = predictions.diagnostics()
        threshold = fbeta = None
        if not diagnostics["n_missing"]:
            threshold, fbeta = select_threshold(labels, np.asarray(predictions.scores))
            eligible[variant] = Trial(spec, threshold, fbeta, predictions.cost)
        trials.append({
            "variant": variant, "spec": spec, "threshold": threshold,
            "fbeta": None if fbeta is None else float(fbeta), **diagnostics,
        })

    winner = choose_trial(list(eligible.values()), same_token_accounting=not settings.fake_backends) if eligible else None
    selected = next((name for name, trial in eligible.items() if trial is winner), None)
    pairs = []
    for left, right in combinations(variants, 2):
        lhs, rhs = specs[left], specs[right]
        changed = [key for key in ("prompt", "example_selection") if lhs.get(key) != rhs.get(key)]
        if len(changed) != 1:
            continue
        pairs.append({
            "left": left, "right": right, "factor": changed[0],
            "right_minus_left": float(eligible[right].fbeta - eligible[left].fbeta)
            if left in eligible and right in eligible else None,
        })
    return {
        "three_outcomes": fit_scenarios(labels, inner_scores.get(selected), scenarios),
        "variant": selected, "spec": winner.spec if winner else None,
        "threshold": winner.threshold if winner else None,
        "trials": trials, "paired_fbeta_deltas": pairs,
    }


def _outer(chosen: dict, train: pd.DataFrame, test: pd.DataFrame, settings: Settings,
            cache: RequestCache | None = None) -> dict:
    predictions = Predictions()
    if chosen["spec"] is None:
        predictions.scores = [float("nan")] * len(test)
    else:
        predictions.evaluate(chosen["spec"], train, test.text.tolist(), settings, cache)
    scores = [score if np.isfinite(score) else None for score in predictions.scores]
    diagnostics = predictions.diagnostics()
    threshold = chosen["threshold"]
    decisions = [None if score is None else int(score >= threshold) for score in scores]
    complete = not diagnostics["n_missing"]
    status = "complete" if complete else "incomplete"
    if threshold is None:
        status = "no_complete_inner_variant"
    return {
        "three_outcomes": evaluate_scenarios(test.label, scores, chosen["three_outcomes"]),
        "status": status, "scores": scores, "decisions": decisions,
        "metrics": binary_metrics(test.label.to_numpy(), decisions, .5) if complete else None,
        **diagnostics,
    }


def run_llm(plan: dict, dev: pd.DataFrame, destination: Path, cache: RequestCache | None = None,
                *, settings: Settings | None = None) -> None:
    """Write synthetic inner comparisons and one outer result per procedure."""
    if destination.exists():
        raise ValueError("требуется новый каталог результата")
    if settings is None:
        if plan["kind"] != "synthetic_plan":
            raise ValueError("требуются настройки защищённого запуска")
        settings = Settings(data_dir=destination, cache_dir=destination / "cache", fake_backends=True)
    if (plan["kind"] == "synthetic_plan") != settings.fake_backends:
        raise ValueError("режим плана и моделей различается")
    dev = dev.assign(id=dev.id.astype(str)).sort_values("id").set_index("id")
    selections = []
    results = []
    specs_by_method = plan["llm_candidates"]

    # Synthetic budget uses a word count and cannot admit a real transport.
    context = request_context(
        max_input_tokens=8192, context_window=8192 + 64, stage="nested-llm-smoke",
        count_tokens=lambda messages: sum(len(m["content"].split()) for m in messages),
    ) if settings.fake_backends else nullcontext()
    with context:
        for fold in plan["folds"]:
            train = dev.drop(index=fold["test"])
            test = dev.loc[fold["test"]]
            selected = {
                method: _select(specs, plan["procedures"][method], train, fold["inner"], settings, cache,
                                scenarios=plan.get("scenarios", []))
                for method, specs in specs_by_method.items()
            }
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
        run_llm(plan, dev, out / "llm", cache)
