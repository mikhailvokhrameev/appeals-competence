"""Synthetic nested selection of standalone LLM procedures."""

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
from appeals.experiments.nested_plan import prepare
from appeals.models.base import CostLog
from appeals.models.llm.prompting import LLMPrompt
from appeals.models.registry import build


@dataclass
class Predictions:
    scores: list[float] = field(default_factory=list)
    cost: CostLog = field(default_factory=CostLog)
    vote_failures: Counter[str] = field(default_factory=Counter)

    def evaluate(self, spec: dict, fit: pd.DataFrame, texts: list[str], settings: Settings) -> None:
        model = build(spec, settings)
        if not isinstance(model, LLMPrompt):
            raise ValueError("expected a standalone LLM prompt")
        model.fit(fit.text.tolist(), fit.label.to_numpy(), fit.reset_index()[["id"]])
        self.scores.extend(model.predict_proba(texts, None).tolist())
        self.cost.add(model.cost)
        self.vote_failures.update(model.vote_failures)

    def diagnostics(self) -> dict:
        scored = int(np.isfinite(self.scores).sum())
        return {
            "cost": asdict(self.cost), "vote_failures": dict(self.vote_failures),
            "n_scored": scored, "n_missing": len(self.scores) - scored,
            "coverage": scored / len(self.scores),
        }


def _select(specs: dict, variants: list[str], train: pd.DataFrame, parts: list[list[str]], settings: Settings) -> dict:
    trials = []
    eligible = {}
    ids = [appeal_id for part in parts for appeal_id in part]
    labels = train.loc[ids, "label"].to_numpy()
    for variant in variants:
        spec = specs[variant]
        predictions = Predictions()
        for part in parts:
            predictions.evaluate(spec, train.drop(index=part), train.loc[part, "text"].tolist(), settings)
        diagnostics = predictions.diagnostics()
        threshold = fbeta = None
        if not diagnostics["n_missing"]:
            threshold, fbeta = select_threshold(labels, np.asarray(predictions.scores))
            eligible[variant] = Trial(spec, threshold, fbeta, predictions.cost)
        trials.append({
            "variant": variant, "spec": spec, "threshold": threshold,
            "fbeta": None if fbeta is None else float(fbeta), **diagnostics,
        })

    # The fake client charges only user-message tokens, so token counts cannot break ties.
    winner = choose_trial(list(eligible.values())) if eligible else None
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
        "variant": selected, "spec": winner.spec if winner else None,
        "threshold": winner.threshold if winner else None,
        "trials": trials, "paired_fbeta_deltas": pairs,
    }


def _outer(chosen: dict, train: pd.DataFrame, test: pd.DataFrame, settings: Settings) -> dict:
    predictions = Predictions()
    if chosen["spec"] is None:
        predictions.scores = [float("nan")] * len(test)
    else:
        predictions.evaluate(chosen["spec"], train, test.text.tolist(), settings)
    scores = [score if np.isfinite(score) else None for score in predictions.scores]
    diagnostics = predictions.diagnostics()
    threshold = chosen["threshold"]
    decisions = [None if score is None else int(score >= threshold) for score in scores]
    complete = not diagnostics["n_missing"]
    status = "complete" if complete else "incomplete"
    if threshold is None:
        status = "no_complete_inner_variant"
    return {
        "status": status, "scores": scores, "decisions": decisions,
        "metrics": binary_metrics(test.label.to_numpy(), decisions, .5) if complete else None,
        **diagnostics,
    }


def run_llm(plan: dict, dev: pd.DataFrame, destination: Path) -> None:
    """Write synthetic inner comparisons and one outer result per procedure."""
    if plan["kind"] != "synthetic_plan":
        raise ValueError("expected a synthetic plan")
    if destination.exists():
        raise ValueError("укажите новый каталог результата LLM")
    settings = Settings(data_dir=destination, cache_dir=destination / "cache", fake_backends=True)
    dev = dev.assign(id=dev.id.astype(str)).sort_values("id").set_index("id")
    selections = []
    results = []
    specs_by_method = plan["llm_candidates"]

    # Synthetic budget uses a word count and cannot admit a real transport.
    with request_context(max_input_tokens=8192, context_window=8192 + 64, stage="nested-llm-smoke",
                         count_tokens=lambda messages: sum(len(m["content"].split()) for m in messages)):
        for fold in plan["folds"]:
            train = dev.drop(index=fold["test"])
            test = dev.loc[fold["test"]]
            selected = {
                method: _select(specs, plan["procedures"][method], train, fold["inner"], settings)
                for method, specs in specs_by_method.items()
            }
            key = {"repeat": fold["repeat"], "fold": fold["fold"]}
            selections.append({**key, "procedures": selected})
            results.append({
                **key, "ids": fold["test"],
                "procedures": {
                    method: _outer(chosen, train, test, settings) for method, chosen in selected.items()
                },
            })

    with TemporaryDirectory(dir=destination.parent) as staging:
        staged = Path(staging)
        (staged / "selections.json").write_text(_dumps(selections), encoding="utf-8")
        (staged / "outer.json").write_text(_dumps(results), encoding="utf-8")
        staged.rename(destination)


def execute(root: Path, config: Path, out: Path, data: dict) -> None:
    plan, dev = prepare(root, config, out, data)
    run_llm(plan, dev, out / "llm")
