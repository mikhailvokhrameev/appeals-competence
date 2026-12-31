"""Inner selection and outer evaluation of the three nested-plan baselines."""

from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from appeals.config import Settings
from appeals.eval.metrics import binary_metrics, threshold_counts
from appeals.eval.results import _dumps
from appeals.experiments.nested_three_way import evaluate_scenarios, fit_scenarios
from appeals.experiments.nested_plan import prepare
from appeals.experiments.protocol import atomic_bytes
from appeals.models.base import CostLog, Method
from appeals.models.registry import build


@dataclass
class Trial:
    spec: dict
    threshold: float
    fbeta: Fraction
    cost: CostLog


def choose_trial(trials: list[Trial], *, same_token_accounting: bool = False) -> Trial:
    """Break exact ties in declared order after calls and comparable tokens."""
    best = max(trial.fbeta for trial in trials)
    tied = [trial for trial in trials if trial.fbeta == best]
    calls = min(trial.cost.llm_calls for trial in tied)
    tied = [trial for trial in tied if trial.cost.llm_calls == calls]
    if same_token_accounting and calls and all(
        trial.cost.calls_with_prompt_tokens == calls for trial in tied
    ):
        return min(tied, key=lambda trial: trial.cost.tokens_in)
    return tied[0]


def select_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple[float, Fraction]:
    thresholds, kept, tp = threshold_counts(labels, scores)
    positives = int(labels.sum())
    # F0.5 = 5 TP / (4 predicted positives + actual positives).
    values = [Fraction(5 * int(t), 4 * int(n) + positives) for n, t in zip(kept, tp, strict=True)]
    best = max(range(len(values)), key=values.__getitem__)
    return float(thresholds[best]), values[best]


def _scores(model: Method, texts: list[str]) -> np.ndarray:
    scores = model.predict_proba(texts, None)
    if scores.shape != (len(texts),) or not np.all((0 <= scores) & (scores <= 1)):
        raise ValueError(f"{model.name}: expected one valid score per appeal")
    return scores


def inner_scores(spec: dict, train: pd.DataFrame, inner: list[list[str]], settings: Settings) -> tuple[np.ndarray, CostLog]:
    oof = []
    cost = CostLog()
    for ids in inner:
        fit = train.drop(index=ids)
        model = build(spec, settings).fit(fit.text.tolist(), fit.label.to_numpy(), None)
        oof.append(_scores(model, train.loc[ids, "text"].tolist()))
        cost.add(model.cost)
    return np.concatenate(oof), cost


def _trial(spec: dict, train: pd.DataFrame, inner: list[list[str]], settings: Settings) -> Trial:
    scores, cost = inner_scores(spec, train, inner, settings)
    ids = [appeal_id for part in inner for appeal_id in part]
    threshold, fbeta = select_threshold(train.loc[ids, "label"].to_numpy(), scores)
    return Trial(spec, threshold, fbeta, cost), scores


def run_baselines(plan: dict, dev: pd.DataFrame, destination: Path, *, settings: Settings | None = None) -> None:
    """Evaluate the frozen plan, keeping the outer labels out of selection."""
    if settings is None:
        if plan["kind"] != "synthetic_plan":
            raise ValueError("требуются настройки защищённого запуска")
        settings = Settings(data_dir=destination, cache_dir=destination / "cache", fake_backends=True)
    if (plan["kind"] == "synthetic_plan") != settings.fake_backends:
        raise ValueError("режим плана и моделей различается")
    destination.mkdir(mode=0o700)
    dev = dev.assign(id=dev.id.astype(str)).sort_values("id").set_index("id")
    selections = []
    scenarios = plan.get("scenarios", [])
    for fold in plan["folds"]:
        train = dev.drop(index=fold["test"])
        procedures: dict[str, dict] = {}
        for method, specs in plan["baseline_candidates"].items():
            if method == "all_cb":
                procedures[method] = {
                    "spec": specs[0], "threshold": None, "trials": [],
                    "three_outcomes": fit_scenarios(None, None, scenarios, control=True),
                }
                continue
            trials, scores = zip(*[_trial(spec, train, fold["inner"], settings) for spec in specs])
            chosen = choose_trial(list(trials))
            chosen_index = next(i for i, trial in enumerate(trials) if trial is chosen)
            inner_ids = [appeal_id for part in fold["inner"] for appeal_id in part]
            procedures[method] = {
                "spec": chosen.spec,
                "threshold": chosen.threshold,
                "three_outcomes": fit_scenarios(train.loc[inner_ids, "label"], scores[chosen_index], scenarios),
                "trials": [{**asdict(trial), "fbeta": float(trial.fbeta)} for trial in trials],
            }
        selections.append({"repeat": fold["repeat"], "fold": fold["fold"], "procedures": procedures})

    atomic_bytes(destination / "selections.json", _dumps(selections).encode())
    results = []
    for fold, selection in zip(plan["folds"], selections, strict=True):
        train = dev.drop(index=fold["test"])
        test = dev.loc[fold["test"]]
        procedures = {}
        for method, chosen in selection["procedures"].items():
            model = build(chosen["spec"], settings).fit(train.text.tolist(), train.label.to_numpy(), None)
            scores = _scores(model, test.text.tolist())
            threshold = chosen["threshold"]
            decisions = scores >= (1.0 if threshold is None else threshold)
            procedures[method] = {
                "scores": scores.tolist(),
                "three_outcomes": evaluate_scenarios(test.label, scores, chosen["three_outcomes"]),
                "decisions": decisions.astype(int).tolist(),
                "cost": asdict(model.cost),
                "metrics": binary_metrics(test.label.to_numpy(), decisions, .5),
            }
        results.append({"repeat": fold["repeat"], "fold": fold["fold"],
                        "ids": fold["test"], "procedures": procedures})
    atomic_bytes(destination / "outer.json", _dumps(results).encode())


def execute(root: Path, config: Path, out: Path, data: dict) -> None:
    plan, dev = prepare(root, config, out, data)
    run_baselines(plan, dev, out / "baselines")
