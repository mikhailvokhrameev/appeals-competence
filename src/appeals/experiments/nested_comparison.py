"""Binary comparison of selected outer decisions on a frozen nested plan."""
import json
from collections import Counter
from pathlib import Path
from statistics import mean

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
    for method in plan["procedures"]:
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
                metrics = binary_metrics(labels, [predictions[key] for key in labels.index])
                confusion = metrics["confusion_counts"]
                tp, fp, tn, fn = (confusion[k] for k in ("tp", "fp", "tn", "fn"))
                summary.update(fbeta=metrics["fbeta"], confusion_counts=confusion,
                               tn_rate=_rate(tn, tn + fp), fn_rate=_rate(fn, tp + fn))
            repeats.append(summary)
        values: list[float] = [r["fbeta"] for r in repeats if r["fbeta"] is not None]
        rows.append(dict(method=method, repeats=repeats,
                         mean_repeat_fbeta=mean(values) if len(values) == 3 else None))
    complete = all(row["mean_repeat_fbeta"] is not None for row in rows)
    return dict(status="complete" if complete else "incomplete", rows=rows)


def collect(plan: dict, dev: pd.DataFrame, out: Path) -> dict:
    """Read only the selected decisions produced in this synthetic run."""
    results = []
    for stage in ("baselines", "llm", "routing", "onejev"):
        path = out / stage / "outer.json"
        if path.exists():
            results.extend(json.loads(path.read_text(encoding="utf-8")))
    return compare(plan, dev, results)
