"""Descriptive nested group CV on development data only."""
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from appeals.eval.metrics import binary_metrics
from appeals.eval.selection import validate_candidates
from appeals.experiments.exp2 import GroupedSelectionProtocol
from appeals.experiments.preflight import _validate_labels, build_inner_folds


def _five_folds(part: pd.DataFrame, seed: int, k_values: tuple[int, ...]):
    counts = part.groupby("label", observed=True)["group"].nunique()
    if counts.reindex([0, 1], fill_value=0).min() < 5:
        raise ValueError("nested CV requires at least 5 groups per class")
    return build_inner_folds(part, inner_folds=5, seed=seed, k_values=k_values)


def build_nested_folds(dev: pd.DataFrame, *, seed: int, k_values: tuple[int, ...] = ()) -> list[dict]:
    if dev.attrs.get("stage", "dev") != "dev":
        raise ValueError("nested CV requires dev")
    graph = []
    for repeat in range(3):
        outer = _five_folds(dev, seed + repeat, k_values)
        for fold, (train, val) in enumerate(outer):
            inner = _five_folds(dev.iloc[train], seed + 3 + repeat * 5 + fold, k_values)
            graph.append(dict(repeat=repeat, fold=fold, train_idx=train, val_idx=val,
                              inner_folds=inner))
    _validate_graph(dev, graph, ())
    return graph


def _partition(part, train, val):
    for positions in (train, val):
        indices = np.asarray(positions)
        if indices.ndim != 1 or indices.dtype.kind not in "iu" or not indices.size:
            raise ValueError("invalid fold indices")
    positions = np.concatenate((train, val))
    if not np.array_equal(np.sort(positions), np.arange(len(part))):
        raise ValueError("fold must partition every position once")
    if set(part.iloc[train].group) & set(part.iloc[val].group):
        raise ValueError("group leakage")
    _validate_labels(part.iloc[val].label, (), context="validation")


def _check_fit(part, spec):
    k = spec.get("k_shot", 0)
    if type(k) is not int or k < 0:
        raise ValueError("invalid k_shot")
    _validate_labels(part.label, (k,), context="train")
    if spec["method"] == "hybrid":
        children = [spec["cheap"], spec["llm"]]
    elif spec["method"] == "cascade" and "first_stage_spec" in spec:
        children = [spec["first_stage_spec"], spec["second_stage_spec"]]
    else:
        return
    splitter = StratifiedGroupKFold(n_splits=spec.get("n_splits", 3), shuffle=True,
                                    random_state=spec.get("seed", 20261022))
    if part.group.nunique() < splitter.n_splits:
        raise ValueError("insufficient groups for routing")
    for train, _ in splitter.split(part, part.label, part.group):
        for child in children:
            _check_fit(part.iloc[train], child)


def _validate_graph(dev, folds, specs):
    if dev.attrs.get("stage", "dev") != "dev" or dev.id.astype(str).duplicated().any():
        raise ValueError("nested CV requires dev with unique IDs")
    if dev.group.isna().any() or not dev.banks.isin((0, 1)).all():
        raise ValueError("invalid group or banks")
    keys = Counter((f["repeat"], f["fold"]) for f in folds)
    if keys != Counter((r, f) for r in range(3) for f in range(5)):
        raise ValueError("expected three repeats of five folds")
    outer_coverage = [Counter() for _ in range(3)]
    for f in folds:
        ti, vi = f["train_idx"], f["val_idx"]
        _partition(dev, ti, vi)
        outer_coverage[f["repeat"]].update(vi)
        train = dev.iloc[ti]
        if len(f["inner_folds"]) != 5:
            raise ValueError("expected five inner folds")
        for spec in specs:
            _check_fit(train, spec)
        inner_coverage = Counter()
        for tr, va in f["inner_folds"]:
            _partition(train, tr, va)
            inner_coverage.update(va)
            for spec in specs:
                _check_fit(train.iloc[tr], spec)
        if inner_coverage != Counter(range(len(train))):
            raise ValueError("incomplete inner validation coverage")
    if any(c != Counter(range(len(dev))) for c in outer_coverage):
        raise ValueError("incomplete outer validation coverage")


def validate_research_graph(dev, folds, candidates, split):
    """Check every fit in nested evaluation and the original final OOF/refit."""
    from appeals.eval.harness import _validate_dev_split
    _validate_dev_split(split)
    specs = [spec for grid in candidates for spec in validate_candidates(grid)]
    _validate_graph(dev, folds, specs)
    for spec in specs:
        _check_fit(dev, spec)
    for repeat in split.folds:
        for tr, va in repeat:
            train = dev.loc[tr]
            _validate_labels(dev.loc[va].label, (), context="final validation")
            for spec in specs:
                _check_fit(train, spec)


def evaluate_nested(dev, *, folds, candidates, settings, beta: float, protocol=None) -> pd.DataFrame:
    """Admit all nested operations before any method is constructed."""
    import yaml
    from appeals.models.registry import REPO_ROOT
    from appeals.experiments.budget import stage_graph, stage_request_context, summarize_budget
    from appeals.experiments.execution import index_graph
    specs = validate_candidates(candidates)
    _validate_graph(dev, folds, specs)
    if protocol is None:
        protocol = yaml.safe_load((REPO_ROOT / "experiments/configs/protocol.yaml").read_text())
    nodes = stage_graph(protocol, folds, stage="nested", settings=settings,
                        grids={specs[0]["method"]: specs}, synthetic_auto_scoring=settings.fake_backends)
    with stage_request_context(protocol, settings, "nested", summarize_budget(nodes)["logical_llm_calls"]):
        return _evaluate_nested_schedule(dev, folds=folds, settings=settings, beta=beta,
                                         jobs=nodes, index=index_graph(nodes))


def _evaluate_nested_schedule(dev, *, folds, settings, beta, jobs, index):
    """Consume the preflighted nested jobs from standalone or full dev admission."""
    rows = []
    for job in jobs:
        if job["operation"] not in {"outer_selection", "outer_control"}:
            continue
        f = folds[job["fold_index"]]
        train, val = dev.iloc[f["train_idx"]], dev.iloc[f["val_idx"]]
        if job["operation"] == "outer_selection":
            grid = job["resolved_spec"]
            name = grid[0]["method"]
        else:
            component = job["component"]
            grid = [selected[component]]
            if "resolved_spec" in job and job["resolved_spec"] != grid:
                raise ValueError("cascade control differs from budgeted component")
            name = "cascade_first_stage" if component == "first_stage_spec" else "cascade_verify_all"
        from appeals.experiments.execution import execute_job
        with execute_job(index, job):
            predictor = GroupedSelectionProtocol(grid, settings, beta=beta)(train, folds=f["inner_folds"])
            if job["operation"] == "outer_selection":
                selected = predictor.selected_spec
            rows.append(dict(repeat=f["repeat"], fold=f["fold"], method=name,
                             selected_spec=predictor.selected_spec, validation_size=len(val),
                             **binary_metrics(val.label.to_numpy(), predictor.predict(val), beta)))
    return pd.DataFrame(rows)
