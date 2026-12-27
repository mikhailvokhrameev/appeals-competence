"""Проверки пригодности обучающих частей перед поиском конфигураций."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def _validate_labels(labels: pd.Series, k_values: tuple[int, ...], *, context: str) -> None:
    counts = labels.value_counts(dropna=False)
    if set(counts[counts > 0].index) != {0, 1}:
        raise ValueError(f"{context}: both classes 0 and 1 are required")
    for k in k_values:
        for label, need in ((1, (k + 1) // 2), (0, k // 2)):
            if counts[label] < need:
                raise ValueError(
                    f"{context}: k_shot={k} requires {need} examples of class {label}, "
                    f"found {counts[label]}"
                )


def build_inner_folds(
    part: pd.DataFrame,
    *,
    inner_folds: int,
    seed: int = 42,
    k_values: tuple[int, ...] = (),
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Построить и проверить позиции внутренних train и val для заданного seed."""
    if type(inner_folds) is not int or inner_folds < 2:
        raise ValueError("inner_folds must be an integer of at least 2")
    if any(type(k) is not int or k < 0 for k in k_values):
        raise ValueError("k_values must contain non-negative integers")
    if not {"label", "group", "banks"}.issubset(part.columns):
        raise ValueError("label, group and banks columns are required")

    _validate_labels(part["label"], k_values, context="train")
    if part["group"].isna().any() or part["group"].nunique() < inner_folds:
        raise ValueError(f"at least {inner_folds} groups with no missing group values are required")
    if not part["banks"].isin((0, 1)).all():
        raise ValueError("banks must contain binary values")

    strata = part["label"].astype(int) * 2 + part["banks"].astype(int)
    splitter = StratifiedGroupKFold(n_splits=inner_folds, shuffle=True, random_state=seed)
    try:
        folds = list(splitter.split(part, strata, part["group"]))
    except (TypeError, ValueError):
        raise ValueError("cannot build the declared stratified group folds") from None

    for number, (train_idx, val_idx) in enumerate(folds, start=1):
        _validate_labels(part["label"].iloc[train_idx], k_values, context=f"inner fold {number} train")
        _validate_labels(part["label"].iloc[val_idx], (), context=f"inner fold {number} validation")
    return folds


def validate_training_parts(
    parts: list[pd.DataFrame], *, k_values: tuple[int, ...], inner_folds: int
) -> None:
    """Проверить все части в заданном порядке, указав номер первой непригодной."""
    for number, part in enumerate(parts, start=1):
        try:
            build_inner_folds(part, inner_folds=inner_folds, k_values=k_values)
        except ValueError as exc:
            raise ValueError(f"part {number}: {exc}") from None
