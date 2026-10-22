"""Единое разбиение: отложенная выборка и повторные стратифицированные фолды по группам.

Группа (дубли и близкие тексты) целиком попадает в одну часть. Страты — класс x признак
«Банки и кредиты». Файл разбиения содержит ID и хранится вне git. Сообщения об ошибках не содержат
ID и текстов.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from appeals.data.groups import DEFAULT_THRESHOLD
from appeals.data.labels import LABEL_CB, LABEL_NOT_CB

DEFAULT_SEED = 20261022
_CLASS_NAMES = {LABEL_NOT_CB: "не ЦБ", LABEL_CB: "ЦБ"}


class SplitError(ValueError):
    """Разбиение невозможно или вырождено (нет класса, мало групп)."""


@dataclass
class Split:
    holdout_ids: list[str]
    dev_ids: list[str]
    folds: list[list[tuple[list[str], list[str]]]]  # повтор -> фолд -> (train_ids, val_ids)
    seed: int
    params: dict = field(default_factory=dict)

    def _canonical(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Split:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        folds = [[(list(tr), list(va)) for tr, va in rep] for rep in raw["folds"]]
        return cls(raw["holdout_ids"], raw["dev_ids"], folds, raw["seed"], raw["params"])

    def fingerprint(self) -> str:
        return hashlib.sha256(self._canonical().encode("utf-8")).hexdigest()


def _assign_groups(ids: list[str], groups: list[int], strata: list[int], n_folds: int, seed: int) -> dict[str, int]:
    """Фолд для каждого ID: группа целиком в один фолд, страты распределяются жадно.

    Группы упорядочиваются по ID (независимо от порядка строк), перемешиваются с `seed`, затем
    сортируются по размеру (крупные первыми). Группа идёт в фолд, где суммарная доля её страт после
    добавления минимальна; при равенстве — в меньший фолд, затем с меньшим номером.
    """
    members: dict[int, list[int]] = {}
    for row, group in enumerate(groups):
        members.setdefault(group, []).append(row)
    if len(members) < n_folds:
        raise SplitError(f"{len(members)} групп не хватает на {n_folds} фолдов")

    ordered = sorted((sorted(rows, key=lambda r: ids[r]) for rows in members.values()), key=lambda rows: ids[rows[0]])
    random.Random(seed).shuffle(ordered)
    ordered.sort(key=len, reverse=True)

    totals = Counter(strata)
    counts = [Counter() for _ in range(n_folds)]
    sizes = [0] * n_folds
    assignment: dict[str, int] = {}
    for rows in ordered:
        need = Counter(strata[r] for r in rows)

        def cost(fold: int) -> tuple[float, int, int]:
            share = sum((counts[fold][s] + c) / totals[s] for s, c in need.items())
            return share, sizes[fold], fold

        fold = min(range(n_folds), key=cost)
        counts[fold].update(need)
        sizes[fold] += len(rows)
        for r in rows:
            assignment[ids[r]] = fold
    return assignment


def _require_both_classes(labels: dict[str, int], ids: list[str], where: str) -> None:
    present = {labels[i] for i in ids}
    for cls, name in _CLASS_NAMES.items():
        if cls not in present:
            raise SplitError(f"{where}: нет класса «{name}»")


def make_split(
    df: pd.DataFrame,
    groups: np.ndarray,
    holdout_frac: float = 0.5,
    n_folds: int = 5,
    n_repeats: int = 3,
    seed: int = DEFAULT_SEED,
    near_dup_threshold: float = DEFAULT_THRESHOLD,
    data_hash: str | None = None,
) -> Split:
    """Отложенная выборка и `n_repeats` повторов `n_folds`-фолдового разбиения dev.

    `groups[i]` — группа строки `df.iloc[i]` (см. `near_duplicate_groups`); `near_dup_threshold` —
    порог, с которым они посчитаны, он лишь записывается в `Split.params` (харнесс пересчитывает
    группы отложенной выборки с тем же порогом). `data_hash` — версия данных, на которой построено
    разбиение; тоже только записывается в `Split.params` (CLI сверяет её при повторной загрузке).
    Отложенная выборка — один фолд из
    `round(1 / holdout_frac)`; повтор r разбивает dev с сидом `seed + 1 + r`.
    """
    groups = np.asarray(groups)
    if len(groups) != len(df):
        raise ValueError(f"длина groups ({len(groups)}) не равна числу строк ({len(df)})")
    if df["label"].isna().any():
        raise ValueError("в наборе есть строки без метки")
    if not 0 < holdout_frac <= 0.5:
        raise SplitError(f"holdout_frac должна быть в (0; 0.5], получено {holdout_frac}")
    if int(n_folds) != n_folds or n_folds < 2:
        raise SplitError(f"n_folds должно быть целым не меньше 2, получено {n_folds}")
    if int(n_repeats) != n_repeats or n_repeats < 1:
        raise SplitError(f"n_repeats должно быть целым не меньше 1, получено {n_repeats}")
    n_hold = round(1 / holdout_frac)

    ids = df["id"].astype(str).tolist()
    if len(set(ids)) != len(ids):
        raise ValueError("id обращений не уникальны")
    label = dict(zip(ids, df["label"].astype(int)))
    strata = (df["label"].astype(int) * 2 + df["banks"].astype(int)).tolist()
    gid = dict(zip(ids, groups.tolist()))
    stratum = dict(zip(ids, strata))

    hold_fold = _assign_groups(ids, groups.tolist(), strata, n_hold, seed)
    holdout_ids = sorted(i for i in ids if hold_fold[i] == 0)
    dev_ids = sorted(i for i in ids if hold_fold[i] != 0)
    _require_both_classes(label, holdout_ids, "отложенная выборка")

    folds = []
    for rep in range(n_repeats):
        fold_of = _assign_groups(dev_ids, [gid[i] for i in dev_ids], [stratum[i] for i in dev_ids],
                                 n_folds, seed + 1 + rep)
        rep_folds = []
        for k in range(n_folds):
            val = [i for i in dev_ids if fold_of[i] == k]
            train = [i for i in dev_ids if fold_of[i] != k]
            _require_both_classes(label, val, f"повтор {rep}, фолд {k}, val")
            _require_both_classes(label, train, f"повтор {rep}, фолд {k}, train")
            rep_folds.append((train, val))
        folds.append(rep_folds)

    params = {"holdout_frac": holdout_frac, "n_folds": n_folds, "n_repeats": n_repeats,
              "near_dup_threshold": near_dup_threshold}
    if data_hash is not None:
        params["data_hash"] = data_hash
    return Split(holdout_ids, dev_ids, folds, seed, params)
