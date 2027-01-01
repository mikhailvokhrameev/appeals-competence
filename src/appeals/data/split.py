"""Единое разбиение: отложенная выборка и повторные стратифицированные фолды по группам.

Группа (дубли и близкие тексты) целиком попадает в одну часть. Страты — класс x признак
«Банки и кредиты». Файл разбиения содержит ID и хранится вне git. Сообщения об ошибках не содержат
ID и текстов.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from appeals.data.groups import DEFAULT_THRESHOLD
from appeals.data.labels import LABEL_CB, LABEL_NOT_CB

VERSIONS = {"grouping_version": "char-tfidf-3-5-digit0-union-v1", "splitter_version": "sgkf-canonical-groups-rng-fold-v2"}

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

    groups: dict[str, int] = field(default_factory=dict)

    def _canonical(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Split:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if any(raw.get("params", {}).get(k) != v for k, v in VERSIONS.items()) or not raw.get("groups") or not raw.get("params", {}).get("label_rule_version"):
            raise SplitError("устаревшее разбиение: пересоздайте разбиение и выполните новый dev")
        folds = [[(list(tr), list(va)) for tr, va in rep] for rep in raw["folds"]]
        return cls(raw["holdout_ids"], raw["dev_ids"], folds, raw["seed"], raw["params"], raw["groups"])

    def fingerprint(self) -> str:
        return hashlib.sha256(self._canonical().encode("utf-8")).hexdigest()


def _assign_groups(ids: list[str], groups: list[int], strata: list[int], n_folds: int, seed: int) -> dict[str, int]:
    if len(set(groups)) < n_folds:
        raise SplitError(f"число групп недостаточно для {n_folds} фолдов")
    order = np.argsort(ids)
    ids = np.asarray(ids)[order]
    groups = np.asarray(groups)[order]
    strata = np.asarray(strata)[order]
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    assignment = {}
    for fold, (_, val) in enumerate(splitter.split(np.zeros(len(ids)), strata, groups)):
        assignment.update({str(ids[i]): fold for i in val})
    return assignment


def _require_both_classes(labels: dict[str, int], ids: list[str], where: str) -> None:
    present = {labels[i] for i in ids}
    for cls, name in _CLASS_NAMES.items():
        if cls not in present:
            raise SplitError(f"{where}: нет класса «{name}»")


def grouped_inputs(df: pd.DataFrame, groups: np.ndarray):
    ids = df["id"].astype(str).tolist()
    if len(set(ids)) != len(ids):
        raise ValueError("id обращений не уникальны")
    # SGKF упорядочивает уникальные номера групп: одного порядка строк недостаточно.
    # Минимальный стабильный ID задаёт порядок групп независимо от их входных номеров.
    representatives = {}
    for record_id, group in zip(ids, groups.tolist()):
        representatives[group] = min(record_id, representatives.get(group, record_id))
    canonical = {group: number for number, group in
                 enumerate(sorted(representatives, key=representatives.get))}
    groups = np.array([canonical[group] for group in groups.tolist()], dtype=int)
    label = dict(zip(ids, df["label"].astype(int)))
    strata = (df["label"].astype(int) * 2 + df["banks"].astype(int)).tolist()
    gid = dict(zip(ids, groups.tolist()))
    stratum = dict(zip(ids, strata))
    conflicts = pd.DataFrame({"group": groups, "label": df.label.to_numpy()}).groupby("group").label.nunique()
    if (conflicts > 1).any():
        raise SplitError(f"конфликт меток внутри групп: {int((conflicts > 1).sum())} групп; требуется проверка автора")

    return ids, gid, label, stratum


def make_split(
    df: pd.DataFrame,
    groups: np.ndarray,
    holdout_frac: float | None = None,
    n_folds: int = 5,
    n_repeats: int = 3,
    seed: int = DEFAULT_SEED,
    near_dup_threshold: float = DEFAULT_THRESHOLD,
    data_hash: str | None = None,
    holdout_n_splits: int | None = None,
) -> Split:
    """SGKF по класс × banks; независимый RNG выбирает один holdout-фолд.

    Исходные номера groups сохраняются для downstream-оценки. Порядок строк не влияет
    на разбиение. Seed не перебирается при отсутствии классов.
    """
    groups = np.asarray(groups)
    if len(groups) != len(df):
        raise ValueError(f"длина groups ({len(groups)}) не равна числу строк ({len(df)})")
    if df["label"].isna().any():
        raise ValueError("в наборе есть строки без метки")
    if holdout_frac is not None:
        if not 0 < holdout_frac <= .5 or not np.isclose(1 / holdout_frac, round(1 / holdout_frac), rtol=0, atol=1e-12):
            raise SplitError("holdout_frac допускается только как 1/k, k >= 2")
        legacy = round(1 / holdout_frac)
        if holdout_n_splits is not None and holdout_n_splits != legacy:
            raise SplitError("holdout_frac и holdout_n_splits противоречат друг другу")
        holdout_n_splits = legacy
    if holdout_n_splits is None:
        holdout_n_splits = 2
    if not isinstance(holdout_n_splits, int) or holdout_n_splits < 2:
        raise SplitError("holdout_n_splits должно быть целым не меньше 2")
    if int(n_folds) != n_folds or n_folds < 2:
        raise SplitError(f"n_folds должно быть целым не меньше 2, получено {n_folds}")
    if int(n_repeats) != n_repeats or n_repeats < 1:
        raise SplitError(f"n_repeats должно быть целым не меньше 1, получено {n_repeats}")
    n_hold = holdout_n_splits

    ids, gid, label, stratum = grouped_inputs(df, groups)
    groups = np.array([gid[i] for i in ids])
    strata = [stratum[i] for i in ids]
    hold_fold = _assign_groups(ids, groups.tolist(), strata, n_hold, seed)
    selected = int(np.random.default_rng(np.random.SeedSequence([seed, 1729])).integers(n_hold))
    holdout_ids = sorted(i for i in ids if hold_fold[i] == selected)
    dev_ids = sorted(i for i in ids if hold_fold[i] != selected)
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

    params = {**VERSIONS, "label_rule_version": df.attrs.get("label_rule_version", "provided-labels-v1"),
              "holdout_n_splits": n_hold, "holdout_frac": 1 / n_hold, "n_folds": n_folds, "n_repeats": n_repeats,
              "near_dup_threshold": near_dup_threshold}
    def composition(part):
        return {f"label={cls},banks={bank}": sum(stratum[i] == cls * 2 + bank for i in part)
                for cls in (0, 1) for bank in (0, 1)}

    params["composition"] = {"holdout": composition(holdout_ids), "dev": composition(dev_ids),
                             **{f"repeat={r},fold={k},val": composition(va)
                                for r, rep in enumerate(folds) for k, (_, va) in enumerate(rep)}}
    if data_hash is not None:
        params["data_hash"] = data_hash
    return Split(holdout_ids, dev_ids, folds, seed, params, {i: int(gid[i]) for i in sorted(ids)})
