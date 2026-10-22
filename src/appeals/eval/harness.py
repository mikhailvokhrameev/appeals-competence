"""Двухэтапная оценка метода: dev (повторная кросс-валидация) -> отложенная выборка.

На dev для каждого повтора и фолда строится новый экземпляр метода из реестра, `fit` — на train
фолда, `predict_proba` — на val; порог решения — медиана по повторам порогов с максимумом Fβ на
OOF-оценках. На отложенной выборке ничего не настраивается: метод обучается на всём dev, порог
берётся из dev. Отложенная выборка оценивается один раз на конфигурацию: после первого прогона
пишется замок `<lock_dir>/<config_hash>.lock`, повтор — только с `force=True` и записью в
`<lock_dir>/overrides.log`. Сообщения об ошибках не содержат ID и текстов.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from appeals.config import Settings
from appeals.data.groups import DEFAULT_THRESHOLD, near_duplicate_groups
from appeals.data.load import data_hash
from appeals.data.split import Split
from appeals.eval.bootstrap import group_bootstrap_ci
from appeals.eval.metrics import best_threshold, binary_metrics, pr_auc
from appeals.models import registry
from appeals.models.base import CostLog

CI_METRICS = ("precision", "recall", "fbeta", "pr_auc")
OVERRIDES_LOG = "overrides.log"


class HarnessError(RuntimeError):
    """Прогон невозможен или метод вернул недопустимые оценки."""


class HoldoutLockedError(HarnessError):
    """Отложенная выборка для этой конфигурации уже оценивалась."""


@dataclass
class DevResult:
    oof: pd.DataFrame  # id, repeat, score
    threshold: float
    thresholds_by_repeat: list[float]
    dev_metrics: dict
    cost: CostLog
    frozen: dict


@dataclass
class HoldoutResult:
    scores: pd.DataFrame  # id, score
    metrics: dict
    subgroups: dict
    cost: CostLog
    config_hash: str = ""


def _canonical(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def config_hash(method_spec: dict, frozen: dict, split_fingerprint: str, data_hash_value: str) -> str:
    """sha256 канонического JSON: спецификация метода, замороженное состояние, разбиение, данные."""
    payload = {"method_spec": method_spec, "frozen": frozen, "split": split_fingerprint, "data": data_hash_value}
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


def _indexed(df: pd.DataFrame, split: Split) -> pd.DataFrame:
    """df по id; все ID разбиения должны быть в df (иначе разбиение от другой версии данных)."""
    by_id = df.set_index(df["id"].astype(str), drop=False)
    missing = len((set(split.dev_ids) | set(split.holdout_ids)) - set(by_id.index))
    if missing:
        raise HarnessError(f"разбиение не соответствует данным: {missing} ID разбиения нет в наборе")
    return by_id


def _part(by_id: pd.DataFrame, ids: list[str]) -> tuple[list[str], np.ndarray, pd.DataFrame]:
    rows = by_id.loc[ids]
    meta = rows[["id", "banks", "category"]].reset_index(drop=True)
    return rows["text"].tolist(), rows["label"].astype(int).to_numpy(), meta


def _predict(method, texts: list[str], meta: pd.DataFrame) -> np.ndarray:
    scores = np.asarray(method.predict_proba(texts, meta), dtype=float)
    if scores.shape != (len(texts),):
        raise HarnessError(f"predict_proba вернул форму {scores.shape}, ожидалась ({len(texts)},)")
    return scores


def _safe_pr_auc(y: np.ndarray, p: np.ndarray) -> float:
    """PR-AUC; NaN без положительных примеров (sklearn в этом случае предупреждает)."""
    return pr_auc(y, p) if y.sum() > 0 else float("nan")


def run_dev(method_spec: dict, df: pd.DataFrame, split: Split, settings: Settings, beta: float = 0.5) -> DevResult:
    """OOF-оценки по всем повторам и фолдам, порог и метрики dev.

    `dev_metrics` — для каждого повтора `binary_metrics` при итоговом (медианном) пороге и PR-AUC
    по OOF-оценкам повтора, усреднённые по повторам. `frozen` — `frozen_state()` метода последнего
    фолда (то, что задаётся конфигурацией и одинаково для всех фолдов).
    """
    by_id = _indexed(df, split)
    rows, cost, method = [], CostLog(), None
    for rep, rep_folds in enumerate(split.folds):
        for train_ids, val_ids in rep_folds:
            method = registry.build(method_spec, settings)
            method.fit(*_part(by_id, train_ids))
            texts, _, meta = _part(by_id, val_ids)
            scores = _predict(method, texts, meta)
            cost.add(method.cost)
            rows.append(pd.DataFrame({"id": val_ids, "repeat": rep, "score": scores}))
    if method is None:
        raise HarnessError("в разбиении нет фолдов")
    oof = pd.concat(rows, ignore_index=True)
    n_nan = int(oof["score"].isna().sum())
    if n_nan:
        raise HarnessError(f"в OOF {n_nan} оценок NaN из {len(oof)} (отказы метода)")

    labels = by_id["label"].astype(int)
    per_repeat = []
    for _, part in oof.groupby("repeat", sort=True):
        per_repeat.append((labels.loc[part["id"]].to_numpy(), part["score"].to_numpy()))
    thresholds = [best_threshold(y, p, beta) for y, p in per_repeat]
    threshold = float(np.median(thresholds))
    summaries = []
    for y, p in per_repeat:
        summary = binary_metrics(y, p >= threshold, beta)
        summary["pr_auc"] = _safe_pr_auc(y, p)
        summaries.append(summary)
    dev_metrics = {k: float(np.mean([s[k] for s in summaries])) for k in summaries[0]}
    return DevResult(oof, threshold, thresholds, dev_metrics, cost, method.frozen_state())


def _stats(y: np.ndarray, p: np.ndarray, yhat: np.ndarray, beta: float):
    """Статистики для бутстрепа; NaN на ресэмпле без положительных примеров (полнота не определена)."""

    def metric(name):
        def stat(idx):
            if y[idx].sum() == 0:
                return float("nan")
            return binary_metrics(y[idx], yhat[idx], beta)[name]

        return stat

    stats = {name: metric(name) for name in ("precision", "recall", "fbeta")}
    stats["pr_auc"] = lambda idx: _safe_pr_auc(y[idx], p[idx])
    return stats


def _metrics_with_ci(y, p, threshold, groups, beta, n_boot, seed) -> dict:
    """`binary_metrics` при пороге и интервалы `[оценка, нижняя, верхняя]` для CI_METRICS."""
    yhat = (p >= threshold).astype(int)
    out: dict = binary_metrics(y, yhat, beta)
    out["n"], out["n_pos"] = int(len(y)), int(y.sum())
    if len(y) == 0:
        return out
    for name, stat in _stats(y, p, yhat, beta).items():
        out[name] = list(group_bootstrap_ci(stat, len(y), groups, n_boot=n_boot, seed=seed))
    return out


def _append_override(lock_dir: Path, digest: str, method: str) -> None:
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with (lock_dir / OVERRIDES_LOG).open("a", encoding="utf-8") as log:
        log.write(f"{stamp}\t{digest}\t{method}\tforce: повторная оценка отложенной выборки\n")


def run_holdout(
    method_spec: dict,
    dev: DevResult,
    df: pd.DataFrame,
    split: Split,
    settings: Settings,
    lock_dir: Path,
    beta: float = 0.5,
    force: bool = False,
    n_boot: int = 2000,
) -> HoldoutResult:
    """Обучение на всём dev, оценка отложенной выборки при пороге из dev, интервалы.

    Интервалы — групповой бутстреп; группы почти-дублей пересчитываются по всем размеченным
    текстам с порогом `split.params["near_dup_threshold"]` и берутся для строк отложенной выборки.
    """
    by_id = _indexed(df, split)
    lock_dir = Path(lock_dir)
    digest = config_hash(method_spec, dev.frozen, split.fingerprint(), data_hash(df))
    lock = lock_dir / f"{digest}.lock"
    if lock.exists() and not force:
        raise HoldoutLockedError(
            f"отложенная выборка для этой конфигурации уже оценивалась (замок {lock.name}); "
            "повтор — только с force и записью в журнал"
        )

    method = registry.build(method_spec, settings)
    method.fit(*_part(by_id, split.dev_ids))
    texts, y, meta = _part(by_id, split.holdout_ids)
    p = _predict(method, texts, meta)
    n_nan = int(np.isnan(p).sum())
    if n_nan:
        raise HarnessError(f"на отложенной выборке {n_nan} оценок NaN из {len(p)} (отказы метода)")

    lock_dir.mkdir(parents=True, exist_ok=True)
    if force and lock.exists():
        _append_override(lock_dir, digest, str(method_spec.get("method")))
    lock.write_text(_canonical({"config_hash": digest, "method": method_spec.get("method"),
                                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds")}) + "\n",
                    encoding="utf-8")

    threshold_dup = split.params.get("near_dup_threshold", DEFAULT_THRESHOLD)
    all_groups = near_duplicate_groups(df["text"].astype(str).tolist(), threshold=threshold_dup)
    group_of = dict(zip(df["id"].astype(str), all_groups))
    groups = np.array([group_of[i] for i in split.holdout_ids])
    banks = by_id.loc[split.holdout_ids, "banks"].astype(bool).to_numpy()

    def evaluate(mask):
        return _metrics_with_ci(y[mask], p[mask], dev.threshold, groups[mask], beta, n_boot, split.seed)

    everything = np.ones(len(y), dtype=bool)
    metrics = evaluate(everything)
    subgroups = {"banks": evaluate(banks), "other": evaluate(~banks)}
    scores = pd.DataFrame({"id": split.holdout_ids, "score": p})
    return HoldoutResult(scores, metrics, subgroups, method.cost, digest)
