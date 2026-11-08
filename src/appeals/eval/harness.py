"""Двухэтапная оценка метода: dev (повторная кросс-валидация) -> отложенная выборка.

На dev для каждого повтора и фолда строится новый экземпляр метода из реестра, `fit` — на train
фолда, `predict_proba` — на val; порог решения — медиана по повторам порогов с максимумом Fβ на
OOF-оценках. На отложенной выборке ничего не настраивается: метод обучается на всём dev, порог
берётся из dev. Отложенная выборка оценивается один раз на метод для данного разбиения и данных:
после оценки пишется замок `<lock_dir>/<config_hash>.lock` (со статусом `started`; CLI меняет его
на `results_written` после записи агрегатов). Повтор — с той же или с изменённой конфигурацией
метода (другой config_hash) — только с `force=True` и записью в `<lock_dir>/overrides.log`.
Отложенная выборка оценивается в два шага: `prepare_holdout` (обучение и оценки, без записи) и
`lock_holdout` (журнал и замок); CLI ставит замки только после prepare всех методов конфига.
Каждая оценка отложенной выборки дописывается в `<lock_dir>/holdout_access.log`
(время, метод, config_hash, отпечаток разбиения, data_hash, forced=yes|no). Сообщения об ошибках
не содержат ID и текстов.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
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
ACCESS_LOG = "holdout_access.log"
STATUS_STARTED = "started"
STATUS_WRITTEN = "results_written"
# Ключи frozen_state, зависящие от обучающих данных (на всём dev — другие примеры, чем в фолде)
FIT_DEPENDENT_KEYS = frozenset({"examples_sha"})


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
    frozen: dict = field(default_factory=dict)  # frozen_state() метода, обученного на всём dev
    evaluations: int = 0  # оценок отложенной выборки этим методом на этом разбиении и данных, включая эту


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


def _require_finite(scores: np.ndarray, where: str) -> None:
    """NaN (отказ метода) и ±inf недопустимы; в сообщении — только число."""
    n_bad = int((~np.isfinite(scores)).sum())
    if n_bad:
        raise HarnessError(f"{where} {n_bad} не конечных оценок (NaN/inf) из {len(scores)} (отказы метода)")


def _safe_pr_auc(y: np.ndarray, p: np.ndarray) -> float:
    """PR-AUC; NaN без положительных примеров (sklearn в этом случае предупреждает)."""
    return pr_auc(y, p) if y.sum() > 0 else float("nan")


def _add_stages(total: dict[str, int] | None, method) -> dict[str, int] | None:
    """Прибавить `method.stage_counts` (если есть) к сумме; None — у метода нет счётчиков этапов."""
    counts = getattr(method, "stage_counts", None)
    if counts is None:
        return total
    total = dict(total or {})
    for k, v in counts.items():
        total[k] = total.get(k, 0) + v
    return total


def _stage_shares(counts: dict[str, int]) -> dict[str, float]:
    """`{k}_share` для каждого счётчика, кроме `n` (доля от `n`; 0.0 при n = 0)."""
    n = counts.get("n", 0)
    return {f"{k}_share": v / n if n else 0.0 for k, v in counts.items() if k != "n"}


def select_band(dev_results: dict[tuple, DevResult], tol: float = 0.01) -> tuple[float, float]:
    """Полоса гибрида по результатам dev кандидатов (только dev; на отложенной выборке не выбирается).

    Берутся кандидаты с OOF-Fβ (`dev_metrics["fbeta"]`) не ниже лучшего минус `tol`; из них —
    с наименьшей долей вызовов LLM (`dev_metrics["stages"]["llm_share"]`), при равенстве — с большим
    Fβ, затем более узкая полоса.
    """
    if not dev_results:
        raise HarnessError("нет кандидатов полосы гибрида")
    fbeta = {band: float(r.dev_metrics["fbeta"]) for band, r in dev_results.items()}
    share = {band: float(r.dev_metrics["stages"]["llm_share"]) for band, r in dev_results.items()}
    best = max(fbeta.values())
    close = [band for band in dev_results if fbeta[band] >= best - tol]
    chosen = min(close, key=lambda b: (share[b], -fbeta[b], b[1] - b[0]))
    return (float(chosen[0]), float(chosen[1]))


def _run_dev_bands(method_spec: dict, df: pd.DataFrame, split: Split, settings: Settings, beta: float) -> DevResult:
    """Прогнать dev для каждой полосы из `bands`, выбрать `select_band`; кандидаты — в `dev_metrics`."""
    bands = method_spec["bands"]
    if not isinstance(bands, list) or not bands or any(not isinstance(b, (list, tuple)) or len(b) != 2 for b in bands):
        raise HarnessError("bands гибрида — непустой список полос [lo, hi]")
    base = {k: v for k, v in method_spec.items() if k != "bands"}
    results: dict[tuple, DevResult] = {}
    for band in bands:
        key = (float(band[0]), float(band[1]))
        if key in results:
            raise HarnessError(f"полоса {list(key)} указана в bands дважды")
        results[key] = run_dev({**base, "band": list(key)}, df, split, settings, beta)
    chosen = results[select_band(results, tol=0.01)]
    chosen.dev_metrics["band_candidates"] = [
        {"band": list(key), "fbeta": r.dev_metrics["fbeta"], "llm_share": r.dev_metrics["stages"]["llm_share"]}
        for key, r in results.items()
    ]
    return chosen


def _resolve_band(method_spec: dict, dev: DevResult) -> dict:
    """Спецификация с `bands` -> с полосой `band`, выбранной на dev (`dev.frozen["band"]`)."""
    if "bands" not in method_spec:
        return method_spec
    if "band" not in dev.frozen:
        raise HarnessError("в замороженном состоянии dev нет полосы band гибрида: перезапустите --stage dev")
    return {**{k: v for k, v in method_spec.items() if k != "bands"}, "band": dev.frozen["band"]}


def run_dev(method_spec: dict, df: pd.DataFrame, split: Split, settings: Settings, beta: float = 0.5) -> DevResult:
    """OOF-оценки по всем повторам и фолдам, порог и метрики dev.

    `dev_metrics` — для каждого повтора `binary_metrics` при итоговом (медианном) пороге и PR-AUC
    по OOF-оценкам повтора, усреднённые по повторам. `frozen` — `frozen_state()` метода последнего
    фолда (то, что задаётся конфигурацией и одинаково для всех фолдов). Если у метода есть
    `stage_counts` (счётчики этапов с ключом `n`), они суммируются по фолдам и попадают в
    `dev_metrics["stages"]` долями `{k}_share`.

    Спецификация с `bands` (кандидаты полосы гибрида) прогоняется для каждой полосы; возвращается
    результат полосы, выбранной `select_band` (она во `frozen["band"]`), а все кандидаты
    `{band, fbeta, llm_share}` — в `dev_metrics["band_candidates"]`.
    """
    if "bands" in method_spec:
        return _run_dev_bands(method_spec, df, split, settings, beta)
    by_id = _indexed(df, split)
    rows, cost, method, stages = [], CostLog(), None, None
    reference_frozen = None
    for rep, rep_folds in enumerate(split.folds):
        for train_ids, val_ids in rep_folds:
            method = registry.build(method_spec, settings)
            method.fit(*_part(by_id, train_ids))
            texts, _, meta = _part(by_id, val_ids)
            scores = _predict(method, texts, meta)
            frozen = method.frozen_state()
            if reference_frozen is not None and _frozen_mismatch(reference_frozen, frozen):
                raise HarnessError('замороженные параметры изменились между фолдами dev; повторите прогон')
            reference_frozen = frozen
            cost.add(method.cost)
            stages = _add_stages(stages, method)
            rows.append(pd.DataFrame({"id": val_ids, "repeat": rep, "score": scores}))
    if method is None:
        raise HarnessError("в разбиении нет фолдов")
    oof = pd.concat(rows, ignore_index=True)
    _require_finite(oof["score"].to_numpy(), "в OOF")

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
    dev_metrics: dict = {k: float(np.mean([s[k] for s in summaries])) for k in summaries[0]}
    if stages is not None:
        dev_metrics["stages"] = _stage_shares(stages)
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
    """`binary_metrics` при пороге и интервалы `[оценка, нижняя, верхняя]` для CI_METRICS.

    `n_boot_valid[name]` — сколько ресэмплов из `n_boot` вошло в интервал `name` (вырожденные,
    например без положительных примеров, пропускаются).
    """
    yhat = (p >= threshold).astype(int)
    out: dict = binary_metrics(y, yhat, beta)
    out["n"], out["n_pos"] = int(len(y)), int(y.sum())
    if len(y) == 0:
        return out
    out["n_boot_valid"] = {}
    for name, stat in _stats(y, p, yhat, beta).items():
        est, lo, hi, n_valid = group_bootstrap_ci(stat, len(y), groups, n_boot=n_boot, seed=seed,
                                                  return_n_valid=True)
        out[name] = [est, lo, hi]
        out["n_boot_valid"][name] = n_valid
    return out


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _append_override(lock_dir: Path, digest: str, method: str) -> None:
    with (lock_dir / OVERRIDES_LOG).open("a", encoding="utf-8") as log:
        log.write(f"{_now()}\t{digest}\t{method}\tforce: повторная оценка отложенной выборки\n")


def _append_access(lock_dir: Path, method: str, digest: str, fingerprint: str, dhash: str, forced: bool) -> int:
    """Дописать оценку в журнал доступа; вернуть число оценок (метод, разбиение, данные), включая эту."""
    path = lock_dir / ACCESS_LOG
    with path.open("a", encoding="utf-8") as log:
        log.write(f"{_now()}\t{method}\t{digest}\t{fingerprint}\t{dhash}\tforced={'yes' if forced else 'no'}\n")
    key = [method, fingerprint, dhash]
    count = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split("\t")
        count += len(fields) == 6 and [fields[1], fields[3], fields[4]] == key
    return count


def _read_lock(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}  # повреждённый замок всё равно блокирует (по имени файла)


def _blocking_locks(lock_dir: Path, digest: str, method: str, fingerprint: str, dhash: str) -> list[dict]:
    """Замки этой конфигурации и замки того же метода на том же разбиении и данных."""
    if not lock_dir.is_dir():
        return []
    found = []
    for path in sorted(lock_dir.glob("*.lock")):
        info = _read_lock(path)
        same_config = path.stem == digest
        same_target = (info.get("method") == method and info.get("split_fingerprint") == fingerprint
                       and info.get("data_hash") == dhash)
        if same_config or same_target:
            found.append({"config_hash": path.stem, "status": info.get("status", "неизвестен"),
                          "same_config": same_config})
    return found


def _locked_message(method: str, locks: list[dict]) -> str:
    lock = next((x for x in locks if x["same_config"]), locks[0])
    which = "этой конфигурации" if lock["same_config"] else "другой конфигурации этого метода"
    hint = ("агрегаты прошлого прогона записаны" if lock["status"] == STATUS_WRITTEN
            else "прошлый прогон, возможно, оборвался до записи агрегатов")
    return (f"отложенная выборка для метода {method} на этом разбиении и данных уже оценивалась "
            f"({which}, замок {lock['config_hash'][:12]}…, статус {lock['status']}: {hint}); "
            "повтор — только с --force и записью в docs/journal")


def set_lock_status(lock_dir: Path, digest: str, status: str) -> None:
    """Обновить статус замка `<digest>.lock` (например, `results_written` после записи агрегатов)."""
    path = Path(lock_dir) / f"{digest}.lock"
    info = _read_lock(path)
    info.update(status=status, status_time=_now())
    path.write_text(_canonical(info) + "\n", encoding="utf-8")


@dataclass
class PendingHoldout:
    """Метод обучен и оценён на отложенной выборке, но замок ещё не поставлен и ничего не записано."""

    name: str
    digest: str
    fingerprint: str
    dhash: str
    locks: list[dict]  # блокирующие замки, найденные при подготовке (непусто только с force)
    y: np.ndarray
    p: np.ndarray
    cost: CostLog  # затраты метода (сам обученный метод не хранится: он может держать большую модель)
    frozen: dict  # frozen_state() метода, обученного на всём dev
    stages: dict[str, int] | None = None  # сумма stage_counts метода, если они есть


def _holdout_key(method_spec: dict, dev: DevResult, df: pd.DataFrame, split: Split) -> tuple[str, str, str, str]:
    name, fingerprint, dhash = str(method_spec.get("method")), split.fingerprint(), data_hash(df)
    return name, fingerprint, dhash, config_hash(method_spec, dev.frozen, fingerprint, dhash)


def _frozen_mismatch(dev: object, refit: object, path: str = "") -> list[str]:
    """Пути ключей, где frozen dev и переобученного метода различаются (кроме FIT_DEPENDENT_KEYS)."""
    if isinstance(dev, dict) and isinstance(refit, dict):
        out = []
        for key in sorted(set(dev) | set(refit), key=str):
            if key in FIT_DEPENDENT_KEYS:
                continue
            where = f"{path}.{key}" if path else str(key)
            if key not in dev or key not in refit:
                out.append(where)
            else:
                out.extend(_frozen_mismatch(dev[key], refit[key], where))
        return out
    return [] if _canonical(dev) == _canonical(refit) else [path or "<frozen>"]


def check_holdout_lock(method_spec: dict, dev: DevResult, df: pd.DataFrame, split: Split, lock_dir: Path) -> str | None:
    """Сообщение о блокирующих замках метода или None. Ничего не пишет и не обучает."""
    name, fingerprint, dhash, digest = _holdout_key(method_spec, dev, df, split)
    locks = _blocking_locks(Path(lock_dir), digest, name, fingerprint, dhash)
    return _locked_message(name, locks) if locks else None


def prepare_holdout(
    method_spec: dict,
    dev: DevResult,
    df: pd.DataFrame,
    split: Split,
    settings: Settings,
    lock_dir: Path,
    force: bool = False,
) -> PendingHoldout:
    """Проверить замки, обучить метод на всём dev и получить оценки отложенной выборки.

    Ничего не пишет (`lock_dir` не создаётся): сбой здесь не расходует отложенную выборку.
    До оценок сверяет `frozen_state()` переобученного метода с `dev.frozen`: различие в любом
    ключе, кроме `FIT_DEPENDENT_KEYS` (на любой глубине), — отказ с именами ключей. Кандидаты
    `bands` гибрида заменяются полосой, выбранной на dev (`dev.frozen["band"]`).
    """
    by_id = _indexed(df, split)
    name, fingerprint, dhash, digest = _holdout_key(method_spec, dev, df, split)
    locks = _blocking_locks(Path(lock_dir), digest, name, fingerprint, dhash)
    if locks and not force:
        raise HoldoutLockedError(_locked_message(name, locks))

    method = registry.build(_resolve_band(method_spec, dev), settings)
    method.fit(*_part(by_id, split.dev_ids))
    # до оценок: правка промпта или артефакта метода после dev не должна дойти до отложенной выборки
    changed = _frozen_mismatch(dev.frozen, method.frozen_state())
    if changed:
        raise HarnessError(f"замороженное состояние метода {name} изменилось после dev (ключи: {', '.join(changed)}); "
                           "изменённый промпт — новый файл и новый прогон dev")
    texts, y, meta = _part(by_id, split.holdout_ids)
    p = _predict(method, texts, meta)
    _require_finite(p, "на отложенной выборке")
    return PendingHoldout(name, digest, fingerprint, dhash, locks, y, p, method.cost, method.frozen_state(),
                          _add_stages(None, method))


def lock_holdout(pending: PendingHoldout, lock_dir: Path, force: bool = False) -> int:
    """Журнал доступа, запись об override (если force и были замки) и замок со статусом `started`.

    Возвращает число оценок (метод, разбиение, данные), включая эту.
    """
    lock_dir = Path(lock_dir)
    lock_dir.mkdir(parents=True, exist_ok=True)
    if force and pending.locks:
        _append_override(lock_dir, pending.digest, pending.name)
    evaluations = _append_access(lock_dir, pending.name, pending.digest, pending.fingerprint, pending.dhash, force)
    (lock_dir / f"{pending.digest}.lock").write_text(
        _canonical({"config_hash": pending.digest, "method": pending.name, "split_fingerprint": pending.fingerprint,
                    "data_hash": pending.dhash, "status": STATUS_STARTED, "timestamp": _now()}) + "\n",
        encoding="utf-8")
    return evaluations


def score_holdout(
    pending: PendingHoldout,
    dev: DevResult,
    df: pd.DataFrame,
    split: Split,
    beta: float,
    n_boot: int,
    evaluations: int,
) -> HoldoutResult:
    """Интервалы и подгруппы по готовым оценкам.

    Интервалы — групповой бутстреп; группы почти-дублей пересчитываются по всем размеченным
    текстам с порогом `split.params["near_dup_threshold"]` и берутся для строк отложенной выборки.
    """
    by_id = _indexed(df, split)
    y, p = pending.y, pending.p
    threshold_dup = split.params.get("near_dup_threshold", DEFAULT_THRESHOLD)
    all_groups = near_duplicate_groups(df["text"].astype(str).tolist(), threshold=threshold_dup)
    group_of = dict(zip(df["id"].astype(str), all_groups))
    groups = np.array([group_of[i] for i in split.holdout_ids])
    banks = by_id.loc[split.holdout_ids, "banks"].astype(bool).to_numpy()

    def evaluate(mask):
        return _metrics_with_ci(y[mask], p[mask], dev.threshold, groups[mask], beta, n_boot, split.seed)

    everything = np.ones(len(y), dtype=bool)
    metrics = evaluate(everything)
    if pending.stages is not None:
        metrics["stages"] = _stage_shares(pending.stages)
    subgroups = {"banks": evaluate(banks), "other": evaluate(~banks)}
    scores = pd.DataFrame({"id": split.holdout_ids, "score": p})
    return HoldoutResult(scores, metrics, subgroups, pending.cost, pending.digest,
                         pending.frozen, evaluations)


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
    """Обучение на всём dev, оценка отложенной выборки при пороге из dev, интервалы (prepare -> lock -> score)."""
    pending = prepare_holdout(method_spec, dev, df, split, settings, lock_dir, force)
    evaluations = lock_holdout(pending, lock_dir, force)
    return score_holdout(pending, dev, df, split, beta, n_boot, evaluations)
