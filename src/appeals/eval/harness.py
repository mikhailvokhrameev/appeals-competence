"""Dev selection and private final snapshots; holdout restores without fitting.

Every holdout prediction follows an atomic lease and an access-log entry. Scores
and accounting are checkpointed outside git. Interrupted work resumes only under
an identical frozen protocol; explicit overrides retain the historical audit.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from appeals.config import Settings
from appeals.data.load import data_hash
from appeals.data.split import Split
from appeals.eval.bootstrap import group_bootstrap_ci
from appeals.eval.metrics import best_threshold, binary_metrics, pr_auc
from appeals.models import registry
from appeals.models.base import CostLog
from appeals.experiments.protocol import (Reservation, ProtocolError, artifact_identity, runtime_identity, freeze_protocol,
    digest as protocol_digest, atomic_bytes, atomic_json, snapshot_model, restore_model, reserve_holdout,
    grouped_holdout_reserved)

if TYPE_CHECKING:
    from appeals.experiments.exp3 import ThreeWayArtifact

CI_METRICS = ("precision", "recall", "fbeta", "pr_auc")
OVERRIDES_LOG = "overrides.log"
ACCESS_LOG = "holdout_access.log"
STATUS_STARTED = "started"
STATUS_WRITTEN = "results_written"
STATUS_PREDICTIONS = "predictions_saved"
# Ключи frozen_state, зависящие от обучающих данных (на всём dev — другие примеры, чем в фолде)
FIT_DEPENDENT_KEYS = frozenset({"examples_sha", "example_pool_sha", "routing_policy"})


class HarnessError(RuntimeError):
    """Прогон невозможен или метод вернул недопустимые оценки."""


def _score_contract(frozen: dict, spec: dict) -> dict:
    state = dict(frozen)
    kind = state.get("score_kind", "decision" if spec.get("method") == "all_cb" else "uncalibrated_score")
    kind = "decision" if kind == "binary_decision" else kind
    if kind not in {"decision", "uncalibrated_score", "probability"}:
        raise HarnessError(f"недопустимый score_kind: {kind}")
    state["score_kind"] = kind
    return state


def _validate_decisions(scores, kind):
    if kind == "decision" and not np.isin(scores, [0, 1]).all():
        raise HarnessError("двоичное решение должно быть 0 или 1")


class HoldoutLockedError(HarnessError):
    """Отложенная выборка для этой конфигурации уже оценивалась."""


@dataclass
class DevResult:
    oof: pd.DataFrame  # id, repeat, score
    threshold: float | None
    thresholds_by_repeat: list[float]
    dev_metrics: dict
    cost: CostLog
    frozen: dict
    selected_spec: dict = field(default_factory=dict)
    score_kind: str = "uncalibrated_score"
    final_state: dict = field(default_factory=dict)


@dataclass
class HoldoutResult:
    scores: pd.DataFrame  # id, score
    metrics: dict
    subgroups: dict
    cost: CostLog
    config_hash: str = ""
    frozen: dict = field(default_factory=dict)  # frozen_state() метода, обученного на всём dev
    evaluations: int = 0  # оценок отложенной выборки этим методом на этом разбиении и данных, включая эту
    three_way_artifact: ThreeWayArtifact | None = None
    reservation: Reservation | None = None
    forced: bool = False


def _canonical(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def config_hash(method_spec: dict, frozen: dict, split_fingerprint: str, data_hash_value: str) -> str:
    """sha256 канонического JSON: спецификация метода, замороженное состояние, разбиение, данные."""
    payload = {"method_spec": method_spec, "frozen": frozen, "split": split_fingerprint, "data": data_hash_value}
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


def _indexed(df: pd.DataFrame, split: Split, *, dev_only=False) -> pd.DataFrame:
    """Проверить ID разбиения и индексировать данные. Для dev_only достаточно ID dev."""
    by_id = df.set_index(df["id"].astype(str), drop=False)
    required = set(split.dev_ids) if dev_only else set(split.dev_ids) | set(split.holdout_ids)
    missing = len(required - set(by_id.index))
    if missing:
        raise HarnessError(f"разбиение не соответствует данным: {missing} ID разбиения нет в наборе")
    by_id = by_id.loc[split.dev_ids].copy() if dev_only else by_id.copy()
    by_id["group"] = by_id["id"].astype(str).map(split.groups)
    return by_id


def _part(by_id: pd.DataFrame, ids: list[str]) -> tuple[list[str], np.ndarray, pd.DataFrame]:
    rows = by_id.loc[ids]
    meta = rows[["id", "banks", "category", "group"]].reset_index(drop=True)
    return rows["text"].tolist(), rows["label"].astype(int).to_numpy(), meta


def _predict(method, texts: list[str], meta: pd.DataFrame, allow_missing=False) -> np.ndarray:
    from appeals.models.hybrid import Hybrid
    # Идентификаторы нужны только для журнала маршрутизации.
    routing = meta[["id"]] if isinstance(method, Hybrid) else None
    options = {"allow_missing": True} if allow_missing and isinstance(method, Hybrid) else {}
    scores = np.asarray(method.predict_proba(texts, routing, **options), dtype=float)
    if scores.shape != (len(texts),):
        raise HarnessError(f"predict_proba вернул форму {scores.shape}, ожидалась ({len(texts)},)")
    return scores


def _require_finite(scores: np.ndarray, where: str) -> None:
    """NaN (отказ метода) и ±inf недопустимы; в сообщении — только число."""
    if np.any((scores < 0) | (scores > 1)) and np.isfinite(scores).all():
        raise HarnessError(f"{where}: оценки вне [0, 1]")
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


def select_band(dev_results: dict[tuple, DevResult]) -> tuple[float, float]:
    """Legacy band adapter: strict quality, calls, canonical order.

    ``tol`` is retained only for callers of the previous interface; quality loss
    is never allowed. Learned policies replace this adapter in Task 16H.
    """
    if not dev_results:
        raise HarnessError("нет кандидатов полосы гибрида")
    chosen = min(dev_results, key=lambda band: (
        -dev_results[band].dev_metrics["fbeta"],
        dev_results[band].cost.llm_calls,
        _canonical(band)))
    return tuple(map(float, chosen))



def _run_dev_bands(method_spec: dict, df: pd.DataFrame, split: Split, settings: Settings, beta: float) -> DevResult:
    """Прогнать dev для каждой полосы из `bands`, выбрать `select_band`; кандидаты — в `dev_metrics`."""
    raise HarnessError("manual bands are removed; use learned exact_group_oof routing")


def _resolve_band(method_spec: dict, dev: DevResult) -> dict:
    """Спецификация с `bands` -> с полосой `band`, выбранной на dev (`dev.frozen["band"]`)."""
    if dev.selected_spec:
        return dev.selected_spec
    if "bands" not in method_spec:
        return method_spec
    if "band" not in dev.frozen:
        raise HarnessError("в замороженном состоянии dev нет полосы band гибрида: перезапустите --stage dev")
    return {**{k: v for k, v in method_spec.items() if k != "bands"}, "band": dev.frozen["band"]}


def run_dev(method_spec: dict, df: pd.DataFrame, split: Split, settings: Settings, beta: float = 0.5,
            *, freeze_final: bool = True, n_boot: int = 2000, dataset_hash: str | None = None) -> DevResult:
    """OOF-оценки по всем повторам и фолдам, порог и метрики dev.

    `dev_metrics` — pooled OOF-метрики настройки (оптимистичные):
    общий точный порог по повторам с равным весом каждого исходного обращения. `frozen` — `frozen_state()` метода последнего
    фолда (то, что задаётся конфигурацией и одинаково для всех фолдов). Если у метода есть
    `stage_counts` (счётчики этапов с ключом `n`), они суммируются по фолдам и попадают в
    `dev_metrics["stages"]` долями `{k}_share`.

    Спецификация с `bands` (кандидаты полосы гибрида) прогоняется для каждой полосы; возвращается
    результат полосы, выбранной `select_band` (она во `frozen["band"]`), а все кандидаты
    `{band, fbeta, llm_share}` — в `dev_metrics["band_candidates"]`.
    """
    if "bands" in method_spec:
        return _run_dev_bands(method_spec, df, split, settings, beta)
    _validate_dev_split(split)
    by_id = _indexed(df, split, dev_only=dataset_hash is not None)
    rows, cost, method, stages = [], CostLog(), None, None
    reference_frozen = None
    from appeals.experiments.execution import planned, train_model
    fold_number = 0
    for rep, rep_folds in enumerate(split.folds):
        for train_ids, val_ids in rep_folds:
            fold_key = f'fold-{fold_number}'
            fold_number += 1
            method = train_model(fold_key + '/fit', method_spec, settings, _part(by_id, train_ids))
            texts, _, meta = _part(by_id, val_ids)
            scores = planned(fold_key + "/val", "predict", len(texts), _predict, method, texts, meta)
            frozen = _score_contract(method.frozen_state(), method_spec)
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
    y = labels.loc[oof["id"]].to_numpy()
    p = oof["score"].to_numpy()
    score_kind = _score_contract(method.frozen_state(), method_spec)["score_kind"]
    _validate_decisions(p, score_kind)
    threshold = None if score_kind == "decision" else best_threshold(y, p, beta)
    thresholds = [] if threshold is None else [threshold] * len(per_repeat)
    decisions = p.astype(int) if threshold is None else p >= threshold
    dev_metrics = binary_metrics(y, decisions, beta)
    dev_metrics["average_precision"] = _safe_pr_auc(y, p)
    dev_metrics["estimate_kind"] = "optimistic_tuning_oof"
    dev_metrics["n_original"] = len(split.dev_ids)
    if stages is not None:
        dev_metrics["stages"] = _stage_shares(stages)
    result = DevResult(oof, threshold, thresholds, dev_metrics, cost,
                     {**method.frozen_state(), "score_kind": score_kind},
                     registry.resolve_spec(method_spec), score_kind)
    return finalize_dev(method_spec, result, df, split, settings, beta, n_boot, dataset_hash=dataset_hash) if freeze_final else result


def evaluation_protocol(beta, n_boot, seed):
    if not np.isfinite(beta) or beta <= 0 or isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot < 1:
        raise HarnessError('invalid evaluation protocol')
    return {'beta': float(beta), 'n_boot': n_boot, 'seed': seed,
            'resampling': 'original_group_bootstrap', 'ci_level': .95}


def validate_evaluation(dev, beta, n_boot, seed):
    if not dev.final_state:
        raise HarnessError('legacy dev has no frozen evaluation protocol; repeat dev')
    seal = json.loads((Path(dev.final_state['directory']) / 'protocol.json').read_text())
    frozen = seal['config'].get('evaluation')
    if frozen is None or protocol_digest({k: v for k, v in seal.items() if k != 'protocol_hash'}) != dev.final_state['protocol_hash']:
        raise HarnessError('frozen evaluation integrity failure')
    current = evaluation_protocol(frozen['beta'] if beta is None else beta,
                                  frozen['n_boot'] if n_boot is None else n_boot, seed)
    if current != frozen:
        raise HarnessError('evaluation protocol changed after dev; repeat dev')
    return frozen


def complete_holdout(result, lock_dir, *, published):
    """Update both statuses under the active lease; only a successful writer marks publication."""
    if result.reservation is None or result.reservation.stream.closed:
        raise HarnessError('publication requires the active holdout lease')
    status = STATUS_WRITTEN if published else STATUS_PREDICTIONS
    set_lock_status(lock_dir, result.config_hash, status)
    result.reservation.finish(status)


def _private_identity(spec, settings):
    from appeals.models.registry import uses_llm
    identity = {"runtime": runtime_identity(), "resolved": registry.resolve_spec(spec),
                "fake": settings.fake_backends}
    from appeals.models.registry import REPO_ROOT
    external = {}
    def collect_files(obj, path=''):
        if not isinstance(obj, dict):
            return
        for key, value in obj.items():
            where = f'{path}.{key}'
            if key in {'prompt', 'verify_prompt'}:
                if value is not None:
                    location = Path(value)
                    if not location.is_absolute():
                        location = REPO_ROOT / location
                    external[where] = artifact_identity(location)
            elif isinstance(value, dict):
                collect_files(value, where)
    collect_files(registry.resolve_spec(spec))
    identity['external_files'] = external
    def has_encoder(obj):
        return isinstance(obj, dict) and (
            obj.get("method") == "encoder_lr" or obj.get("example_selection") == "nearest"
            or any(has_encoder(v) for v in obj.values())
        )
    if has_encoder(spec) and not settings.fake_backends:
        identity["encoder"] = artifact_identity(Path(settings.embedder_path))
        from appeals.models.embeddings import Embedder
        import inspect
        identity['embedder_defaults'] = {k: p.default for k, p in inspect.signature(Embedder).parameters.items()
                                         if k not in {'backend'} and p.default is not inspect.Parameter.empty}
    if uses_llm(spec) and not settings.fake_backends:
        identity["llm"] = {"endpoint": settings.llm_base_url, "model": settings.llm_model,
                           "deployment_version": settings.llm_deployment_version,
                           "deployment_version_source": "operator_declared_unverified",
                           "tokenizer_identity": "unavailable_from_server",
                           "reproducibility_limitation":
                           "No verified immutable server identity; model/version names do not prove weights or tokenizer."}
    return identity


def _reset_accounting(model):
    for key, value in vars(model).items():
        if isinstance(value, CostLog):
            setattr(model, key, CostLog())
        elif key == 'stage_counts':
            setattr(model, key, dict.fromkeys(value, 0))
        elif hasattr(value, 'predict_proba') and hasattr(value, 'fit'):
            _reset_accounting(value)


def _restore_accounting(model, cost):
    _reset_accounting(model)
    if 'cost' in vars(model):
        model.cost = CostLog(**cost)
    elif 'training_cost' in vars(model):
        model.training_cost = CostLog(**cost)
    else:
        raise HarnessError('unsupported frozen cost accounting')


def _policy_inputs(model, dev, df, split):
    from appeals.experiments.exp3 import _scores
    labels = _indexed(df, split, dev_only=True).loc[split.dev_ids, 'label'].to_numpy()
    if hasattr(model, 'oof_stage_scores'):
        scores = model.oof_stage_scores
        kind = 'stage_score'
    else:
        scores = dev.oof.groupby('id').score.mean().loc[split.dev_ids].to_numpy()
        kind = dev.score_kind
    scores = _scores(scores)
    if kind == 'decision' or len(scores) != len(labels) or not np.isin(labels, [0, 1]).all():
        raise HarnessError('exp3 requires aligned finite stage scores and binary labels')
    return labels, scores, kind


def _fit_policy_inputs(inputs, scenarios, execute=None):
    from appeals.experiments.exp3 import fit_three_way
    from appeals.experiments.execution import planned
    labels, scores, kind = inputs
    policies = []
    for j, scenario in enumerate(scenarios):
        if execute is None:
            policy = fit_three_way(labels, scores, score_kind=kind, **scenario)
        else:
            policy = execute(planned, str(j), "policy_optimization", len(labels), fit_three_way,
                             labels, scores, score_kind=kind, **scenario)
        policies.append(policy.to_dict())
    return policies


def _fit_three_way_policies(model, dev, df, split, scenarios):
    return _fit_policy_inputs(_policy_inputs(model, dev, df, split), scenarios) if scenarios else []


def finalize_dev(spec, dev, df, split, settings, beta, n_boot=2000, *, three_way_scenarios=(), dataset_hash=None):
    """Fit final components on dev and seal the full dataset identity.

    A dev-only frame requires the full dataset hash computed at split acquisition.
    """
    if dev.final_state and (Path(dev.final_state['directory'])/'holdout-opened.json').exists():
        raise HoldoutLockedError('cannot retrain/freeze policies after holdout reservation')
    if dev.final_state:
        previous=json.loads((Path(dev.final_state['directory'])/'protocol.json').read_text())
        if 'experiment' in previous['config'] or 'context' in dev.final_state:
            raise HarnessError('bound research context requires bind_three_way_policies; refinalize rejected')
    selected = _resolve_band(spec, dev)
    identity = _private_identity(selected, settings)
    from appeals.experiments.execution import train_model
    model = train_model('refit', selected, settings,
                        _part(_indexed(df, split, dev_only=dataset_hash is not None), split.dev_ids))
    final_frozen = _score_contract(model.frozen_state(), selected)
    if _frozen_mismatch(dev.frozen, final_frozen):
        raise HarnessError("final state differs from dev contract; repeat dev")
    policies=_fit_three_way_policies(model,dev,df,split,three_way_scenarios)
    # Reset inference accounting: training/OOF costs must not enter holdout costs.
    _reset_accounting(model)
    blob = snapshot_model(model)
    seal = freeze_protocol({"spec": spec, "selected": selected, "beta": beta,
                            "data": dataset_hash if dataset_hash is not None else data_hash(df), "split": split.fingerprint(),
                            "evaluation": evaluation_protocol(beta, n_boot, split.seed),
                            "scenarios": list(three_way_scenarios)},
                           {"threshold": dev.threshold, "frozen": final_frozen, "three_way": policies},
                           {"identity": identity, "snapshot_sha256": hashlib.sha256(blob).hexdigest()})
    directory = settings.data_dir / "frozen" / seal["protocol_hash"]
    atomic_bytes(directory / "model.pkl", blob)
    atomic_json(directory / "protocol.json", seal)
    dev.final_state = {"directory": str(directory), "protocol_hash": seal["protocol_hash"],
                       "identity": identity, "snapshot_sha256": seal["artifacts"]["snapshot_sha256"]}
    return dev


def bind_three_way_policies(spec, dev, df, split, settings, scenarios, *, lock_dir, beta=None, n_boot=None):
    return bind_three_way_policy_batch([(spec, dev, scenarios)], df, split, settings,
                                       lock_dir=lock_dir, beta=beta, n_boot=n_boot)[0]


@contextmanager
def _freeze_lock(settings):
    root = settings.data_dir / "frozen"
    root.mkdir(parents=True, exist_ok=True)
    fd = os.open(root, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def bind_three_way_policy_batch(items, df, split, settings, *, lock_dir, beta=None, n_boot=None):
    """Admit the entire sealed method roster before fitting any scenario."""
    with _freeze_lock(settings):
        return _bind_policy_batch(items, df, split, settings, lock_dir, beta, n_boot)


def _bind_policy_batch(items, df, split, settings, lock_dir, beta, n_boot):
    from appeals.experiments.budget import stage_graph, stage_runner
    from appeals.experiments.execution import BudgetError

    entries = []
    for spec, dev, scenarios in items:
        old, seal = _check_policy_binding(spec, dev, df, split, lock_dir, beta, n_boot)
        entries.append((spec, dev, list(scenarios), old, seal))
    if not entries:
        raise BudgetError("exp3: empty method roster")
    names = [spec["method"] for spec, *_ in entries]
    if len(set(names)) != len(names):
        raise BudgetError("exp3: repeated method")
    declarations = [seal["config"].get("experiment", {}).get("declared_protocol")
                    for *_, seal in entries]
    declared = declarations[0]
    if any(other != declared for other in declarations[1:]):
        raise BudgetError("exp3: method protocols differ")
    runners = {}
    if declared is not None:
        lock_root = Path(lock_dir)
        fingerprint = split.fingerprint()
        dhash = data_hash(df)
        reservation_key = protocol_digest([dhash, fingerprint])
        access_log = lock_root / ACCESS_LOG
        prior_access = access_log.is_file() and any(
            line.split("\t")[3:5] == [fingerprint, dhash]
            for line in access_log.read_text(encoding="utf-8").splitlines()
        )
        prior_lock = any(
            (info.get("split_fingerprint"), info.get("data_hash")) == (fingerprint, dhash)
            for info in map(_read_lock, lock_root.glob("*.lock"))
        )
        prior_reservation = any(
            directory.is_dir() for directory in (lock_root / "reservations").glob(f"*/{reservation_key}")
        )
        if prior_access or prior_lock or prior_reservation:
            raise HoldoutLockedError("exp3: cannot freeze policies after common holdout access")
        contract = declared.get("three_outcomes", {})
        roster = contract.get("methods")
        if not isinstance(roster, list) or sorted(roster) != sorted(names):
            raise BudgetError("exp3: complete declared three_outcomes.methods roster required for stage budget")
        sealed = contract.get("scenarios")
        per_method = sealed if isinstance(sealed, dict) else dict.fromkeys(names, sealed)
        if set(per_method) != set(names) or any(not isinstance(v, list) or not v for v in per_method.values()):
            raise BudgetError("exp3: complete sealed scenarios required for stage budget")
        supplied = {spec["method"]: cases for spec, _, cases, *_ in entries}
        if protocol_digest(per_method) != protocol_digest(supplied):
            raise BudgetError("exp3: supplied scenarios differ from complete sealed stage budget")
        nodes = stage_graph(declared, [], stage="exp3", settings=settings, n_dev=len(split.dev_ids),
                            n_holdout=len(split.holdout_ids),
                            grids={spec["method"]: [dev.selected_spec] for spec, dev, *_ in entries},
                            scenarios=per_method)
        entries = [(spec, dev, per_method[spec["method"]], old, seal)
                   for spec, dev, _, old, seal in entries]
        for name in names:
            runners[name] = stage_runner(nodes, protocol=declared, settings=settings, stage="exp3",
                                         root="exp3/" + name)
    # Validate every scenario, snapshot and score matrix before any optimization.
    prepared = []
    for spec, dev, cases, old, seal in entries:
        for case in cases:
            if (not isinstance(case, dict) or set(case) != {"x", "y_max", "basis"}
                    or not isinstance(case["basis"], str) or not case["basis"].strip()
                    or any(type(case[k]) not in (float, int) or not 0 <= case[k] <= 1
                           for k in ("x", "y_max"))):
                raise HarnessError("exp3: invalid scenario parameters")
        model = _restore_final(spec, dev, df, split, settings)
        inputs = _policy_inputs(model, dev, df, split) if cases else None
        snapshot = (old / "model.pkl").read_bytes()
        if hashlib.sha256(snapshot).hexdigest() != seal["artifacts"]["snapshot_sha256"]:
            raise HarnessError("frozen model integrity failure")
        prepared.append((spec, dev, cases, snapshot, seal, inputs))
    if all(seal["config"].get("scenarios") == cases and
           len(seal["selection"].get("three_way", [])) == len(cases)
           for _, _, cases, _, seal, _ in prepared):
        return [dev for _, dev, *_ in prepared]
    return _publish_policy_batch(prepared, runners, df, split, settings)


def _publish_policy_batch(prepared, runners, df, split, settings):
    """Commit all seals with one directory rename; replay a completed batch without fitting."""
    root = settings.data_dir / "frozen"
    key = {spec["method"]: [seal["protocol_hash"], cases]
           for spec, _, cases, _, seal, _ in prepared}
    target = root / ("policies-" + protocol_digest(key))
    for _, dev, _, _, seal, _ in prepared:
        successor = _published_successor(root, dev.final_state)
        if successor is not None and successor.parent != target:
            raise HarnessError("exp3 source snapshot superseded by another policy batch")
    if not target.exists():
        with TemporaryDirectory(dir=root) as temp:
            staging = Path(temp) / "batch"
            manifest = {}
            for spec, _, cases, snapshot, seal, inputs in prepared:
                name = spec["method"]
                policies = _fit_policy_inputs(inputs, cases, runners.get(name)) if cases else []
                extended = freeze_protocol({**seal["config"], "scenarios": cases},
                                           {**seal["selection"], "three_way": policies}, seal["artifacts"])
                digest = extended["protocol_hash"]
                atomic_bytes(staging / digest / "model.pkl", snapshot)
                atomic_json(staging / digest / "protocol.json", extended)
                manifest[name] = digest
            sources = {seal["protocol_hash"]: manifest[spec["method"]]
                       for spec, _, _, _, seal, _ in prepared}
            atomic_json(staging / "sources.json", sources)
            atomic_json(staging / "manifest.json", manifest)
            staging.rename(target)
    else:
        manifest = json.loads((target / "manifest.json").read_text())
        for spec, dev, cases, _, seal, _ in prepared:
            digest = manifest[spec["method"]]
            directory = target / digest
            cached = json.loads((directory / "protocol.json").read_text())
            if (cached["config"] != {**seal["config"], "scenarios": cases}
                    or cached["artifacts"] != seal["artifacts"]):
                raise HarnessError("exp3 batch does not match source snapshot or scenarios")
            state = {**dev.final_state, "directory": str(directory), "protocol_hash": digest}
            _restore_final(spec, replace(dev, final_state=state), df, split, settings)
    for spec, dev, *_ in prepared:
        digest = manifest[spec["method"]]
        dev.final_state.update(directory=str(target / digest), protocol_hash=digest)
    return [dev for _, dev, *_ in prepared]


def _legacy_policy_successors(root: Path) -> dict[str, Path] | None:
    """Validate the archival directions together with the published source indexes."""
    root = root.resolve()
    recovery = root / "legacy-policy-sources.json"
    if not recovery.exists() and not recovery.is_symlink():
        return None

    def unique_object(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError
        return result

    def read(path):
        if path.resolve() != path:
            raise ValueError
        return json.loads(path.read_text(), object_pairs_hook=unique_object)

    def checked_hash(value):
        if (not isinstance(value, str) or len(value) != 64
                or any(char not in "0123456789abcdef" for char in value)):
            raise ValueError
        return value

    def checked_seal(directory, digest, method):
        seal = read(directory / "protocol.json")
        if (seal.pop("protocol_hash") != digest or protocol_digest(seal) != digest
                or seal["config"]["spec"]["method"] != method):
            raise ValueError
        return seal

    def immutable_fields(seal):
        return {**seal, "config": {k: v for k, v in seal["config"].items() if k != "scenarios"},
                "selection": {k: v for k, v in seal["selection"].items() if k != "three_way"}}

    try:
        indexes = read(recovery)
        if not isinstance(indexes, dict):
            raise ValueError
        outputs = {}
        batches = []
        legacy_names = set()
        for batch in root.glob("policies-*"):
            source_index = batch / "sources.json"
            legacy = not source_index.exists() and not source_index.is_symlink()
            if legacy:
                legacy_names.add(batch.name)
            manifest = read(batch / "manifest.json")
            methods = {checked_hash(value): name for name, value in manifest.items()}
            if not methods or len(methods) != len(manifest):
                raise ValueError
            for digest in methods:
                outputs.setdefault(digest, []).append(batch / digest)
            edges = indexes[batch.name] if legacy else read(source_index)
            if len(edges) != len(methods) or set(edges.values()) != set(methods):
                raise ValueError
            batches.append((batch, legacy, methods, edges))
        if set(indexes) != legacy_names:
            raise ValueError

        successors = {}
        for batch, legacy, methods, edges in batches:
            publication = {}
            for source, output in edges.items():
                checked_hash(source)
                target = batch / output
                method = methods[output]
                target_seal = checked_seal(target, output, method)
                publication[method] = [source, target_seal["config"]["scenarios"]]

                candidates = [directory for directory in outputs.get(source, ()) if directory != target]
                base = root / source
                if (base / "protocol.json").is_file():
                    candidates.append(base)
                if not candidates or (legacy and len(candidates) != 1):
                    raise ValueError
                expected = immutable_fields(target_seal)
                if any(immutable_fields(checked_seal(directory, source, method)) != expected
                       for directory in candidates):
                    raise ValueError

                # An atomic batch may also carry an unchanged member forward.
                if source != output:
                    if source in successors:
                        raise ValueError
                    successors[source] = target
            if batch.name != "policies-" + protocol_digest(publication):
                raise ValueError

        visited = set()
        for start in successors:
            path = set()
            while start in successors and start not in visited:
                if start in path:
                    raise ValueError
                path.add(start)
                start = successors[start].name
            visited.update(path)
        return successors
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError):
        raise HarnessError("invalid legacy policy lineage") from None


def _published_successor(root, state):
    # The source index becomes visible in the same rename as the entire batch.
    source_hash = state["protocol_hash"]
    verified = _legacy_policy_successors(root)
    if verified is not None:
        return verified.get(source_hash)
    source = None
    indexed_batch = (Path(state["directory"]).parent / "sources.json").exists()
    for manifest in root.glob("policies-*/manifest.json"):
        index = manifest.parent / "sources.json"
        if index.exists():
            successor = json.loads(index.read_text()).get(source_hash)
            if successor is not None and successor != source_hash:
                return index.parent / successor
            continue
        # An indexed batch was published after all legacy batches.
        if indexed_batch:
            continue
        # Older batches recorded only output hashes. Match all immutable fields.
        if source is None:
            source = json.loads((Path(state["directory"]) / "protocol.json").read_text())
        name = source["config"]["spec"]["method"]
        successor = json.loads(manifest.read_text()).get(name)
        if successor is None or successor == source_hash:
            continue
        directory = manifest.parent / successor
        candidate = json.loads((directory / "protocol.json").read_text())
        if (candidate["artifacts"] == source["artifacts"]
                and candidate["config"] == {**source["config"], "scenarios": candidate["config"]["scenarios"]}
                and candidate["selection"] == {**source["selection"], "three_way": candidate["selection"]["three_way"]}):
            return directory
    return None


def _check_policy_binding(spec, dev, df, split, lock_dir, beta, n_boot):
    name, fingerprint, dhash, key = _holdout_key(spec,dev,df,split)
    if grouped_holdout_reserved(lock_dir, dhash, fingerprint):
        raise HoldoutLockedError('cannot train policies after common holdout reservation')
    if _blocking_locks(Path(lock_dir),key,name,fingerprint,dhash):
        raise HoldoutLockedError('cannot train policies after holdout access')
    old=Path(dev.final_state['directory'])
    reservation = Path(lock_dir) / "reservations" / name / protocol_digest([dhash, fingerprint])
    if ((old/"holdout-opened.json").exists() or (reservation/"reservation.json").exists()
            or (reservation/"access.jsonl").exists()):
        raise HoldoutLockedError('cannot train policies after holdout reservation')
    seal=json.loads((old/'protocol.json').read_text())
    evaluation=seal['config']['evaluation']
    if ((beta is not None and beta!=evaluation['beta']) or
            (n_boot is not None and n_boot!=evaluation['n_boot'])):
        raise HarnessError('cannot change frozen evaluation while adding policies')
    return old, seal


def bind_dev_protocol(dev, context, selection_results):
    """Seal the declared experiment/search context after choosing the winner; no refit."""
    old = Path(dev.final_state['directory'])
    if (old/'holdout-opened.json').exists():
        raise HoldoutLockedError('cannot reseal protocol after holdout reservation')
    seal = json.loads((old / 'protocol.json').read_text())
    evaluation = evaluation_protocol(seal['config']['beta'],
                                     context.get('bootstrap', {}).get('n_boot', 2000),
                                     seal['config']['evaluation']['seed'])
    from appeals.experiments.protocol import comparison_protocol
    seal = freeze_protocol({**seal['config'], 'experiment': context, 'evaluation': evaluation,
                            'comparison': comparison_protocol(context)},
                           {**seal['selection'], 'selection_results': selection_results}, seal['artifacts'])
    directory = old.parent / seal['protocol_hash']
    atomic_bytes(directory / 'model.pkl', (old / 'model.pkl').read_bytes())
    atomic_json(directory / 'protocol.json', seal)
    dev.final_state.update(directory=str(directory), protocol_hash=seal['protocol_hash'], context=context)
    return seal


def _restore_final(spec, dev, df, split, settings):
    if not dev.final_state:
        raise HarnessError("legacy dev has no frozen final artifacts; repeat --stage dev (no migration)")
    state = dev.final_state
    if protocol_digest(state['identity']) != protocol_digest(_private_identity(_resolve_band(spec, dev), settings)):
        raise HarnessError("frozen runtime/artifact identity changed; repeat --stage dev")
    directory = Path(state['directory'])
    seal = json.loads((directory / 'protocol.json').read_text())
    if (seal['runtime'] != runtime_identity() or protocol_digest(seal['artifacts']['identity']) != protocol_digest(state['identity'])
            or seal['artifacts']['snapshot_sha256'] != state['snapshot_sha256']):
        raise HarnessError('frozen seal integrity/identity failure; repeat dev')
    unhashed = {k: v for k, v in seal.items() if k != 'protocol_hash'}
    if protocol_digest(unhashed) != state['protocol_hash'] or seal['protocol_hash'] != state['protocol_hash']:
        raise HarnessError('frozen protocol integrity failure')
    if (protocol_digest(seal['config']['selected']) != protocol_digest(_resolve_band(spec, dev)) or seal['config']['data'] != data_hash(df)
            or seal['config']['split'] != split.fingerprint()
            or seal['selection']['threshold'] != dev.threshold):
        raise HarnessError('frozen protocol no longer matches dev')
    if ('experiment' in seal['config'] or 'context' in state):
        if protocol_digest(seal['config'].get('experiment'))!=protocol_digest(state.get('context')):
            raise HarnessError('frozen experiment context no longer matches dev')
    blob = (directory / 'model.pkl').read_bytes()
    if hashlib.sha256(blob).hexdigest() != state['snapshot_sha256']:
        raise HarnessError('frozen model integrity failure')
    model = restore_model(blob, settings)
    frozen = _score_contract(model.frozen_state(), spec)
    changed_final = _frozen_mismatch(seal['selection']['frozen'], frozen, allow_fit=False)
    if changed_final:
        raise HarnessError('frozen final state changed after dev: ' + ', '.join(changed_final))
    changed = _frozen_mismatch(_score_contract(dev.frozen, spec), frozen)
    if changed:
        raise HarnessError('frozen state changed after dev: ' + ', '.join(changed))
    return model


def _stats(y: np.ndarray, p: np.ndarray, yhat: np.ndarray, beta: float):
    """Precision определена при TP+FP>0; recall при TP+FN>0; Fβ — по счётчикам."""

    def metric(name):
        def stat(idx):
            if name == "recall" and y[idx].sum() == 0:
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
    yhat = p.astype(int) if threshold is None else (p >= threshold).astype(int)
    out: dict = binary_metrics(y, yhat, beta)
    out["n"], out["n_pos"] = int(len(y)), int(y.sum())
    counts = out['confusion_counts']
    denominators = {
        'precision': (counts['tp'] + counts['fp'], 'TP + FP'),
        'recall': (counts['tp'] + counts['fn'], 'TP + FN'),
        'fbeta': ((1 + beta**2) * counts['tp'] + counts['fp'] + beta**2 * counts['fn'],
                  '(1+beta^2)*TP + FP + beta^2*FN'),
        'pr_auc': (int(y.sum()), 'number of positive labels (AP normalization)'),
    }
    if len(y) == 0:
        names = ('precision', 'recall', 'fbeta', 'average_precision')
        out.update({name: [float('nan')] * 3 for name in names})
        out['n_boot_valid'] = dict.fromkeys(names, 0)
        out['n_groups'] = 0
        out['attainable_working_points'] = 0
        out['interval_diagnostics'] = {name: dict(n_groups=0, n_valid=0, n_requested=n_boot,
            denominator=0, denominator_definition=denominators['pr_auc' if name == 'average_precision' else name][1],
            confusion_counts=dict(counts), degenerate=False, population_quality_guarantee=False) for name in names}
        return out
    out["n_boot_valid"] = {}
    out["interval_diagnostics"] = {}
    out["n_groups"] = int(len(np.unique(groups)))
    out["attainable_working_points"] = int(len(np.unique(p)) + 1)
    for name, stat in _stats(y, p, yhat, beta).items():
        est, lo, hi, n_valid = group_bootstrap_ci(stat, len(y), groups, n_boot=n_boot, seed=seed,
                                                  return_n_valid=True)
        out[name] = [est, lo, hi]
        out["n_boot_valid"][name] = n_valid
        out["interval_diagnostics"][name] = {
            "n_groups": out["n_groups"], "n_valid": n_valid, "n_requested": n_boot,
            "denominator": denominators[name][0],
            "denominator_definition": denominators[name][1],
            "confusion_counts": dict(counts),
            "degenerate": bool(np.isfinite(lo) and lo == hi),
            "population_quality_guarantee": False,
        }
    out["average_precision"] = out.pop("pr_auc")
    out["n_boot_valid"]["average_precision"] = out["n_boot_valid"].pop("pr_auc")
    out["interval_diagnostics"]["average_precision"] = out["interval_diagnostics"].pop("pr_auc")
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
            "повтор — только с --force и записью причины в журнале экспериментов")


def set_lock_status(lock_dir: Path, digest: str, status: str) -> None:
    """Обновить статус замка `<digest>.lock` (например, `results_written` после записи агрегатов)."""
    path = Path(lock_dir) / f"{digest}.lock"
    info = _read_lock(path)
    info.update(status=status, status_time=_now())
    path.write_text(_canonical(info) + "\n", encoding="utf-8")


@dataclass
class PendingHoldout:
    """Frozen method predictions with an active private reservation and checkpoint."""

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
    three_way_artifact: ThreeWayArtifact | None = None
    reservation: Reservation = field(kw_only=True)
    evaluations: int = field(kw_only=True)
    forced: bool = field(kw_only=True)
    evaluation: dict = field(kw_only=True)
    routing: dict = field(default_factory=dict)

    @property
    def reservation_directory(self) -> Path:
        return self.reservation.directory


def _holdout_key(method_spec: dict, dev: DevResult, df: pd.DataFrame, split: Split) -> tuple[str, str, str, str]:
    name, fingerprint, dhash = str(method_spec.get("method")), split.fingerprint(), data_hash(df)
    return name, fingerprint, dhash, config_hash(method_spec, dev.frozen, fingerprint, dhash)


def _frozen_mismatch(dev: object, refit: object, path: str = "", *, allow_fit=True) -> list[str]:
    """Пути ключей, где frozen dev и переобученного метода различаются (кроме FIT_DEPENDENT_KEYS)."""
    if isinstance(dev, dict) and isinstance(refit, dict):
        out = []
        for key in sorted(set(dev) | set(refit), key=str):
            if allow_fit and key in FIT_DEPENDENT_KEYS:
                continue
            where = f"{path}.{key}" if path else str(key)
            if key not in dev or key not in refit:
                out.append(where)
            else:
                out.extend(_frozen_mismatch(dev[key], refit[key], where, allow_fit=allow_fit))
        return out
    return [] if _canonical(dev) == _canonical(refit) else [path or "<frozen>"]


def _has_matching_reservation(lock_dir, name, fingerprint, dhash, dev, *, recover_saved=False):
    if not dev.final_state:
        return False
    path = (Path(lock_dir) / 'reservations' / name /
            protocol_digest([dhash, fingerprint]) / 'reservation.json')
    state = _read_lock(path)
    return (state.get('protocol_hash') == dev.final_state['protocol_hash'] and
            state.get('status') in ({'started', 'predicted', 'failed'} |
                                    ({STATUS_PREDICTIONS} if recover_saved else set())))


def check_holdout_lock(method_spec: dict, dev: DevResult, df: pd.DataFrame, split: Split, lock_dir: Path) -> str | None:
    """Сообщение о блокирующих замках метода или None. Ничего не пишет и не обучает."""
    name, fingerprint, dhash, digest = _holdout_key(method_spec, dev, df, split)
    if grouped_holdout_reserved(lock_dir, dhash, fingerprint):
        return f'holdout для метода {name} зарезервирован общим проходом'
    locks = _blocking_locks(Path(lock_dir), digest, name, fingerprint, dhash)
    resumable = _has_matching_reservation(lock_dir, name, fingerprint, dhash, dev)
    return _locked_message(name, locks) if locks and not resumable else None


def _validate_holdout_protocol(dev, split, settings, beta, n_boot):
    if dev.final_state and _published_successor(settings.data_dir / "frozen", dev.final_state):
        raise HarnessError("frozen snapshot superseded by a published policy batch")
    return validate_evaluation(dev, beta, n_boot, split.seed)


def preflight_holdout_sources(sources, df, split, settings, *, beta, n_boot):
    """Check the full source roster under the publication lock before any access."""
    with _freeze_lock(settings):
        for spec, dev in sources:
            _restore_final(spec, dev, df, split, settings)
            _validate_holdout_protocol(dev, split, settings, beta, n_boot)


def prepare_holdout(
    method_spec: dict,
    dev: DevResult,
    df: pd.DataFrame,
    split: Split,
    settings: Settings,
    lock_dir: Path,
    force: bool = False,
    *, beta: float | None = None, n_boot: int | None = None, recover_saved: bool = False,
) -> PendingHoldout:
    """Restore the final model, reserve first, then predict with private checkpoints."""
    reservation = None
    try:
        with _freeze_lock(settings):
            evaluation = _validate_holdout_protocol(dev, split, settings, beta, n_boot)
            by_id = _indexed(df, split)
            name, fingerprint, dhash, digest = _holdout_key(method_spec, dev, df, split)
            if grouped_holdout_reserved(lock_dir, dhash, fingerprint):
                raise HoldoutLockedError(f'holdout для метода {name} зарезервирован общим проходом')
            locks = _blocking_locks(Path(lock_dir), digest, name, fingerprint, dhash)
            if locks and not force:
                if not _has_matching_reservation(lock_dir, name, fingerprint, dhash, dev, recover_saved=recover_saved):
                    raise HoldoutLockedError(_locked_message(name, locks))

            method = _restore_final(method_spec, dev, df, split, settings)
            frozen = _score_contract(method.frozen_state(), method_spec)
            from appeals.experiments.exp3 import ThreeWayPolicy, predict_frozen_three_way, routing_counts
            seal_directory=Path(dev.final_state['directory'])
            seal=json.loads((seal_directory/'protocol.json').read_text())
            policies=[ThreeWayPolicy(**raw) for raw in seal['selection'].get('three_way',[])]
            from appeals.experiments.execution import planned
            def direct(function, *args, **kwargs):
                return function(*args, **kwargs)
            binary_execute = extra_execute = direct
            declared = seal['config'].get('experiment', {}).get('declared_protocol')
            if declared is not None and seal['config']['experiment'].get('selection_space'):
                from appeals.experiments.budget import stage_graph, stage_runner
                inputs = dict(grids={name: [dev.selected_spec]}, n_holdout=len(split.holdout_ids))
                nodes = stage_graph(declared, [], stage="holdout", settings=settings, **inputs)
                binary_execute = stage_runner(nodes, protocol=declared, settings=settings, stage="holdout", root="holdout")
                if policies:
                    nodes = stage_graph(declared, [], stage="exp3", settings=settings, **inputs,
                                        n_dev=len(split.dev_ids), scenarios={name: seal["config"]["scenarios"]})
                    extra_execute = stage_runner(nodes, protocol=declared, settings=settings, stage="exp3", root="exp3/" + name)
            target_dir = Path(lock_dir) / "reservations" / name
            try:
                reservation = reserve_holdout(dev.final_state['protocol_hash'], dhash, fingerprint, target_dir, force=force, recover_saved=recover_saved)
            except ProtocolError as exc:
                raise HoldoutLockedError(str(exc)) from None
            binding={'protocol_hash':dev.final_state['protocol_hash'],'data_hash':dhash,
                     'split_hash':fingerprint,'snapshot_sha256':seal['artifacts']['snapshot_sha256'],
                     'row_ids':list(split.holdout_ids)}
            if reservation.state.get('binding',binding)!=binding:
                raise HarnessError('reservation row/model binding changed')
            reservation.state.update(binding=binding,row_ids=list(split.holdout_ids))
            atomic_json(reservation.directory/'reservation.json',reservation.state)
            atomic_json(seal_directory/'holdout-opened.json',{'protocol_hash':dev.final_state['protocol_hash']})
            texts, y, meta = _part(by_id, split.holdout_ids)
            checkpoint = reservation.directory / 'scores.json'
            Path(lock_dir).mkdir(parents=True, exist_ok=True)
            if reservation.state["forced"] and locks and not reservation.resumed:
                _append_override(Path(lock_dir), digest, name)
            evaluations = _append_access(Path(lock_dir), name, digest, fingerprint, dhash, reservation.state["forced"])
            atomic_json(Path(lock_dir) / f'{digest}.lock',
                        {'config_hash': digest, 'method': name, 'split_fingerprint': fingerprint,
                         'data_hash': dhash, 'protocol_hash': dev.final_state['protocol_hash'],
                         'status': STATUS_STARTED, 'timestamp': _now()})
        stored = json.loads(checkpoint.read_text()) if checkpoint.exists() else {}
        saved = stored.get('scores', [])
        three_way_rows=stored.get('three_way',[])
        if stored and policies:
            if (stored.get('binding')!=binding or protocol_digest(stored)!=reservation.state.get('checkpoint_hash')
                    or [r['id'] for r in three_way_rows]!=list(split.holdout_ids[:len(saved)])):
                raise HarnessError('three-way checkpoint binding/order/checksum mismatch')
        if stored:
            _restore_accounting(method, stored['cost'])
            if stored.get('stages') is not None:
                method.stage_counts = stored['stages']
        restored = np.asarray(saved, dtype=float)
        if policies:
            restored = restored[~np.isnan(restored)]
        _require_finite(restored, 'checkpoint')
        _validate_decisions(restored, frozen['score_kind'])
        if len(saved) > len(texts):
            raise HarnessError('invalid holdout checkpoint')
        if reservation.state.get('recovery_only') and len(saved) != len(texts):
            raise HarnessError('saved predictions checkpoint is incomplete; recovery cannot predict')
        from appeals.models.hybrid import Hybrid
        predict = partial(_predict, allow_missing=True) if policies and isinstance(method, Hybrid) else _predict
        for index in range(len(saved), len(texts)):
            row_calls_before=method.cost.llm_calls
            value = binary_execute(planned, name, "predict", 1, predict, method,
                                   texts[index:index+1], meta.iloc[index:index+1])
            missing = bool(policies and np.isnan(value[0]))
            if not missing:
                _require_finite(value, "на отложенной выборке")
                _validate_decisions(value, frozen['score_kind'])
            if policies:
                row=extra_execute(predict_frozen_three_way, method,texts[index:index+1],meta.iloc[index:index+1],
                                             policies,binary_scores=value)[0]
                row['label']=int(y[index])
                row['llm_calls']=method.cost.llm_calls-row_calls_before
                three_way_rows.append(row)
            saved.append(None if missing else float(value[0]))
            payload={'scores':saved,'cost':vars(method.cost),'stages':_add_stages(None,method)}
            if policies:
                payload.update(binding=binding,three_way=three_way_rows,
                               routing=routing_counts(three_way_rows,len(policies)))
            atomic_json(checkpoint,payload)
            reservation.state['checkpoint_hash']=protocol_digest(payload)
            atomic_json(reservation.directory/'reservation.json',reservation.state)
        p = np.asarray(saved, dtype=float)
        if np.isnan(p).any():
            atomic_json(reservation.directory / "incomplete.json", {"status": "incomplete",
                        "vote_failures": getattr(method, "vote_failures", {})})
            _require_finite(p, "на отложенной выборке")
        reservation.state['status'] = 'predicted'
        atomic_json(reservation.directory / 'reservation.json', reservation.state)
    except BaseException:
        if reservation is not None:
            reservation.finish('failed')
        raise
    pending = PendingHoldout(
        name, digest, fingerprint, dhash, locks, y, p, method.cost, frozen, _add_stages(None, method),
        reservation=reservation, evaluations=evaluations, forced=reservation.state["forced"], evaluation=evaluation,
    )
    if policies:
        from appeals.experiments.exp3 import ThreeWayArtifact
        pending.three_way_artifact=ThreeWayArtifact(reservation.directory,seal_directory,
                                                    dev.final_state['protocol_hash'])
        pending.routing=routing_counts(three_way_rows,len(policies))
    return pending


def check_holdout_reservation(pending: PendingHoldout) -> int:
    """Check the open lease and return its existing pre-prediction audit count."""
    if not hasattr(pending, "reservation") or pending.reservation.stream.closed:
        raise HarnessError('holdout must be atomically reserved before predicting')
    return pending.evaluations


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

    Интервалы — групповой бутстреп с сохранёнными исходными группами разбиения.
    """
    if evaluation_protocol(beta, n_boot, split.seed) != pending.evaluation:
        raise HarnessError("evaluation protocol changed after reservation")
    by_id = _indexed(df, split)
    y, p = pending.y, pending.p
    group_of = split.groups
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
    result = HoldoutResult(
        scores, metrics, subgroups, pending.cost, pending.digest, pending.frozen, evaluations,
        three_way_artifact=pending.three_way_artifact, reservation=pending.reservation, forced=pending.forced,
    )
    if pending.three_way_artifact is not None:
        result.metrics['routing']=pending.routing
    return result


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
    publish=None,
) -> HoldoutResult:
    """Evaluate once, or publish identical durable predictions after losing the prior result.

    A publisher enables recovery of ``predictions_saved`` without fit/predict. The
    same frozen evaluation and an exclusive lease remain required. Explicit force
    starts a new audited evaluation rather than recovery of a completed call.
    """
    pending = prepare_holdout(method_spec, dev, df, split, settings, lock_dir, force, beta=beta, n_boot=n_boot,
                              recover_saved=publish is not None and not force)
    try:
        evaluations = check_holdout_reservation(pending)
        result = score_holdout(pending, dev, df, split, beta, n_boot, evaluations)
        if publish is not None:
            publish(result)
        complete_holdout(result, lock_dir, published=publish is not None)
        return result
    except BaseException:
        pending.reservation.finish('failed')
        raise


def _validate_dev_split(split: Split) -> None:
    """Validate every fold before any fitting; each original has one OOF row per repeat."""
    dev, holdout = set(split.dev_ids), set(split.holdout_ids)
    if dev & holdout or len(dev) != len(split.dev_ids) or not split.folds:
        raise HarnessError("недопустимое разбиение dev/holdout")
    for folds in split.folds:
        covered = []
        for train, val in folds:
            tr, va = set(train), set(val)
            if (len(tr) != len(train) or len(va) != len(val) or not va or
                    tr & va or tr | va != dev or (tr | va) & holdout):
                raise HarnessError("недопустимые train/val фолда dev")
            if split.groups:
                if any(i not in split.groups for i in dev):
                    raise HarnessError("неполные исходные группы dev")
                if {split.groups[i] for i in tr} & {split.groups[i] for i in va}:
                    raise HarnessError("утечка исходных групп train/val")
            covered.extend(val)
        if len(covered) != len(dev) or set(covered) != dev:
            raise HarnessError("неполное или повторное OOF покрытие")
