"""Прогон эксперимента: `python -m appeals.cli run CONFIG --stage dev|holdout [--force]`.

Дымовой прогон конфига без данных Банка: `--data synthetic --fake --out DIR` — данные и правило метки из
data/synthetic-sample (блок `data` конфига игнорируется), подделки вместо эмбеддера, всё состояние (разбиение,
оценки, замки, кэш) — в `DIR/_state`, APPEALS_DATA_DIR не нужен и не затрагивается. Без `--out` синтетика
пишется в experiments/results/smoke (в .gitignore). Синтетический режим всегда использует поддельные бэкенды.
Подделки (`--fake`, APPEALS_FAKE_BACKENDS) допустимы только
с `--data synthetic`: иначе они израсходовали бы единственную оценку отложенной выборки на настоящих данных.

Раскладка (всё с ID и оценками — вне git, в APPEALS_DATA_DIR):
- данные — `data.dir` конфига (путь от корня репозитория), иначе APPEALS_DATA_DIR;
- разбиение — `<APPEALS_DATA_DIR>/splits/<name>.json`: создаётся при первом прогоне dev, дальше
  только читается (отложенная выборка оценивается на том же разбиении); привязано к версии данных
  (`params.data_hash`): если данные изменились, прогон отказывается, файл перестраивается осознанно;
- состояние dev и поштучные оценки — `<APPEALS_DATA_DIR>/runs/<name>/<method>/`;
- замки и журналы отложенной выборки — `<APPEALS_DATA_DIR>/locks/`;
- агрегаты — `<results-dir>/<name>/<method>/{dev,holdout}/` (по умолчанию experiments/results);
  повторная оценка с `--force` пишется в `holdout-2/`, `holdout-3/`, … — первая не перезаписывается.

holdout: замки ставятся только после того, как все методы конфига получили оценки; сбой на этапе записи оставляет
метод записи запертым со статусом `started`. Продолжение — `--methods` для остальных; повтор
упавшего метода — `--methods METHOD --force`, с причиной в журнале.

Проверка выгрузок перед dev: `python -m appeals.cli check-data CONFIG [--data synthetic]` — только агрегаты
(строки, доли меток, почти-дубли, состояние разбиения), на диск ничего не пишет.

Ошибки (данные, разбиение, метод, утечка, замок, LLM) — одна строка в stderr и код 2, без трассировки.
На dev упавший метод не останавливает остальные: его ошибка печатается сразу, прогон идёт дальше, в конце —
«ошибка: dev не завершён для K из N методов: …» (только имена) и код 2.

Для методов с LLM `dev.json` хранит имя модели и хост адреса (`llm`; вне git, в консоль не печатается);
holdout отказывает, если они изменились с dev, не называя значений.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import NotRequired, TypedDict
from urllib.parse import urlsplit

import pandas as pd
import yaml

from appeals.config import ConfigError, Settings, load_settings
from appeals.data.groups import DEFAULT_THRESHOLD, group_report, near_duplicate_groups
from appeals.data.labels import LabelRule
from appeals.data.load import data_hash, load_labeled
from appeals.data.schema import DataValidationError
from appeals.data.split import DEFAULT_SEED, Split, SplitError, make_split
from appeals.eval.harness import (
    STATUS_WRITTEN,
    DevResult,
    HarnessError,
    HoldoutLockedError,
    check_holdout_lock,
    config_hash,
    check_holdout_reservation,
    prepare_holdout,
    run_dev,
    score_holdout,
    set_lock_status,
)
from appeals.eval.results import RawDataIndex, RawLeakError, git_commit, write_results
from appeals.models.base import CostLog
from appeals.models.llm.client import LLMClient, LLMConfigError, LLMUnavailableError
from appeals.models.registry import UnknownMethodError, uses_llm

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "experiments" / "results"
SMOKE_RESULTS_DIR = RESULTS_DIR / "smoke"  # в .gitignore: числа на синтетике — не результаты


class DataConfig(TypedDict):
    dir: NotRequired[str]
    rule: str
    labeled: list[str]


SYNTHETIC_DATA: DataConfig = {"dir": "data/synthetic-sample", "labeled": ["labeled.jsonl"],
                  "rule": "label_rule.yaml"}
SPLIT_KEYS = ("holdout_frac", "holdout_n_splits", "n_folds", "n_repeats", "near_dup_threshold")
# Ошибки, о которых достаточно одной строки: сообщения не содержат ID и текстов.
# LLM-ошибки — только код статуса, без тела ответа провайдера (вывод прогона попадает в журнал в git).
from appeals.experiments.protocol import ProtocolError

from appeals.experiments.execution import BudgetError

CLEAN_ERRORS = (ProtocolError, ConfigError, DataValidationError, SplitError, HarnessError, RawLeakError, UnknownMethodError,
                LLMConfigError, LLMUnavailableError)


def _fail(message: str) -> None:
    print(f"ошибка: {message}", file=sys.stderr)
    raise SystemExit(2)


def _check_synthetic_output(root: Path) -> None:
    """Keep synthetic paths disjoint from configured private data and cache."""
    output = root.resolve()
    for variable in ('APPEALS_DATA_DIR', 'APPEALS_CACHE_DIR'):
        value = os.environ.get(variable)
        if value:
            protected = Path(value).resolve()
            if output.is_relative_to(protected) or protected.is_relative_to(output):
                raise ConfigError(f'синтетический каталог результата пересекается с {variable}')
    if output.is_file() or not output.exists():
        return
    def unreadable(_error):
        raise ConfigError('не удалось проверить синтетический каталог результата')
    for directory, dirs, files in os.walk(output, followlinks=False, onerror=unreadable):
        if any((Path(directory) / name).is_symlink() for name in (*dirs, *files)):
            raise ConfigError('символические ссылки внутри синтетического каталога результата запрещены')


def _load_data(cfg: dict, settings: Settings, synthetic: bool = False) -> pd.DataFrame:
    data = _data_config(cfg, synthetic)
    return _load_labeled_data(data, _data_base(data, settings))


def _data_config(cfg: dict, synthetic: bool) -> DataConfig:
    if synthetic:
        return SYNTHETIC_DATA
    data = cfg.get("data")
    if not isinstance(data, dict):
        raise ConfigError("data: ожидается раздел конфигурации")
    directory = data.get("dir", "")
    rule = data.get("rule")
    labeled = data.get("labeled")
    if not isinstance(directory, str):
        raise ConfigError("data.dir: ожидается строка")
    if not isinstance(rule, str):
        raise ConfigError("data.rule: ожидается строка")
    if not isinstance(labeled, list) or not all(isinstance(name, str) for name in labeled):
        raise ConfigError("data.labeled: ожидается список строк")
    return DataConfig(dir=directory, rule=rule, labeled=labeled)


def _data_base(data: DataConfig, settings: Settings) -> Path:
    return REPO_ROOT / data["dir"] if data.get("dir") else settings.data_dir


def _load_labeled_data(data: DataConfig, base: Path) -> pd.DataFrame:
    for name in (data["rule"], *data["labeled"]):
        if not (base / name).is_file():
            raise DataValidationError(f"нет файла {name} в каталоге данных (data.dir конфига или APPEALS_DATA_DIR)")
    try:
        rule = LabelRule.from_yaml(base / data["rule"])
    except (KeyError, TypeError, ValueError) as err:
        raise DataValidationError(f"{data['rule']}: некорректное правило метки: {err}") from err
    return load_labeled([base / p for p in data["labeled"]], rule)


def _counts(df: pd.DataFrame) -> str:
    n = len(df)
    cb = int((df["label"] == 1).sum())
    pct = lambda k: f"{100 * k / n:.1f} %" if n else "-"  # noqa: E731
    return f"строк {n}, «ЦБ» {cb} ({pct(cb)}), «не ЦБ» {n - cb} ({pct(n - cb)})"


def _path_component(name, label: str) -> str:
    if not isinstance(name, str) or not name or Path(name).name != name or name in {".", ".."}:
        raise ConfigError(f"{label} must be a single filename component")
    return name


def _split_name(cfg: dict) -> str:
    return _path_component(cfg.get("split_name", cfg["name"]), "split_name")


def _split(cfg: dict, df: pd.DataFrame, path: Path | None, df_hash: str, *, create: bool = True) -> Split:
    given = cfg.get("split") or {}
    unknown = sorted(set(given) - {*SPLIT_KEYS, "seed"})
    if unknown:
        raise SplitError(f"неизвестные ключи split: {', '.join(map(str, unknown))}; "
                         f"допустимые: {', '.join((*SPLIT_KEYS, 'seed'))}")
    params = {"holdout_n_splits": 2, "n_folds": 5, "n_repeats": 3, "near_dup_threshold": DEFAULT_THRESHOLD,
              "seed": DEFAULT_SEED, **given}
    if "holdout_frac" in given:
        frac = given["holdout_frac"]
        import math
        if not isinstance(frac, (int, float)) or not 0 < frac <= .5 or not math.isclose(1 / frac, round(1 / frac), rel_tol=0, abs_tol=1e-12):
            raise SplitError("holdout_frac допускается только как 1/k, k >= 2")
        n = round(1 / frac)
        if "holdout_n_splits" in given and given["holdout_n_splits"] != n:
            raise SplitError("holdout_frac и holdout_n_splits противоречат друг другу")
        params["holdout_n_splits"] = n
        params.pop("holdout_frac")
    if path is not None and path.exists():
        split = Split.load(path)
        if split.params.get("label_rule_version") != df.attrs.get("label_rule_version", "provided-labels-v1"):
            raise SplitError("правило метки изменилось: пересоздайте разбиение и выполните новый dev")
        if split.params.get("data_hash") != df_hash:
            raise SplitError(
                f"данные изменились с момента построения разбиения {path.name} (data_hash не совпадает): "
                "перестройте разбиение осознанно — удалите файл и запустите --stage dev; новая оценка "
                "отложенной выборки попадёт в holdout_access.log с новым отпечатком разбиения"
            )
        saved = {**{k: split.params.get(k) for k in SPLIT_KEYS if k != "holdout_frac"}, "seed": split.seed}
        if saved != {k: params[k] for k in (*SPLIT_KEYS, "seed") if k != "holdout_frac"}:
            raise SplitError(f"параметры split в конфиге не совпадают с сохранённым разбиением {path.name}")
        return split
    if not create:
        raise SplitError("нет сохранённого разбиения для расчёта плана")
    split = make_split(df, _groups(df, params), **params, data_hash=df_hash)
    if path is not None:
        split.save(path)
    return split


def _groups(df: pd.DataFrame, params: dict):
    """Группы почти-дублей; параметры split проверяются в make_split, порог — здесь."""
    threshold = params["near_dup_threshold"]
    if not isinstance(threshold, (int, float)) or not 0 < threshold <= 1:
        raise SplitError(f"near_dup_threshold должен быть в (0; 1], получено {threshold}")
    return near_duplicate_groups(df["text"].tolist(), threshold=threshold)


def _manifest(cfg: dict, spec: dict, digest: str, df_hash: str, split: Split, beta: float, cost: CostLog,
              n: int, stage: str, frozen: dict) -> dict:
    """`frozen` — замороженное состояние метода на dev (промпты, примеры, …; проверяется на утечку)."""
    return {"name": cfg["name"], "stage": stage, "method_spec": spec, "data_hash": df_hash,
            "split_fingerprint": split.fingerprint(), "config_hash": digest, "seed": split.seed, "beta": beta,
            "data_source": cfg["data_source"],
            "execution": {"stage": stage, "status": "completed",
                          "device": "cpu" if spec.get("method") == "all_cb" else "not_recorded"},
            "cost_per_item": cost.per_item(n), "frozen": frozen,
            "score_kind": frozen.get("score_kind", "uncalibrated_score")}


def _llm_identity(spec: dict, settings: Settings) -> dict | None:
    """Модель и хост LLM для `dev.json` (вне git); None — метод без LLM; подделка — `{"fake": True}`."""
    if not uses_llm(spec):
        return None
    if settings.fake_backends:
        return {"fake": True}
    return {"model": settings.llm_model, "endpoint": settings.llm_base_url,
            "deployment_version": settings.llm_deployment_version,
            "deployment_version_source": "operator_declared_unverified",
            "tokenizer_identity": "unavailable_from_server",
            "reproducibility_limitation":
            "No verified immutable server identity; model/version names do not prove weights or tokenizer."}


def _prepare_grouped_config(cfg):
    if not cfg.get('grouped_smoke'):
        return
    try:
        cfg['protocol'] = str(REPO_ROOT / cfg['protocol'])
        cfg['three_way_registry'] = yaml.safe_load((REPO_ROOT / cfg['three_way_protocol']).read_text())
        cfg['grouped_protocol_hash'] = hashlib.sha256(Path(cfg['protocol']).read_bytes()).hexdigest()
    except (OSError, KeyError, yaml.YAMLError) as err:
        raise ConfigError('grouped smoke: не удалось загрузить протокол') from err


def _apply_declared_statistics(cfg):
    """Use one declared resampling budget; reject conflicting executable overrides."""
    if not cfg.get('protocol') or cfg.get('grouped_smoke'):
        return
    protocol = yaml.safe_load(Path(cfg['protocol']).read_text(encoding='utf-8'))
    stats = protocol.get('statistics', {})
    n_boot = stats.get('bootstrap', {}).get('n_resamples')
    n_permutations = stats.get('test', {}).get('n_resamples')
    for key, declared in [('n_boot', n_boot), ('n_permutations', n_permutations)]:
        if not isinstance(declared, int) or isinstance(declared, bool) or declared < 1:
            raise ConfigError('declared resampling budget must be a positive integer')
        explicit = cfg.get('bootstrap', {}).get(key)
        if explicit is not None and explicit != declared:
            raise ConfigError('resampling budget conflicts with declared protocol')
    cfg['bootstrap'] = {**cfg.get('bootstrap', {}), 'n_boot': n_boot,
                        'n_permutations': n_permutations}


def _protocol_context(cfg):
    context = cfg.get('_frozen_context', {k: v for k, v in cfg.items() if k not in {'name', 'split_name', 'data_source', 'methods'}})
    if cfg.get('protocol'):
        context = {**context, 'declared_protocol': yaml.safe_load(Path(cfg['protocol']).read_text(encoding='utf-8'))}
    return context


def _dev_source_contract(context: dict) -> dict:
    """Compare executable settings across dev runs with different report scopes."""
    from appeals.experiments.protocol import comparison_protocol

    settings = {key: value for key, value in context.items()
                if key not in {'hypotheses', 'report', 'beta_robustness'}}
    return {'context': settings, 'comparison': comparison_protocol(context)}


def _synthetic_artifacts(value):
    """Copy declared candidates with an explicit fake embedder identity for smoke only."""
    if isinstance(value, dict):
        return {k: ('fake' if k == 'embedder_artifact' else _synthetic_artifacts(v))
                for k, v in value.items()}
    if isinstance(value, list):
        return [_synthetic_artifacts(v) for v in value]
    return value


def _research_budget(protocol, folds, *, stage, settings, **inputs):
    from appeals.experiments.budget import stage_graph
    return stage_graph(protocol, folds, stage=stage, settings=settings, **inputs)


def _research_dev_schedule(cfg, df, split, settings):
    from appeals.eval.selection import declared_candidates
    from appeals.experiments.nested_cv import build_nested_folds, validate_research_graph

    protocol = yaml.safe_load(Path(cfg["protocol"]).read_text(encoding="utf-8"))
    if cfg.get("protocol_version") != protocol.get("protocol_version"):
        raise ConfigError("research protocol version mismatch")
    grids = {spec["method"]: declared_candidates(spec["method"], protocol) for spec in cfg["methods"]}
    if settings.fake_backends and cfg.get("data_source") == "synthetic":
        grids = _synthetic_artifacts(grids)
    folds = build_nested_folds(df, seed=split.seed)
    validate_research_graph(df, folds, grids.values(), split)
    return protocol, folds, dict(grids=grids, final_folds=split.folds, n_dev=len(df))


def _prepare_research_dev(cfg, df, split, settings, *, probe_context=None):
    try:
        protocol, folds, schedule = _research_dev_schedule(cfg, df, split, settings)
        graph = _research_budget(protocol, folds, stage="dev", settings=settings,
                                 probe_context=probe_context, **schedule)
    except ValueError as err:
        raise ConfigError(f"research dev preflight: {err}") from err
    return folds, graph


def _plan_research_dev(cfg, df, split, settings, outer_repeats):
    from appeals.experiments.budget import build_execution_graph, summarize_budget

    try:
        protocol, folds, schedule = _research_dev_schedule(cfg, df, split, settings)
        schedule["max_input_tokens_per_call"] = protocol["search"]["budget"]["max_input_tokens_per_call"]
        planned_folds = [fold for fold in folds if fold["repeat"] < max(1, outer_repeats)]
        graph = build_execution_graph(schedule, planned_folds, stage="dev")
        if outer_repeats == 0:
            graph = [node for node in graph if node["key"].split("/", 3)[2] == "freeze"]
    except ValueError as err:
        raise ConfigError(f"research dev preflight: {err}") from err
    estimate = summarize_budget(graph)
    print(json.dumps({"dev_records": len(df), "outer_repeats": outer_repeats,
                      **{key: count for key, count in estimate.items() if key != "tokens"}},
                     ensure_ascii=False))


def _dev(cfg, spec, df, split, settings, beta, run_dir, out_dir, df_hash, *,
         raw_index, research=None) -> None:
    from appeals.eval.selection import select_method
    selection = None
    if research is not None:
        from appeals.experiments.nested_cv import _evaluate_nested_schedule
        from appeals.experiments.execution import execute_job, index_graph
        folds, graph = research
        index = index_graph(graph)
        jobs = [n for n in graph if n.get("method") == spec["method"]]
        candidates = next(n["resolved_spec"] for n in jobs if n["operation"] == "final_selection")
        outer = _evaluate_nested_schedule(df, folds=folds, settings=settings, beta=beta, jobs=jobs, index=index)
        from appeals.experiments.protocol import atomic_bytes
        atomic_bytes(run_dir / "nested_cv.json", outer.to_json(orient="records", force_ascii=False).encode())
        final_job = next(n for n in jobs if n["operation"] == "final_selection")
        with execute_job(index, final_job):
            selection = select_method(candidates, df, split, settings, beta, dataset_hash=df_hash)
        dev = selection.dev
    elif "candidates" in spec:
        base = {k: v for k, v in spec.items() if k != "candidates"}
        selection = select_method([{**base, **candidate} for candidate in spec["candidates"]],
                                  df, split, settings, beta, dataset_hash=df_hash)
        dev = selection.dev
    else:
        dev = run_dev(spec, df, split, settings, beta, dataset_hash=df_hash)
    from appeals.eval.harness import bind_dev_protocol
    from appeals.experiments.protocol import public_protocol, atomic_json
    seal = bind_dev_protocol(dev, _protocol_context(cfg),
                            ([{'spec': r.selected_spec, 'criterion': r.dev_metrics['fbeta'],
                               'cost': vars(r.cost)} for r in selection.candidate_results] if selection else []))
    digest = config_hash(spec, dev.frozen, split.fingerprint(), df_hash)
    run_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    dev.oof.to_csv(run_dir / "dev_oof.csv", index=False)
    if selection:
        for index, result in enumerate(selection.candidate_results):
            result.oof.to_csv(run_dir / f"candidate_{index}_oof.csv", index=False)
    state = {"method_spec": spec, "split_fingerprint": split.fingerprint(), "data_hash": df_hash, "beta": beta,
             "threshold": dev.threshold, "thresholds_by_repeat": dev.thresholds_by_repeat,
             "dev_metrics": dev.dev_metrics, "frozen": dev.frozen, "cost": vars(dev.cost),
             "selected_spec": dev.selected_spec, "score_kind": dev.score_kind,
             "final_state": {**dev.final_state, "directory": str(Path(dev.final_state["directory"]).relative_to(settings.data_dir))},
             "selection_candidates": ([{"spec": r.selected_spec, "criterion": r.dev_metrics["fbeta"],
                                        "cost": vars(r.cost)} for r in selection.candidate_results]
                                      if selection else []),
             "git_commit": git_commit(), "llm": _llm_identity(spec, settings)}
    atomic_json(run_dir / "dev.json", state)
    payload = {"stage": "dev", "method": spec["method"], "hypotheses": cfg.get("hypotheses", []),
               "threshold": dev.threshold, "thresholds_by_repeat": dev.thresholds_by_repeat,
               "metrics": dev.dev_metrics, "n_dev": len(split.dev_ids), "n_repeats": len(split.folds),
               "manifest": _manifest(cfg, spec, digest, df_hash, split, beta, dev.cost, len(dev.oof), "dev",
                                     dev.frozen)}
    payload["manifest"].update(public_protocol(seal))
    payload["manifest"]["runtime"] = seal["runtime"]
    payload["manifest"]["selected_spec"] = dev.selected_spec
    payload["manifest"]["selection_cost"] = vars(selection.cost) if selection else vars(dev.cost)
    state['dev_payload'] = payload
    state['dev_oof_sha256'] = hashlib.sha256((run_dir / 'dev_oof.csv').read_bytes()).hexdigest()
    atomic_json(run_dir / 'dev.json', state)
    path = write_results(out_dir, payload, raw_index)
    state['dev_checksums'] = {
        'dev_oof.csv': hashlib.sha256((run_dir / 'dev_oof.csv').read_bytes()).hexdigest(),
        **{item: hashlib.sha256((out_dir / item).read_bytes()).hexdigest()
           for item in ('manifest.json', 'metrics.json')},
    }
    atomic_json(run_dir / 'dev.json', state)
    # вложенные ключи (stages, band_candidates) печатаются отдельно
    shown = ", ".join(f"{k}={v:.3f}" for k, v in dev.dev_metrics.items() if isinstance(v, (int, float)))
    band = f"; полоса {dev.frozen['band']}" if "band_candidates" in dev.dev_metrics else ""
    print(f"dev {spec['method']}: порог {dev.threshold}; {shown}{_stages_text(dev.dev_metrics)}{band} -> {path}")


def _stages_text(metrics: dict) -> str:
    """Доли этапов метода (`metrics["stages"]`) для вывода; пусто, если их нет."""
    stages = metrics.get("stages")
    if not stages:
        return ""
    return "; этапы: " + ", ".join(f"{k}={v:.3f}" for k, v in stages.items())


def _resolve_frozen_directory(state: dict, data_dir: Path) -> Path:
    """Resolve current and legacy references only within the protected frozen tree."""
    path = Path(state["directory"])
    digest = state["protocol_hash"]
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise HarnessError("invalid frozen artifact location")
    parts = path.parts
    if ".." in parts:
        raise HarnessError("invalid frozen artifact location")
    # Legacy state included the data directory, whether absolute or relative.
    indices = [i for i, part in enumerate(parts) if part == "frozen"]
    parts = parts[indices[-1]:] if indices else ()
    valid = (len(parts) == 2 and parts[0] == "frozen" and parts[1] == digest)
    if len(parts) == 3 and parts[0] == "frozen" and parts[2] == digest:
        batch = parts[1]
        suffix = batch.removeprefix("policies-")
        valid = batch.startswith("policies-") and len(suffix) == 64 and all(c in "0123456789abcdef" for c in suffix)
    if not valid:
        raise HarnessError("invalid frozen artifact location")
    root = (data_dir / "frozen").resolve()
    directory = (data_dir / Path(*parts)).resolve()
    if (root != data_dir.resolve() / "frozen" or not directory.is_relative_to(root) or directory == root
            or any(not (directory / name).resolve().is_relative_to(directory)
                   for name in ("model.pkl", "protocol.json"))):
        raise HarnessError("invalid frozen artifact location")
    return directory


def _load_dev(run_dir: Path, spec: dict, split: Split, df_hash: str, beta: float,
              settings: Settings) -> tuple[DevResult, dict]:
    path = run_dir / "dev.json"
    if not path.exists():
        _fail(f"нет состояния dev для {spec['method']}: сначала запустите --stage dev")
    state = json.loads(path.read_text(encoding="utf-8"))
    current = {"method_spec": spec, "split_fingerprint": split.fingerprint(), "data_hash": df_hash, "beta": beta}
    if any(state.get(k) != v for k, v in current.items()):
        _fail(f"состояние dev для {spec['method']} устарело (метод, разбиение, данные или beta изменились): "
              "перезапустите --stage dev")
    if state.get("llm") != _llm_identity(spec, settings):  # значения не печатаются: имя модели — не для логов
        _fail(f"модель или адрес LLM изменились после dev для {spec['method']} (LLM_MODEL, LLM_BASE_URL в .env): "
              "верните прежние или перезапустите --stage dev")
    oof = pd.read_csv(run_dir / "dev_oof.csv", dtype={"id": str})
    dev = DevResult(oof, state["threshold"], state["thresholds_by_repeat"], state["dev_metrics"],
                    CostLog(**state["cost"]), state["frozen"],
                    state.get("selected_spec", {}), state.get("score_kind", "uncalibrated_score"),
                    state.get("final_state", {}))
    if not dev.final_state:
        raise HarnessError('legacy dev has no frozen final artifacts; repeat --stage dev (no migration)')
    dev.final_state = {**dev.final_state, 'directory': str(_resolve_frozen_directory(dev.final_state, settings.data_dir))}
    return dev, state


def _recover_dev_export(state, run_dir, out_dir, raw_index):
    """Recreate interrupted aggregate export from the protected dev state."""
    from appeals.experiments.protocol import atomic_json
    checksums = state.get('dev_checksums', {})
    files = {'dev_oof.csv': run_dir / 'dev_oof.csv',
             **{name: out_dir / name for name in ('manifest.json', 'metrics.json')}}
    if (not state.get('dev_payload') or
            state.get('dev_oof_sha256') != hashlib.sha256(files['dev_oof.csv'].read_bytes()).hexdigest()):
        raise HarnessError('dev checkpoint cannot be verified; preserve saved results')
    if any(path.exists() and name in checksums and
           hashlib.sha256(path.read_bytes()).hexdigest() != checksums[name] for name, path in files.items()):
        raise HarnessError('dev checkpoint or export changed; cannot recover')
    write_results(out_dir, state['dev_payload'], raw_index)
    state['dev_checksums'] = {name: hashlib.sha256(path.read_bytes()).hexdigest()
                              for name, path in files.items()}
    atomic_json(run_dir / 'dev.json', state)


def _holdout_dir(out_dir: Path, force: bool) -> Path:
    """`holdout/`; с --force, если он уже есть, — следующий свободный `holdout-2/`, `holdout-3/`, …"""
    if not (force and out_dir.exists()):
        return out_dir
    n = 2
    while (candidate := out_dir.with_name(f"{out_dir.name}-{n}")).exists():
        n += 1
    return candidate


def _write_holdout(cfg, spec, dev, state, res, df, split, beta, run_dir, out_dir, df_hash, force, n_boot,
                   lock_dir) -> None:
    res.scores.to_csv(run_dir / "holdout_scores.csv", index=False)
    manifest = _manifest(cfg, spec, res.config_hash, df_hash, split, beta, res.cost, len(res.scores), "holdout",
                         dev.frozen)
    from appeals.experiments.protocol import atomic_bytes, public_protocol
    seal_bytes = (Path(dev.final_state['directory']) / 'protocol.json').read_bytes()
    seal = json.loads(seal_bytes)
    atomic_bytes(run_dir / "holdout_protocol.json", seal_bytes)
    manifest.update(public_protocol(seal))
    manifest['runtime'] = seal['runtime']
    manifest.update(selected_spec=dev.selected_spec, score_kind=dev.score_kind,
                    holdout_frozen=res.frozen, holdout_evaluations=res.evaluations,
                    dev_git_commit=state.get("git_commit", "unknown"),
                    scores_sha256=hashlib.sha256((run_dir / 'holdout_scores.csv').read_bytes()).hexdigest())
    payload = {"stage": "holdout", "method": spec["method"], "hypotheses": cfg.get("hypotheses", []),
               "threshold": dev.threshold, "n_boot": n_boot, "metrics": res.metrics, "subgroups": res.subgroups,
               "manifest": manifest}
    path = write_results(_holdout_dir(out_dir, force or getattr(res, "forced", False)), payload, df)
    if getattr(res, "three_way_artifact", None) is not None:
        from appeals.experiments.exp3 import operating_points
        from appeals.experiments.protocol import atomic_bytes

        points = operating_points(res.three_way_artifact)
        points["automatic_share"] = points["keep_share"] + points["cut_share"]
        points["total_share"] = points["automatic_share"] + points["review_share"]
        reservation_dir = Path(res.three_way_artifact.reservation_directory)
        atomic_bytes(reservation_dir / "three_way_holdout.json",
                     points.to_json(orient="records", force_ascii=False).encode())
    from appeals.eval.harness import complete_holdout
    complete_holdout(res, lock_dir, published=True)
    if "average_precision" not in res.metrics and "pr_auc" in res.metrics:
        res.metrics["average_precision"] = res.metrics["pr_auc"]
    shown = ", ".join(f"{k}={res.metrics[k][0]:.3f} [{res.metrics[k][1]:.3f}; {res.metrics[k][2]:.3f}]"
                      for k in ("precision", "recall", "fbeta", "average_precision"))
    print(f"holdout {spec['method']}: {shown}{_stages_text(res.metrics)} -> {path}")


def _holdout_all(cfg, df, split, settings, beta, results_dir, df_hash, force, dev_sources=None, methods=None, *, probe_context=None, policies_only=False, reuse_completed=False) -> None:
    """Проверяет источники dev и резервирует holdout перед предсказаниями.

    Каждый выбранный метод сохраняет прогнозы и агрегаты в рамках своей резервации.
    """
    name = cfg["name"]
    n_boot = int(cfg.get("bootstrap", {}).get("n_boot", 2000))
    lock_dir = settings.data_dir / "locks"
    items = []
    context = _protocol_context(cfg)
    for spec in cfg["methods"]:
        run_dir = settings.data_dir / "runs" / name / str(spec.get("method"))
        out_dir = results_dir / name / str(spec.get("method")) / "holdout"
        source = run_dir
        if dev_sources:
            candidates = [settings.data_dir / 'runs' / n / str(spec['method']) for n in dev_sources]
            candidates = [p for p in candidates if (p / 'dev.json').is_file()]
            if len(candidates) != 1:
                raise ConfigError(f"нужен ровно один источник dev для {spec['method']}")
            source = candidates[0]
        try:
            dev, state = _load_dev(source, spec, split, df_hash, beta, settings)
        except CLEAN_ERRORS as err:
            raise HarnessError(f"{'policies' if policies_only else 'holdout'} {spec['method']}: {err}") from err
        source_context = dev.final_state.get('context')
        expected_context = context
        token_context_keys = {"tokenizer_fingerprint", "context_window"}
        if (dev_sources and isinstance(source_context, dict)
                and not (uses_llm(spec) or uses_llm(dev.selected_spec))
                and token_context_keys.isdisjoint(source_context)):
            # Local methods can be finalized before the API context is available.
            expected_context = {key: value for key, value in context.items() if key not in token_context_keys}
        if (isinstance(source_context, dict) and 'declared_protocol' in source_context
                and 'declared_protocol' in expected_context):
            # The sealed protocol content identifies the experiment; its file may move.
            source_context = {k: v for k, v in source_context.items() if k != 'protocol'}
            expected_context = {k: v for k, v in expected_context.items() if k != 'protocol'}
        if dev_sources and isinstance(source_context, dict):
            source_context = _dev_source_contract(source_context)
            expected_context = _dev_source_contract(expected_context)
        if source_context != expected_context:
            raise HarnessError('experiment/search protocol changed after dev; repeat --stage dev')
        items.append((spec, dev, state, run_dir, out_dir))
    if cfg.get("selection_space"):
        from appeals.eval.harness import _published_successor, bind_three_way_policy_batch

        protocol = yaml.safe_load(Path(cfg["protocol"]).read_text(encoding="utf-8"))
        contract = protocol.get("three_outcomes", {})
        roster = contract.get("methods", [])
        available = {spec["method"] for spec, *_ in items}
        if (not isinstance(roster, list) or not all(isinstance(method, str) for method in roster)
                or len(set(roster)) != len(roster) or set(roster) - available):
            raise ConfigError("exp3: declared methods must be distinct experiment methods")
        if policies_only:
            declared = contract.get("scenarios")
            if not roster or not isinstance(declared, (list, dict)):
                raise ConfigError("exp3: declare methods and scenarios before freezing")
            batch = [(spec, dev, declared.get(spec["method"], []) if isinstance(declared, dict) else declared)
                     for spec, dev, *_ in items if spec["method"] in roster]
            bind_three_way_policy_batch(batch, df, split, settings, lock_dir=lock_dir,
                                        beta=beta, n_boot=n_boot)
            print("Политики эксперимента 3 зафиксированы")
            return
        scenarios, policy_grids = {}, {}
        for spec, dev, *_ in items:
            if spec["method"] in roster:
                successor = _published_successor(settings.data_dir / "frozen", dev.final_state)
                if successor is not None:
                    dev.final_state.update(directory=str(successor), protocol_hash=successor.name)
            seal = json.loads((Path(dev.final_state["directory"]) / "protocol.json").read_text())
            if seal["selection"].get("three_way"):
                scenarios[spec["method"]] = seal["config"]["scenarios"]
                policy_grids[spec["method"]] = [dev.selected_spec]
        if set(roster) - policy_grids.keys():
            raise HarnessError("exp3: freeze all declared policies with --stage policies before holdout")
        if policy_grids:
            # The binary holdout graph already budgets stage two on all rows.
            # The actual union route requests each missing stage score once.
            _research_budget(protocol, [], stage="exp3", settings=settings, probe_context=probe_context,
                             grids=policy_grids, n_dev=len(split.dev_ids), n_holdout=len(split.holdout_ids), scenarios=scenarios)
        _research_budget(protocol, [], stage="holdout", settings=settings, probe_context=probe_context,
                         grids={spec["method"]: [dev.selected_spec] for spec, dev, *_ in items},
                         n_holdout=len(split.holdout_ids))
    source_items = items
    if methods:
        items = [item for item in items if item[0]["method"] in methods]
    if reuse_completed:
        remaining = []
        for item in items:
            spec, dev, _, run_dir, out_dir = item
            if not out_dir.exists() or not check_holdout_lock(spec, dev, df, split, lock_dir):
                remaining.append(item)
                continue
            try:
                digest = config_hash(spec, dev.frozen, split.fingerprint(), df_hash)
                lock = json.loads((lock_dir / f'{digest}.lock').read_text())
                manifest = json.loads((out_dir / 'manifest.json').read_text())
                metrics = json.loads((out_dir / 'metrics.json').read_text())
                scores = (run_dir / 'holdout_scores.csv').read_bytes()
                seal = (run_dir / 'holdout_protocol.json').read_bytes()
            except (OSError, ValueError) as err:
                raise HarnessError(f"holdout {spec['method']}: не удалось проверить сохранённый результат") from err
            expected = {
                'data_source': 'synthetic', 'method_spec': spec, 'beta': beta,
                'data_hash': df_hash, 'split_fingerprint': split.fingerprint(),
                'config_hash': digest,
                'protocol_hash': dev.final_state['protocol_hash'],
                'scores_sha256': hashlib.sha256(scores).hexdigest(),
            }
            if (lock.get('status') != STATUS_WRITTEN
                    or any(manifest.get(key) != value for key, value in expected.items())
                    or seal != (Path(dev.final_state['directory']) / 'protocol.json').read_bytes()
                    or metrics.get('method') != spec['method'] or metrics.get('stage') != 'holdout'
                    or metrics.get('threshold') != dev.threshold):
                raise HarnessError(f"holdout {spec['method']}: сохранённый результат несовместим")
            print(f"holdout {spec['method']}: совместимый результат сохранён -> {out_dir}")
        items = remaining
    if not force:
        msgs = [m for spec, dev, *_ in items if (m := check_holdout_lock(spec, dev, df, split, lock_dir))]
        if msgs:
            raise HoldoutLockedError("; ".join(msgs))
    # Validate every final snapshot before opening any method's holdout.
    from appeals.eval.harness import preflight_holdout_sources
    checked_items = source_items if dev_sources or cfg.get("selection_space") else items
    preflight_holdout_sources(((spec, dev) for spec, dev, *_ in checked_items),
                              df, split, settings, beta=beta, n_boot=n_boot)
    batches = ([item] for item in items) if cfg.get('grouped_smoke') else [items]
    for batch in batches:
        pending = []
        try:
            for spec, dev, *_ in batch:
                try:
                    pending.append(prepare_holdout(spec, dev, df, split, settings, lock_dir, force, beta=beta, n_boot=n_boot))
                except CLEAN_ERRORS as err:
                    raise HarnessError(f"holdout {spec['method']}: {err}") from err
            for (spec, dev, state, run_dir, out_dir), p in zip(batch, pending):
                try:
                    n_eval = check_holdout_reservation(p)
                    run_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
                    res = score_holdout(p, dev, df, split, beta, n_boot, n_eval)
                    _write_holdout(cfg, spec, dev, state, res, df, split, beta, run_dir, out_dir, df_hash, force, n_boot,
                                   lock_dir)
                except CLEAN_ERRORS as err:
                    raise HarnessError(f"holdout {spec['method']}: {err}") from err
                except OSError as err:
                    raise HarnessError(f"holdout {spec['method']}: ошибка чтения или записи") from err
        finally:
            for p in pending:
                p.reservation.finish('failed')


def run(args: argparse.Namespace) -> int:
    try:
        _run(args)
    except (*CLEAN_ERRORS, BudgetError) as err:
        _fail(str(err))
    return 0


def _run(args: argparse.Namespace) -> None:
    if args.stage == 'cycle':
        if args.data != 'synthetic' or args.force or args.new_dev or args.dev_sources:
            raise ConfigError('--stage cycle требует --data synthetic и текущий комплект результатов')
        _run(argparse.Namespace(**{**vars(args), 'stage': 'dev'}))
        _run(argparse.Namespace(**{**vars(args), 'stage': 'holdout', 'reuse_completed': True,
                                   'finish_cycle': not args.methods}))
        return
    if args.new_dev and args.stage != 'dev':
        raise ConfigError('--new-dev допустим только с --stage dev')
    synthetic = args.data == "synthetic"
    results_dir = Path(args.results_dir or (SMOKE_RESULTS_DIR if synthetic else RESULTS_DIR))
    # синтетика: всё состояние рядом с результатами, настоящий APPEALS_DATA_DIR не трогаем
    settings = load_settings(Path(".env"), state_dir=results_dir / "_state" if synthetic else None)
    if synthetic:
        _check_synthetic_output(results_dir)
    if synthetic or args.fake:
        settings = dataclasses.replace(settings, fake_backends=True)
    if settings.fake_backends and not synthetic:
        _fail("подделки (--fake, APPEALS_FAKE_BACKENDS) допустимы только с --data synthetic: на настоящих данных "
              "они израсходовали бы отложенную выборку")
    from appeals.config import load_experiment_config
    cfg = load_experiment_config(Path(args.config))
    _path_component(cfg.get('name'), 'name')
    for source in args.dev_sources or []:
        _path_component(source, 'dev source')
    _prepare_grouped_config(cfg)
    if getattr(args, "api_profile", None):
        from appeals.experiments.grouped_execution import execute

        def run_base(methods):
            _run(argparse.Namespace(**{**vars(args), "api_profile": None, "methods": methods}))

        def prepare_split():
            frame = _load_data(cfg, settings)
            _split(cfg, frame, settings.data_dir / "splits" / "exp1.json", data_hash(frame))

        try:
            execute(args, cfg, settings, REPO_ROOT, run_base, prepare_split)
        except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as err:
            raise ConfigError(f"защищённый профиль: {type(err).__name__}") from None
        return
    if not synthetic and args.stage == "holdout":
        version = cfg.get("protocol_version", "")
        if cfg.get("protocol"):
            declared = yaml.safe_load(Path(cfg["protocol"]).read_text(encoding="utf-8"))
            version = declared.get("protocol_version", version)
        if "grouped-votes" in str(version):
            raise ConfigError("общий защищённый holdout требует --api-profile")
    if "curve_candidates" in cfg:
        raise ConfigError("для этого профиля используйте команду curve")
    outer_repeats = getattr(args, "plan_outer_repeats", None)
    if outer_repeats is not None and args.stage != "plan":
        raise ConfigError("--plan-outer-repeats is only available with --stage plan")
    if args.stage == "plan":
        if not cfg.get("selection_space") or args.methods or args.force or args.dev_sources or args.probe_context:
            raise ConfigError("--stage plan requires a complete research config and no execution flags")
        cfg["data_source"] = "synthetic" if synthetic else "real"
        df = _load_data(cfg, settings, synthetic)
        split_path = settings.data_dir / "splits" / f"{_split_name(cfg)}.json"
        split = _split(cfg, df, None if synthetic else split_path, data_hash(df), create=synthetic)
        dev_frame = df.set_index(df["id"].astype(str), drop=False).loc[split.dev_ids].copy()
        dev_frame["group"] = dev_frame.index.map(split.groups)
        _plan_research_dev(cfg, dev_frame, split, settings, 3 if outer_repeats is None else outer_repeats)
        return
    if cfg.get("execution_admitted") is False and not synthetic:
        raise ConfigError("research protocol requires author confirmation before real execution")
    if cfg.get("protocol") and not synthetic:
        protocol = yaml.safe_load(Path(cfg["protocol"]).read_text(encoding="utf-8"))
        if protocol.get("execution_admitted") is not True:
            raise ConfigError("research protocol requires author confirmation before real execution")
    from contextlib import nullcontext
    from appeals.experiments.budget import stage_request_context
    guard = nullcontext()
    probe_context = None
    if getattr(args, "probe_context", None):
        from appeals.models.llm.preflight import load_research_context

        if synthetic or not cfg.get("selection_space"):
            raise ConfigError("--probe-context requires a real research run")
        probe_context = load_research_context(args.probe_context, settings)
        cfg["tokenizer_fingerprint"] = probe_context.tokenizer_fingerprint
        cfg["context_window"] = probe_context.context_window
    if cfg.get("selection_space"):
        protocol = yaml.safe_load(Path(cfg["protocol"]).read_text(encoding="utf-8"))
        guard = stage_request_context(protocol, settings, args.stage, probe_context=probe_context)
    with guard:
        _run_config(args, cfg, settings, synthetic, results_dir, probe_context=probe_context)


def _run_config(args, cfg, settings, synthetic, results_dir, *, probe_context=None, grouped_components=False):
    _apply_declared_statistics(cfg)
    cfg["data_source"] = "synthetic" if synthetic else "real"
    cfg['_frozen_context'] = {k: v for k, v in cfg.items() if k not in {'name', 'split_name', 'data_source', 'methods'}}
    for spec in cfg['methods']:
        _path_component(spec.get('method'), 'method')
    names = [str(spec.get("method")) for spec in cfg["methods"]]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ConfigError(f"метод указан в конфиге больше одного раза: {', '.join(dup)}")
    if args.methods:
        unknown = set(args.methods) - set(names)
        if unknown:
            raise ConfigError(f"методы не найдены в конфиге: {', '.join(sorted(unknown))}; "
                              f"доступны: {', '.join(names) or 'нет'}")
        names = list(args.methods)
    selected = [spec for spec in cfg['methods'] if spec['method'] in names]
    if cfg.get('grouped_smoke') and not grouped_components:
        _run_grouped_smoke(args, cfg, settings, synthetic, results_dir, names)
        return
    name, beta = cfg["name"], float(cfg.get("beta", 0.5))
    df = _load_data(cfg, settings, synthetic)
    df_hash = data_hash(df)
    raw_index = RawDataIndex.from_frame(df) if args.stage == "dev" else None
    split_path = settings.data_dir / "splits" / f"{_split_name(cfg)}.json"
    if args.stage == "policies":
        if not cfg.get("selection_space") or args.methods or args.force:
            raise ConfigError("--stage policies requires the complete research configuration")
        if not split_path.is_file():
            raise ConfigError("--stage policies requires an existing dev split")
    split = _split(cfg, df, split_path, df_hash)
    if not synthetic and args.stage == "holdout":
        protected_split = settings.data_dir / "splits" / "exp1.json"
        if ((settings.data_dir / "runs" / "exp1_base").exists()
                and protected_split.is_file()
                and Split.load(protected_split).fingerprint() == split.fingerprint()):
            raise ConfigError("общий защищённый holdout требует --api-profile")
    if args.stage in {"holdout", "policies"}:
        reuse_completed = getattr(args, 'reuse_completed', False)
        holdout_cfg = cfg if cfg.get("selection_space") and not reuse_completed else {**cfg, "methods": selected}
        _holdout_all(holdout_cfg, df, split, settings, beta, results_dir, df_hash, args.force, args.dev_sources, names, probe_context=probe_context,
                     policies_only=args.stage == "policies", reuse_completed=reuse_completed)
    else:
        dev_frame = df.set_index(df["id"].astype(str), drop=False).loc[split.dev_ids].copy()
        dev_frame["group"] = dev_frame.index.map(split.groups)
        research = _prepare_research_dev(cfg, dev_frame, split, settings, probe_context=probe_context) if cfg.get("selection_space") else None
        failed = []
        for spec in selected:
            method = str(spec.get("method"))
            run_dir = settings.data_dir / "runs" / name / method
            out_dir = results_dir / name / method / "dev"
            try:
                if (run_dir / 'dev.json').exists() and not args.new_dev:
                    dev, state = _load_dev(run_dir, spec, split, df_hash, beta, settings)
                    if dev.final_state.get('context') != _protocol_context(cfg):
                        raise HarnessError('experiment/search protocol changed; use --new-dev')
                    from appeals.eval.harness import preflight_holdout_sources
                    preflight_holdout_sources([(spec, dev)], df, split, settings, beta=beta,
                                              n_boot=int(cfg.get('bootstrap', {}).get('n_boot', 2000)))
                    if not all((out_dir / item).is_file() for item in ('manifest.json', 'metrics.json')):
                        _recover_dev_export(state, run_dir, out_dir, raw_index)
                    files = {'dev_oof.csv': run_dir / 'dev_oof.csv',
                             **{item: out_dir / item for item in ('manifest.json', 'metrics.json')}}
                    checksums = state.get('dev_checksums')
                    if checksums is not None:
                        if checksums != {name: hashlib.sha256(path.read_bytes()).hexdigest()
                                         for name, path in files.items()}:
                            raise HarnessError('dev checkpoint or export changed; use --new-dev')
                    else:
                        raise HarnessError('legacy dev has no checksums; preserve saved results')
                    print(f'dev {method}: совместимый результат сохранён -> {out_dir}')
                    continue
                _dev(cfg, spec, dev_frame, split, settings, beta, run_dir, out_dir, df_hash,
                     raw_index=raw_index, research=research)
            except BudgetError:
                raise
            except CLEAN_ERRORS as err:  # остальные методы прогоняются; сообщения без ID и текстов
                print(f"dev {method}: не завершён — {err}", file=sys.stderr)
                failed.append(method)
        if failed:
            _fail(f"dev не завершён для {len(failed)} из {len(names)} методов: {', '.join(failed)}")
    if args.force and args.stage == "holdout":
        print(f"--force: повторная оценка отложенной выборки записана в {settings.data_dir / 'locks' / 'overrides.log'}; "
              "укажите причину повтора в журнале экспериментов")


def _run_grouped_smoke(args, cfg, settings, synthetic, results_dir, names):
    import fcntl

    from appeals.experiments.grouped import components_for

    if not synthetic or args.stage not in {'dev', 'holdout'} or args.force or args.new_dev or args.dev_sources:
        raise ConfigError('групповая проверка требует синтетики и текущего комплекта dev/holdout')
    if cfg.get('selection_space') or cfg.get('split', {}).get('n_repeats') != 1:
        raise ConfigError('групповая проверка требует одного прохода OOF и фиксированных компонентов')
    components = components_for(names)
    if set(components) - {spec['method'] for spec in cfg['methods']}:
        raise ConfigError('в конфиге отсутствуют компоненты выбранных методов')
    for spec in cfg['methods']:
        if spec['method'] in {'llm_zero', 'llm_few', 'llm_verify'} and (
                spec.get('n_runs') != 3 or spec.get('scoring_mode') != 'votes'):
            raise ConfigError('групповая проверка требует трёх голосов каждого LLM-компонента')
    settings.data_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (settings.data_dir / 'grouped-smoke.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _grouped_smoke_stage(args, cfg, settings, results_dir, names, components)
        if getattr(args, 'finish_cycle', False):
            compare_results(argparse.Namespace(experiment=args.config, data='synthetic',
                                               results_dir=results_dir, sources=None))
            directory = results_dir / cfg['name']
            figures(argparse.Namespace(experiment=cfg['name'], results_dir=results_dir,
                                       out=directory / 'figures', tables_out=directory / 'tables',
                                       report_config=cfg['report']))


def _grouped_smoke_stage(args, cfg, settings, results_dir, names, components):
    from appeals.experiments.grouped import ROUTES
    from appeals.experiments.grouped_smoke import publish_routes, publish_three_way

    routes = [name for name in names if name in ROUTES]
    df = _load_data(cfg, settings, synthetic=True)
    split_path = settings.data_dir / 'splits' / f'{_split_name(cfg)}.json'
    split = _split(cfg, df, split_path, data_hash(df), create=args.stage == 'dev')
    if args.stage == 'holdout' and routes:
        state = settings.data_dir / 'runs' / cfg['name']
        if any(not (state / name / 'dev.json').is_file() for name in routes):
            raise HarnessError('для составных методов сначала выполните dev')
        publish_routes(cfg, df, split, settings.data_dir, results_dir, routes, 'dev')
    if args.stage == 'holdout':
        for name in set(names) & set(cfg['three_way_registry']['methods']):
            if not (settings.data_dir / 'runs' / cfg['name'] / name / 'three-way-dev.json').is_file():
                raise HarnessError(f'holdout {name}: сначала зафиксируйте политики на dev')
        publish_three_way(cfg, df, split, settings.data_dir, names, 'dev')
    component_args = argparse.Namespace(**{
        **vars(args), 'methods': list(components), 'reuse_completed': True,
    })
    _run_config(component_args, dict(cfg), settings, True, results_dir, grouped_components=True)
    publish_routes(cfg, df, split, settings.data_dir, results_dir, routes, args.stage)
    publish_three_way(cfg, df, split, settings.data_dir, names, args.stage)


def curve(args: argparse.Namespace) -> int:
    from appeals.experiments.curve_run import CurveEligibilityError, execute

    try:
        synthetic = args.data == 'synthetic'
        root = Path(args.results_dir or SMOKE_RESULTS_DIR)
        settings = load_settings(Path('.env'), state_dir=root / '_state' if synthetic else None)
        if synthetic:
            _check_synthetic_output(root)
        if synthetic or args.fake:
            settings = dataclasses.replace(settings, fake_backends=True)
        if settings.fake_backends and not synthetic:
            raise ConfigError('fake backends require synthetic data')
        plan = getattr(args, 'plan', False)
        from appeals.config import load_experiment_config
        cfg = load_experiment_config(Path(args.config))
        _path_component(cfg.get('name'), 'name')
        _split_name(cfg)
        result = execute(Path(args.config), settings, synthetic=synthetic,
                         probe_context_path=getattr(args, 'probe_context', None), plan=plan)
        if plan:
            print(json.dumps(result, ensure_ascii=False))
            return 0
        print('Кривая обучения dev сохранена в каталоге состояния')
    except CurveEligibilityError as err:
        _fail(str(err))
    except (*CLEAN_ERRORS, OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as err:
        detail = type(err).__name__
        if isinstance(err, OSError) and err.errno is not None:
            detail += f', errno={err.errno}'
        _fail(f'не удалось выполнить кривую обучения ({detail})')
    return 0


def check_data(args: argparse.Namespace) -> int:
    try:
        _check_data(args)
    except CLEAN_ERRORS as err:
        _fail(str(err))
    return 0


def _check_data(args: argparse.Namespace) -> None:
    """Только чтение и агрегаты: ни ID, ни текстов в выводе; на диск ничего не пишется."""
    synthetic = args.data == "synthetic"
    settings = load_settings(Path(".env"), state_dir=SMOKE_RESULTS_DIR / "_state" if synthetic else None)
    if synthetic:
        _check_synthetic_output(SMOKE_RESULTS_DIR)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    data = _data_config(cfg, synthetic)
    base = _data_base(data, settings)
    df = _load_labeled_data(data, base)
    rule = LabelRule.from_yaml(base / data["rule"])
    for name in data["labeled"]:
        print(f"{name}: строк {len(load_labeled([base / name], rule))}")
    print(f"всего: {_counts(df)}")
    for flag, title in ((True, "да"), (False, "нет")):
        print(f"banks={title}: {_counts(df[df['banks'] == flag])}")
    given = cfg.get("split") or {}
    threshold = given.get("near_dup_threshold", DEFAULT_THRESHOLD)
    groups = _groups(df, {"near_dup_threshold": threshold})
    print(f"отчёт о группах: {group_report(groups, df.label.to_numpy())}")
    counts = pd.Series(list(groups)).value_counts()
    multi = counts[counts >= 2]
    print(f"почти-дубли (порог {threshold}): групп из 2+ текстов {len(multi)}, текстов в них {int(multi.sum())}")
    path = settings.data_dir / "splits" / f"{_split_name(cfg)}.json"
    if not path.exists():
        state = "нет"
    elif Split.load(path).params.get("data_hash") == data_hash(df):
        state = "совпадает с данными"
    else:
        state = "data_hash не совпадает — перестроить осознанно"
    print(f"разбиение {path.name}: {state}")


def compare_results(args: argparse.Namespace, *, synthetic_archive: Path | None = None) -> int:
    from appeals.experiments.exp1 import compare
    from appeals.experiments.protocol import comparison_protocol

    try:
        path = Path(args.experiment)
        if path.suffix != '.yaml':
            path = REPO_ROOT / 'experiments/configs' / f'{args.experiment}.yaml'
        from appeals.config import load_experiment_config
        cfg = load_experiment_config(path)
        _path_component(cfg.get('name'), 'name')
        for source in args.sources or []:
            _path_component(source, 'source')
        for spec in cfg['methods']:
            _path_component(spec.get('method'), 'method')
        _prepare_grouped_config(cfg)
        _apply_declared_statistics(cfg)
        synthetic = args.data == 'synthetic'
        if cfg.get('grouped_smoke') and (not synthetic or args.sources):
            raise ConfigError('compare: групповой профиль требует локального синтетического комплекта')
        root = Path(args.results_dir or (SMOKE_RESULTS_DIR if synthetic else RESULTS_DIR))
        settings = load_settings(Path('.env'), state_dir=root / '_state' if synthetic else None)
        if synthetic:
            _check_synthetic_output(root)
        df = _load_data(cfg, settings, synthetic)
        sources = args.sources or [cfg['name']]
        # Сравнение только читает существующее разбиение, новое не строит.
        split_path = settings.data_dir / 'splits' / f"{_split_name(cfg)}.json"
        if not split_path.exists():
            split_path = settings.data_dir / 'splits' / f'{sources[0]}.json'
        split = Split.load(split_path)
        frames, routes, three_way = {}, {}, {}
        if cfg.get('grouped_smoke'):
            from appeals.experiments.grouped import ROUTES, standalone_calls
            from appeals.experiments.grouped_smoke import publish_routes, publish_three_way

            cfg['data_source'] = 'synthetic'
            cfg['_frozen_context'] = {k: v for k, v in cfg.items() if k not in {'name', 'split_name', 'data_source', 'methods'}}
            route_names = [spec['method'] for spec in cfg['methods'] if spec['method'] in ROUTES]
            for name in cfg['three_way_registry']['methods']:
                state = settings.data_dir / 'runs' / cfg['name'] / name
                if not all((state / f'three-way-{stage}.json').is_file() for stage in ('dev', 'holdout')):
                    raise HarnessError(f'compare {name}: отсутствуют политики трёх исходов')
            publish_three_way(cfg, df, split, settings.data_dir, cfg['three_way_registry']['methods'], 'dev')
            publish_three_way(cfg, df, split, settings.data_dir, cfg['three_way_registry']['methods'], 'holdout')
            for name in cfg['three_way_registry']['methods']:
                state = settings.data_dir / 'runs' / cfg['name'] / name
                three_way[name] = json.loads((state / 'three-way-holdout.json').read_text())['results']
            for name in route_names:
                state = settings.data_dir / 'runs' / cfg['name'] / name
                if not all((state / f'{stage}.json').is_file() for stage in ('dev', 'holdout')):
                    raise HarnessError(f'compare {name}: отсутствует завершённый dev/holdout')
            publish_routes(cfg, df, split, settings.data_dir, root, route_names, 'dev')
            publish_routes(cfg, df, split, settings.data_dir, root, route_names, 'holdout')
            for name in route_names:
                state = settings.data_dir / 'runs' / cfg['name'] / name
                saved = json.loads((state / 'holdout.json').read_text())
                routed = saved['payload']['routes_to_second_stage']
                routes[name] = {'components': ROUTES[name], 'policy': saved['policy'],
                                'routes_to_second_stage': routed,
                                'logical_calls_if_executed_separately': standalone_calls(name, len(split.holdout_ids), routed)}
                frames[name] = pd.DataFrame({'id': split.holdout_ids, 'score': saved['decisions']})
        for spec in cfg['methods']:
            name = spec['method']
            if name in routes:
                continue
            choices = [s for s in sources if (root / s / name / 'holdout/manifest.json').is_file()]
            if len(choices) != 1:
                raise HarnessError(f'нужен ровно один источник holdout для {name}')
            source = choices[0]
            directory = root / source / name / 'holdout'
            manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
            if manifest.get('data_source') != ('synthetic' if synthetic else 'real'):
                raise HarnessError('источник данных не совпадает с режимом сравнения')
            if manifest.get('method_spec') != spec:
                raise HarnessError('спецификация метода не совпадает с агрегатами holdout')
            scores_path = settings.data_dir / 'runs' / source / name / 'holdout_scores.csv'
            digest = hashlib.sha256(scores_path.read_bytes()).hexdigest()
            if manifest.get('scores_sha256') != digest:
                raise HarnessError('оценки не соответствуют агрегатам holdout (возможно, выполнен --force)')
            frame = pd.read_csv(scores_path, dtype={'id': str})
            seal_path = scores_path.with_name('holdout_protocol.json')
            if not seal_path.exists():
                dev_state = json.loads(scores_path.with_name('dev.json').read_text(encoding='utf-8'))
                seal_path = _resolve_frozen_directory(dev_state['final_state'], settings.data_dir) / 'protocol.json'
            seal = json.loads(seal_path.read_text(encoding='utf-8'))
            frame.attrs.update(result_dir=directory, scores_sha256=digest, frozen_protocol=seal)
            frames[name] = frame
        compare(root / cfg['name'], frames, df, split, beta=float(cfg.get('beta', .5)),
                beta_robustness=cfg.get('beta_robustness', [.25, 1.]),
                n_boot=int(cfg.get('bootstrap', {}).get('n_boot', 2000)),
                n_permutations=int(cfg.get('bootstrap', {}).get('n_permutations', 99999)),
                comparison_protocol=comparison_protocol(_protocol_context(cfg)), grouped_routes=routes, three_way=three_way,
                synthetic_archive=synthetic_archive)
        if synthetic_archive is None:
            print(f"сравнение {cfg['name']}: агрегаты записаны")
    except (*CLEAN_ERRORS, OSError, ValueError, KeyError) as err:
        # Путь, содержимое повреждённого CSV/JSON и значения полей могут быть закрытыми.
        _fail(str(err) if isinstance(err, CLEAN_ERRORS) else 'не удалось прочитать входы сравнения')
    return 0


def figures(args: argparse.Namespace) -> int:
    from appeals.report.figures import build_figures
    from appeals.report.tables import build_tables

    try:
        paths = build_figures(args.experiment, results_root=Path(args.results_dir), out=Path(args.out), report_config=getattr(args, 'report_config', None))
        paths += build_tables(args.experiment, results_root=Path(args.results_dir), out=Path(args.tables_out), report_config=getattr(args, 'report_config', None))
        print(f'создано рисунков и таблиц: {len(paths)}')
    except (OSError, ValueError, KeyError):
        _fail('не удалось построить материалы: проверьте агрегаты, конфиг и согласование результатов')
    return 0


def check_llm(args: argparse.Namespace) -> int:
    from appeals.models.llm.preflight import (
        check_label_scoring, load_verified_probe_context, private_manifest_path, save_private_manifest,
    )

    try:
        from appeals.config import load_experiment_config
        cfg = load_experiment_config(Path(args.config))
        if not isinstance(cfg, dict):
            raise ConfigError("check-llm requires a YAML mapping")
        label_spec = cfg.get("label_spec", {})
        public = check_label_scoring(None, label_spec)
        if args.probe_context is not None and not args.probes:
            raise ConfigError("--probe-context requires --probes")
        if args.probes or args.private_manifest:
            settings = load_settings(Path(".env"))
            private_manifest_path(settings)
            client, protocol, probe_context = None, None, None
            if args.probes:
                if cfg.get("execution_admitted") is not True:
                    raise ConfigError("probes: author admission required")
                protocol = cfg
                if cfg.get("protocol"):
                    protocol = yaml.safe_load(Path(cfg["protocol"]).read_text(encoding="utf-8"))
                if not isinstance(protocol, dict) or protocol.get("execution_admitted") is not True:
                    raise ConfigError("probes: author admission required")
                if settings.fake_backends or args.probe_context is None:
                    raise ConfigError("probes: real transport requires an explicit verified --probe-context")
                probe_context = load_verified_probe_context(args.probe_context)
                client = LLMClient(settings, cache_path=settings.cache_dir / "model-preflight.sqlite")
            result = check_label_scoring(
                client, label_spec, settings=settings, protocol=protocol, probe_context=probe_context,
                prompt_dir=REPO_ROOT / "experiments" / "prompts",
            )
            save_private_manifest(settings, result)
            if args.probes:
                for key in ("probe_status", "complete"):
                    public["diagnostics"][key] = result["diagnostics"][key]
        print(json.dumps(public, ensure_ascii=False))
    except (ConfigError, LLMConfigError) as err:
        _fail(str(err))
    except (OSError, yaml.YAMLError):
        _fail("не удалось прочитать конфиг или сохранить приватный манифест")
    return 0



def onejev_pilot(args: argparse.Namespace) -> int:
    """Run only fixed synthetic examples; no real-data or holdout access."""
    import time
    from appeals.models.onejev import OneJev, OneJevError

    cases = [
        "Банк не ответил на моё обращение о платеже. Прошу проверить соблюдение правил.",
        "Прошу разъяснить порядок рассмотрения жалобы на кредитную организацию. " * 12,
        "Прошу проверить действия банка при рассмотрении заявления о переводе денежных средств. " * 35,
    ]
    path = Path(args.out)
    if path.exists():
        _fail('файл результата уже существует')
    if args.context_limit <= 0 or not args.model_revision.strip() or not args.engine_revision.strip():
        _fail('укажите ревизии и положительный предел контекста')
    try:
        model = OneJev(port=args.port, max_chars=args.max_chars)
    except ValueError:
        _fail('некорректный порт или предел длины')
    result = {'status': 'started', 'model_revision': args.model_revision,
              'engine_revision': args.engine_revision, 'declared_quantization': args.quantization,
              'context_limit_tokens': args.context_limit, 'input_contract': model.frozen_state(),
              'batch_size': 1, 'warmup': 0, 'cases': [], 'started_unix': time.time()}
    try:
        for index, text in enumerate(cases):
            start = time.monotonic()
            score = float(model.predict_proba([text], None)[0])
            result['cases'].append({'case': index + 1, 'characters': len(text),
                                    'score': score, 'seconds': time.monotonic() - start})
        result['status'] = 'completed'
    except OneJevError:
        result['status'] = 'failed'
        result['error'] = 'local backend failure or invalid input'
    result['finished_unix'] = time.time()
    try:
        with path.open('x', encoding='utf-8') as output:
            json.dump(result, output, ensure_ascii=False, indent=2)
    except OSError:
        _fail('не удалось сохранить результат пилота')
    if result['status'] != 'completed':
        _fail('пилот OneJev не завершён; проверьте локальный сервер')
    print('Пилот OneJev завершён; синтетические оценки записаны')
    return 0


def exp3_smoke(args: argparse.Namespace) -> int:
    """Exercise the frozen three-outcome lifecycle on the bundled synthetic corpus."""
    from appeals.eval.harness import bind_dev_protocol, bind_three_way_policies, run_holdout
    from appeals.experiments.exp3 import operating_points

    root = Path(args.out)
    try:
        load_settings(Path('.env'), state_dir=root / '_state')
        _check_synthetic_output(root)
        root.mkdir(parents=True, exist_ok=False)
        settings = Settings(data_dir=root / '_state', cache_dir=root / '_state' / 'cache', fake_backends=True)
        df = _load_data({}, settings, synthetic=True)
        groups = near_duplicate_groups(df['text'].tolist())
        split = make_split(df, groups, holdout_frac=.5, n_folds=3, n_repeats=2)
        spec = {'method': 'tfidf_lr'}
        scenarios = [{'x': 1., 'y_max': 0., 'basis': 'synthetic technical scenario; not deployment requirements'}]
        dev = run_dev(spec, df, split, settings, n_boot=20)
        protocol = yaml.safe_load((REPO_ROOT / 'experiments/configs/protocol.yaml').read_text(encoding='utf-8'))
        protocol['three_outcomes'] = {**protocol['three_outcomes'], 'methods': [spec['method']],
                                      'scenarios': scenarios}
        bind_dev_protocol(dev, {'declared_protocol': protocol, 'bootstrap': {'n_boot': 20}}, [])
        source_hash = dev.final_state['protocol_hash']
        bind_three_way_policies(spec, dev, df, split, settings, scenarios,
                                lock_dir=settings.data_dir / 'locks', n_boot=20)
        result = run_holdout(spec, dev, df, split, settings, settings.data_dir / 'locks', n_boot=20)
        artifact = result.three_way_artifact
        if artifact is None:
            raise HarnessError("отсутствует артефакт трёх исходов")
        points = json.loads(operating_points(artifact).to_json(orient='records'))
        summary = {'data_source': 'synthetic', 'deployment_point_admitted': False,
                   'source_protocol_hash': source_hash,
                   'protocol_hash': artifact.protocol_hash, 'scenarios': points}
        (root / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    except (OSError, ValueError, *CLEAN_ERRORS):
        _fail('синтетический эксперимент 3 не завершён; укажите новый каталог и проверьте состояние')
    print('Синтетический эксперимент 3 завершён; эксплуатационная точка не назначена')
    return 0


def nested_api_preflight(args) -> int:
    import asyncio
    import logging

    from dotenv import load_dotenv

    from appeals.experiments.nested_api_plan import plan_fingerprints, schedule_bytes
    from appeals.experiments.nested_api_probe import probe
    from appeals.experiments.nested_cache import digest
    from appeals.experiments.nested_plan import build_plan, load_profile
    from appeals.experiments.protocol import atomic_json

    try:
        if args.probe != (args.approval is not None):
            raise ValueError("требуются --probe и --approval вместе")
        raw, profile = load_profile(REPO_ROOT, args.config)
        # Bind the observed backend offline too, with no credential or URL in the report.
        load_dotenv(Path(".env"), override=False)
        has_private_state = bool(os.environ.get("APPEALS_DATA_DIR"))
        settings = load_settings(state_dir=(
            args.out.parent if not has_private_state and args.data == "synthetic" and not args.probe else None
        ))
        out = args.out.parent.resolve(strict=True) / args.out.name
        if out.is_relative_to(REPO_ROOT):
            raise ValueError("требуется выходной каталог вне репозитория")
        if args.probe or args.data == "dev":
            private = settings.data_dir.resolve(strict=True)
            if private.is_relative_to(REPO_ROOT) or not out.is_relative_to(private):
                raise ValueError("требуется защищённый выходной каталог")
            for path in (args.dev_config, args.approval):
                if path is not None and not path.resolve(strict=True).is_relative_to(private):
                    raise ValueError("требуется защищённая конфигурация")
        if args.data == "synthetic":
            if args.dev_config is not None:
                raise ValueError("несовместимый режим данных")
            data = SYNTHETIC_DATA
            base = REPO_ROOT / data["dir"]
        else:
            if args.dev_config is None:
                raise ValueError("требуется конфигурация выделенного набора dev")
            data = _data_config(yaml.safe_load(args.dev_config.read_bytes()), False)
            base = private / data.get("dir", "")
            for name in (data["rule"], *data["labeled"]):
                if not (base / name).resolve(strict=True).is_relative_to(private):
                    raise ValueError("вход находится вне защищённой среды")
        frame = _load_labeled_data(data, base)
        plan = build_plan(REPO_ROOT, raw, profile, frame, base / data["rule"])
        schedule, shapes = schedule_bytes(plan, frame)
        identity = dict(
            backend=digest([settings.llm_base_url, settings.llm_model, settings.llm_deployment_version,
                            settings.llm_api_key]),
            deployment_version_declared=bool(settings.llm_deployment_version),
            private_state_sha256=digest(str(settings.data_dir.resolve())) if has_private_state else None,
            data_mode=args.data, fingerprints=plan_fingerprints(plan), schedule_sha256=digest(schedule),
        )
        report = dict(identity=identity, plan_sha256=digest(identity), schedule=schedule,
                      execution_admitted=False, status="local_plan",
                      size_unit="utf8_message_content_excluding_roles_and_framing",
                      limitation="synthetic_coverage_does_not_establish_real_token_context")
        out.mkdir(mode=0o700)
        target = out / "report.json"
        if args.probe:
            approval = yaml.safe_load(args.approval.read_bytes())
            log_level = logging.root.manager.disable
            logging.disable(max(log_level, logging.CRITICAL))
            try:
                asyncio.run(probe(settings, approval, shapes, report, target))
            finally:
                logging.disable(log_level)
        else:
            atomic_json(target, report)
    except Exception:
        # Paths, validation errors and API exceptions can contain protected information.
        print("Предварительная проверка отклонена", file=sys.stderr)
        return 2
    print("Закрытый отчёт предварительной проверки сохранён. Основной запуск заблокирован.")
    return 2 if report["status"] == "probe_blocked" else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="appeals.cli", description="Прогон эксперимента")
    sub = parser.add_subparsers(dest="command", required=True)
    nested = sub.add_parser("nested-plan", help="Проверка профиля вложенной CV на синтетике")
    nested.add_argument("config", type=Path)
    nested.add_argument("--out", required=True, type=Path)
    nested.add_argument("--max-requests", type=int)
    nested.add_argument("--data", choices=["synthetic", "real"], default="synthetic")
    api_preflight = sub.add_parser("nested-api-preflight", help="план и отдельные синтетические пробы API")
    api_preflight.add_argument("config", type=Path)
    api_preflight.add_argument("--out", type=Path, required=True)
    api_preflight.add_argument("--data", choices=["synthetic", "dev"], required=True)
    api_preflight.add_argument("--dev-config", type=Path)
    api_preflight.add_argument("--probe", action="store_true")
    api_preflight.add_argument("--approval", type=Path)
    comparison = sub.add_parser("nested-comparison-smoke", help="бинарное сравнение внешних решений на синтетике")
    comparison.add_argument("config", type=Path)
    comparison.add_argument("--out", required=True, type=Path)
    comparison.add_argument("--include-average", action="store_true")
    cycle = sub.add_parser("nested-cycle-smoke", help="полное вложенное сравнение на синтетике")
    cycle.add_argument("config", type=Path)
    cycle.add_argument("--out", required=True, type=Path)
    nested_render = sub.add_parser("nested-render", help="таблицы из готового синтетического агрегата")
    nested_render.add_argument("aggregate", type=Path)
    nested_render.add_argument("--out", required=True, type=Path)
    baselines = sub.add_parser("nested-baselines-smoke", help="синтетическая вложенная оценка базовых процедур")
    baselines.add_argument("config", type=Path)
    baselines.add_argument("--out", required=True, type=Path)
    llm_nested = sub.add_parser("nested-llm-smoke", help="синтетическая вложенная оценка самостоятельных LLM")
    llm_nested.add_argument("config", type=Path)
    llm_nested.add_argument("--out", required=True, type=Path)
    routing_nested = sub.add_parser("nested-routing-smoke", help="синтетическая вложенная оценка каскада и гибрида")
    routing_nested.add_argument("config", type=Path)
    routing_nested.add_argument("--out", required=True, type=Path)
    onejev_nested = sub.add_parser("nested-onejev-smoke", help="синтетическая вложенная оценка OneJev")
    onejev_nested.add_argument("config", type=Path)
    onejev_nested.add_argument("--out", required=True, type=Path)
    onejev_nested.add_argument("--include-average", action="store_true")
    p_onejev_compare = sub.add_parser('onejev-compare-smoke', help='синтетическое сравнение OneJev и LLM')
    p_onejev_compare.add_argument('--out', required=True, help='новый каталог результата')
    p_exp3 = sub.add_parser('exp3-smoke', help='полный сценарий эксперимента 3 на синтетике')
    p_exp3.add_argument('--out', required=True, help='новый каталог для синтетического состояния')
    p_pilot = sub.add_parser('onejev-pilot', help='локальный пилот OneJev на фиксированной синтетике')
    p_pilot.add_argument('--out', required=True, help='новый JSON-файл результата вне репозитория')
    p_pilot.add_argument('--model-revision', required=True)
    p_pilot.add_argument('--engine-revision', required=True)
    p_pilot.add_argument('--quantization', required=True, choices=['Q4_K_M'])
    p_pilot.add_argument('--context-limit', type=int, required=True, help='предел контекста сервера в токенах')
    p_pilot.add_argument('--max-chars', type=int, default=4096)
    p_pilot.add_argument('--port', type=int, default=8000)
    p_benchmark = sub.add_parser(
        "llm-api-benchmark",
        help="ограниченный синтетический замер LLM API",
        description="До трёх последовательных синтетических запросов к настроенному LLM API. "
                    "Печатает JSON с временем и расходом токенов. null означает, что итог неизвестен.",
    )
    p_benchmark.add_argument("--out", type=Path, help="новый JSON-файл отчёта вне репозитория")
    p_llm = sub.add_parser("check-llm", help="synthetic-only label scoring contract preflight")
    p_llm.add_argument("config")
    p_llm.add_argument("--private-manifest", action="store_true",
                       help="проверить локальный эмбеддер и сохранить диагностику в APPEALS_DATA_DIR")
    p_llm.add_argument("--probes", action="store_true",
                       help="выполнить допущенные технические пробы и сохранить приватную диагностику")
    p_llm.add_argument("--probe-context", type=Path,
                       help="приватный YAML с tokenizer_path, tokenizer_fingerprint и context_window")
    p_run = sub.add_parser("run", help="прогнать методы из конфига")
    p_run.add_argument("config", help="YAML-конфиг эксперимента")
    p_run.add_argument("--stage", choices=["plan", "dev", "policies", "holdout", "cycle"], required=True,
                       help="cycle: выполнить dev и holdout на синтетике; для полного группового профиля построить сравнение")
    p_run.add_argument("--plan-outer-repeats", type=int, choices=range(4),
                       help="в расчёте плана: 0 — только итоговый подбор на dev, по умолчанию 3 повтора")
    p_run.add_argument("--api-profile", type=Path, help="приватный допуск группового API")
    p_run.add_argument("--votes-dir", type=Path, help="существующий приватный каталог dev-голосов")
    p_run.add_argument("--policies-dir", type=Path, help="приватный каталог dev-политик")
    p_run.add_argument("--base-python", type=Path, help="интерпретатор замороженных базовых моделей")
    p_run.add_argument("--base-source", type=Path, help="src замороженных базовых моделей")
    p_run.add_argument("--force", action="store_true",
                       help="повторно оценить отложенную выборку (пишется в overrides.log; агрегаты — в holdout-N/)")
    p_run.add_argument('--new-dev', action='store_true', help='явно выполнить новый dev вместо сохранённого')
    p_run.add_argument("--results-dir", "--out", dest="results_dir",
                       help="куда писать агрегаты (по умолчанию experiments/results; с --data synthetic — "
                            "experiments/results/smoke)")
    p_run.add_argument("--data", choices=["synthetic"],
                       help="synthetic: данные из data/synthetic-sample, состояние в <out>/_state (дымовой прогон)")
    p_run.add_argument("--fake", action="store_true", help="подделки вместо эмбеддера (и LLM) — для дымового прогона")
    p_run.add_argument('--methods', nargs='+', help='выбрать методы из конфига (продолжить частичный holdout)')
    p_run.add_argument('--dev-sources', nargs='+', help='имена прежних dev-прогонов; состав и fingerprints проверяются')
    p_curve = sub.add_parser('curve', help='кривая обучения на dev во вложенной групповой CV')
    p_curve.add_argument('config')
    p_curve.add_argument('--data', choices=['synthetic'])
    p_curve.add_argument('--fake', action='store_true')
    p_curve.add_argument('--plan', action='store_true', help='проверить фолды и посчитать бюджет базовых методов')
    p_curve.add_argument('--out', dest='results_dir')
    for research_parser in (p_run, p_curve):
        research_parser.add_argument('--probe-context', type=Path, help='приватный YAML проверенного токенизатора и окна контекста')
    p_compare = sub.add_parser('compare', help='парные сравнения по сохранённым оценкам holdout')
    p_compare.add_argument('experiment', help='имя эксперимента или путь к YAML')
    p_compare.add_argument('--data', choices=['synthetic'])
    p_compare.add_argument('--results-dir', '--out', dest='results_dir')
    p_compare.add_argument('--sources', nargs='+', help='имена прогонов с агрегатами и оценками; по умолчанию имя эксперимента')
    p_figures = sub.add_parser('figures', help='PNG 300 dpi и таблицы из агрегатов сравнения')
    p_figures.add_argument('experiment')
    p_figures.add_argument('--results-dir', default=str(RESULTS_DIR))
    p_figures.add_argument('--out', default=str(REPO_ROOT / 'build/generated'))
    p_figures.add_argument('--tables-out', default=str(REPO_ROOT / 'build/generated'))
    p_check = sub.add_parser("check-data", help="проверить выгрузки и вывести агрегаты (ничего не пишет)")
    p_check.add_argument("config", help="YAML-конфиг эксперимента")
    p_check.add_argument("--data", choices=["synthetic"], help="synthetic: данные из data/synthetic-sample")
    args = parser.parse_args(argv)
    if args.command == "nested-api-preflight":
        return nested_api_preflight(args)
    if args.command == "nested-plan":
        from appeals.experiments.nested_plan import prepare

        try:
            if args.data != "synthetic":
                raise ValueError("защищённый запуск требует отдельного допуска автора")
            _check_synthetic_output(args.out)
            plan, _ = prepare(REPO_ROOT, args.config, args.out, dict(SYNTHETIC_DATA),
                              max_requests=args.max_requests)
        except (ValueError, OSError, yaml.YAMLError) as error:
            print(f"ошибка: {error}", file=sys.stderr)
            return 2
        budget = plan["budget"]
        print(f"Логических вызовов {budget['logical']}, уникальных запросов {budget['unique']}, "
              f"верхняя граница исполнения {budget['execution_bound']}")
        return 0
    if args.command == "nested-render":
        from appeals.experiments.nested_render import render

        try:
            _check_synthetic_output(args.out)
            _check_synthetic_output(args.aggregate)
            render(json.loads(args.aggregate.read_bytes()), args.out)
        except (ConfigError, ValueError, OSError, LookupError, TypeError, AttributeError) as error:
            print(f"ошибка: {error}", file=sys.stderr)
            return 2
        return 0
    if args.command in ("nested-cycle-smoke", "nested-comparison-smoke"):
        from appeals.experiments.nested_comparison import collect
        from appeals.experiments.nested_plan import prepare
        from appeals.experiments.protocol import atomic_bytes
        from appeals.models.onejev import OneJevError

        full_cycle = args.command == "nested-cycle-smoke"
        try:
            _check_synthetic_output(args.out)
            if full_cycle and args.out.exists() and any(args.out.iterdir()):
                raise ValueError("укажите пустой каталог результата")
            plan, dev = prepare(REPO_ROOT, args.config, args.out, dict(SYNTHETIC_DATA),
                                include_onejev_average=False if full_cycle else args.include_average)
            if full_cycle:
                from appeals.experiments.nested_baselines import run_baselines
                from appeals.experiments.nested_cache import RequestCache, digest
                from appeals.experiments.nested_llm import run_llm
                from appeals.experiments.nested_onejev import run_onejev
                from appeals.experiments.nested_routing import run_routing

                run_baselines(plan, dev, args.out / "baselines")
                with RequestCache(args.out, digest(plan)) as cache:
                    run_llm(plan, dev, args.out / "llm", cache)
                    run_routing(plan, dev, args.out / "routing", cache)
                run_onejev(plan, dev, args.out)
            report = collect(plan, dev, args.out)
            report["kind"] = "synthetic_nested_comparison"
            content = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
            atomic_bytes(args.out / "binary-comparison.json", content.encode())
            if full_cycle:
                from appeals.experiments.nested_render import render

                render(report, args.out / "tables")
        except (BudgetError, ConfigError, OneJevError, ValueError, OSError, yaml.YAMLError) as error:
            print(f"ошибка: {error}", file=sys.stderr)
            return 2
        print(report["status"])
        return 0 if report["status"] == "complete" else 2
    if args.command == "nested-baselines-smoke":
        from appeals.experiments.nested_baselines import execute

        try:
            _check_synthetic_output(args.out)
            execute(REPO_ROOT, args.config, args.out, dict(SYNTHETIC_DATA))
        except (ConfigError, ValueError, OSError, yaml.YAMLError) as error:
            print(f"ошибка: {error}", file=sys.stderr)
            return 2
        print("Синтетическая вложенная оценка базовых процедур завершена")
        return 0
    if args.command == "nested-llm-smoke":
        from appeals.experiments.nested_llm import execute

        try:
            _check_synthetic_output(args.out)
            execute(REPO_ROOT, args.config, args.out, dict(SYNTHETIC_DATA))
        except (BudgetError, ConfigError, ValueError, OSError, yaml.YAMLError) as error:
            print(f"ошибка: {error}", file=sys.stderr)
            return 2
        print("Синтетическая вложенная оценка самостоятельных LLM завершена")
        return 0
    if args.command == "nested-routing-smoke":
        from appeals.experiments.nested_routing import execute

        try:
            _check_synthetic_output(args.out)
            execute(REPO_ROOT, args.config, args.out, dict(SYNTHETIC_DATA))
        except (BudgetError, ConfigError, ValueError, OSError, yaml.YAMLError) as error:
            print(f"ошибка: {error}", file=sys.stderr)
            return 2
        print("Синтетическая вложенная оценка каскада и гибрида завершена")
        return 0
    if args.command == "nested-onejev-smoke":
        from appeals.experiments.nested_onejev import execute
        from appeals.models.onejev import OneJevError

        try:
            _check_synthetic_output(args.out)
            execute(REPO_ROOT, args.config, args.out, dict(SYNTHETIC_DATA), include_average=args.include_average)
        except (ValueError, OneJevError, OSError, yaml.YAMLError) as error:
            print(f"ошибка: {error}", file=sys.stderr)
            return 2
        print("Синтетическая вложенная оценка OneJev завершена")
        return 0
    if args.command == 'onejev-compare-smoke':
        from appeals.experiments.onejev_smoke import execute
        try:
            load_settings(Path('.env'), state_dir=Path(args.out) / '_state')
            _check_synthetic_output(Path(args.out))
            execute(Path(args.out))
        except FileExistsError:
            _fail('укажите новый каталог результата')
        except Exception:
            _fail('синтетическое сравнение не завершено; проверьте summary.json')
        print('Синтетическое сравнение завершено')
        return 0
    if args.command == 'exp3-smoke':
        return exp3_smoke(args)
    if args.command == "onejev-pilot":
        return onejev_pilot(args)
    if args.command == "llm-api-benchmark":
        from appeals.models.llm.benchmark import llm_api_benchmark

        if args.out is None:
            return llm_api_benchmark()
        try:
            parent = args.out.parent.resolve(strict=True)
            if any(directory.samefile(REPO_ROOT) for directory in (parent, *parent.parents)):
                _fail("укажите путь для отчёта вне репозитория")
            with (parent / args.out.name).open("x", encoding="utf-8") as output:
                return llm_api_benchmark(output)
        except FileExistsError:
            _fail("файл отчёта уже существует")
        except (OSError, RuntimeError, ValueError):
            _fail("не удалось сохранить отчёт синтетического замера")
    if args.command == "check-llm":
        return check_llm(args)
    if args.command == 'compare':
        return compare_results(args)
    if args.command == 'figures':
        return figures(args)
    if args.command == 'curve':
        return curve(args)
    return check_data(args) if args.command == "check-data" else run(args)


if __name__ == "__main__":
    raise SystemExit(main())
