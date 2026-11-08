"""Прогон эксперимента: `python -m appeals.cli run CONFIG --stage dev|holdout [--force]`.

Дымовой прогон конфига без данных Банка: `--data synthetic --fake --out DIR` — данные и правило метки из
data/synthetic-sample (блок `data` конфига игнорируется), подделки вместо эмбеддера, всё состояние (разбиение,
оценки, замки, кэш) — в `DIR/_state`, APPEALS_DATA_DIR не нужен и не затрагивается. Без `--out` синтетика
пишется в experiments/results/smoke (в .gitignore). Подделки (`--fake`, APPEALS_FAKE_BACKENDS) допустимы только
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
import sys
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
import yaml

from appeals.config import ConfigError, Settings, load_settings
from appeals.data.groups import DEFAULT_THRESHOLD, near_duplicate_groups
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
    lock_holdout,
    prepare_holdout,
    run_dev,
    score_holdout,
    set_lock_status,
)
from appeals.eval.results import RawLeakError, git_commit, write_results
from appeals.models.base import CostLog
from appeals.models.llm.client import LLMConfigError, LLMUnavailableError
from appeals.models.registry import UnknownMethodError, uses_llm

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "experiments" / "results"
SMOKE_RESULTS_DIR = RESULTS_DIR / "smoke"  # в .gitignore: числа на синтетике — не результаты
SYNTHETIC_DATA = {"dir": "data/synthetic-sample", "labeled": ["banks.jsonl", "other.jsonl"],
                  "rule": "label_rule.yaml"}
SPLIT_KEYS = ("holdout_frac", "n_folds", "n_repeats", "near_dup_threshold")
# Ошибки, о которых достаточно одной строки: сообщения не содержат ID и текстов.
# LLM-ошибки — только код статуса, без тела ответа провайдера (вывод прогона попадает в журнал в git).
CLEAN_ERRORS = (ConfigError, DataValidationError, SplitError, HarnessError, RawLeakError, UnknownMethodError,
                LLMConfigError, LLMUnavailableError)


def _fail(message: str) -> None:
    print(f"ошибка: {message}", file=sys.stderr)
    raise SystemExit(2)


def _load_data(cfg: dict, settings: Settings, synthetic: bool = False) -> pd.DataFrame:
    data = SYNTHETIC_DATA if synthetic else cfg["data"]
    base = REPO_ROOT / data["dir"] if data.get("dir") else settings.data_dir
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


def _split(cfg: dict, df: pd.DataFrame, path: Path, df_hash: str) -> Split:
    given = cfg.get("split") or {}
    unknown = sorted(set(given) - {*SPLIT_KEYS, "seed"})
    if unknown:
        raise SplitError(f"неизвестные ключи split: {', '.join(map(str, unknown))}; "
                         f"допустимые: {', '.join((*SPLIT_KEYS, 'seed'))}")
    params = {"holdout_frac": 0.5, "n_folds": 5, "n_repeats": 3, "near_dup_threshold": DEFAULT_THRESHOLD,
              "seed": DEFAULT_SEED, **given}
    if path.exists():
        split = Split.load(path)
        if split.params.get("data_hash") != df_hash:
            raise SplitError(
                f"данные изменились с момента построения разбиения {path.name} (data_hash не совпадает): "
                "перестройте разбиение осознанно — удалите файл и запустите --stage dev; новая оценка "
                "отложенной выборки попадёт в holdout_access.log с новым отпечатком разбиения"
            )
        saved = {**{k: split.params.get(k) for k in SPLIT_KEYS}, "seed": split.seed}
        if saved != {k: params[k] for k in (*SPLIT_KEYS, "seed")}:
            raise SplitError(f"параметры split в конфиге не совпадают с сохранённым разбиением {path.name}")
        return split
    split = make_split(df, _groups(df, params), **params, data_hash=df_hash)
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
            "cost_per_item": cost.per_item(n), "frozen": frozen}


def _llm_identity(spec: dict, settings: Settings) -> dict | None:
    """Модель и хост LLM для `dev.json` (вне git); None — метод без LLM; подделка — `{"fake": True}`."""
    if not uses_llm(spec):
        return None
    if settings.fake_backends:
        return {"fake": True}
    return {"model": settings.llm_model, "host": urlsplit(settings.llm_base_url or "").netloc}


def _dev(cfg, spec, df, split, settings, beta, run_dir, out_dir, df_hash) -> None:
    dev = run_dev(spec, df, split, settings, beta)
    digest = config_hash(spec, dev.frozen, split.fingerprint(), df_hash)
    run_dir.mkdir(parents=True, exist_ok=True)
    dev.oof.to_csv(run_dir / "dev_oof.csv", index=False)
    state = {"method_spec": spec, "split_fingerprint": split.fingerprint(), "data_hash": df_hash, "beta": beta,
             "threshold": dev.threshold, "thresholds_by_repeat": dev.thresholds_by_repeat,
             "dev_metrics": dev.dev_metrics, "frozen": dev.frozen, "cost": vars(dev.cost),
             "git_commit": git_commit(), "llm": _llm_identity(spec, settings)}
    (run_dir / "dev.json").write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    payload = {"stage": "dev", "method": spec["method"], "hypotheses": cfg.get("hypotheses", []),
               "threshold": dev.threshold, "thresholds_by_repeat": dev.thresholds_by_repeat,
               "metrics": dev.dev_metrics, "n_dev": len(split.dev_ids), "n_repeats": len(split.folds),
               "manifest": _manifest(cfg, spec, digest, df_hash, split, beta, dev.cost, len(dev.oof), "dev",
                                     dev.frozen)}
    path = write_results(out_dir, payload, df)
    # вложенные ключи (stages, band_candidates) печатаются отдельно
    shown = ", ".join(f"{k}={v:.3f}" for k, v in dev.dev_metrics.items() if isinstance(v, (int, float)))
    band = f"; полоса {dev.frozen['band']}" if "band_candidates" in dev.dev_metrics else ""
    print(f"dev {spec['method']}: порог {dev.threshold:.3f}; {shown}{_stages_text(dev.dev_metrics)}{band} -> {path}")


def _stages_text(metrics: dict) -> str:
    """Доли этапов метода (`metrics["stages"]`) для вывода; пусто, если их нет."""
    stages = metrics.get("stages")
    if not stages:
        return ""
    return "; этапы: " + ", ".join(f"{k}={v:.3f}" for k, v in stages.items())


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
                    CostLog(**state["cost"]), state["frozen"])
    return dev, state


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
    manifest.update(holdout_frozen=res.frozen, holdout_evaluations=res.evaluations,
                    dev_git_commit=state.get("git_commit", "unknown"),
                    scores_sha256=hashlib.sha256((run_dir / 'holdout_scores.csv').read_bytes()).hexdigest())
    payload = {"stage": "holdout", "method": spec["method"], "hypotheses": cfg.get("hypotheses", []),
               "threshold": dev.threshold, "n_boot": n_boot, "metrics": res.metrics, "subgroups": res.subgroups,
               "manifest": manifest}
    path = write_results(_holdout_dir(out_dir, force), payload, df)
    set_lock_status(lock_dir, res.config_hash, STATUS_WRITTEN)
    shown = ", ".join(f"{k}={res.metrics[k][0]:.3f} [{res.metrics[k][1]:.3f}; {res.metrics[k][2]:.3f}]"
                      for k in ("precision", "recall", "fbeta", "pr_auc"))
    print(f"holdout {spec['method']}: {shown}{_stages_text(res.metrics)} -> {path}")


def _holdout_all(cfg, df, split, settings, beta, results_dir, df_hash, force, dev_sources=None) -> None:
    """Все методы конфига: проверка замков -> оценки -> замки -> интервалы и запись.

    Замки ставятся только после того, как каждый метод получил оценки: сбой метода не запирает остальные.
    """
    name = cfg["name"]
    n_boot = int(cfg.get("bootstrap", {}).get("n_boot", 2000))
    lock_dir = settings.data_dir / "locks"
    items = []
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
        dev, state = _load_dev(source, spec, split, df_hash, beta, settings)
        items.append((spec, dev, state, run_dir, out_dir))
    if not force:
        msgs = [m for spec, dev, *_ in items if (m := check_holdout_lock(spec, dev, df, split, lock_dir))]
        if msgs:
            raise HoldoutLockedError("; ".join(msgs))
    pending = [prepare_holdout(spec, dev, df, split, settings, lock_dir, force) for spec, dev, *_ in items]
    for (spec, dev, state, run_dir, out_dir), p in zip(items, pending):
        n_eval = lock_holdout(p, lock_dir, force)
        run_dir.mkdir(parents=True, exist_ok=True)
        res = score_holdout(p, dev, df, split, beta, n_boot, n_eval)
        _write_holdout(cfg, spec, dev, state, res, df, split, beta, run_dir, out_dir, df_hash, force, n_boot,
                       lock_dir)


def run(args: argparse.Namespace) -> int:
    try:
        _run(args)
    except CLEAN_ERRORS as err:
        _fail(str(err))
    return 0


def _run(args: argparse.Namespace) -> None:
    synthetic = args.data == "synthetic"
    results_dir = Path(args.results_dir or (SMOKE_RESULTS_DIR if synthetic else RESULTS_DIR))
    # синтетика: всё состояние рядом с результатами, настоящий APPEALS_DATA_DIR не трогаем
    settings = load_settings(Path(".env"), state_dir=results_dir / "_state" if synthetic else None)
    if args.fake:
        settings = dataclasses.replace(settings, fake_backends=True)
    if settings.fake_backends and not synthetic:
        _fail("подделки (--fake, APPEALS_FAKE_BACKENDS) допустимы только с --data synthetic: на настоящих данных "
              "они израсходовали бы отложенную выборку")
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    cfg["data_source"] = "synthetic" if synthetic else "real"
    names = [str(spec.get("method")) for spec in cfg["methods"]]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ConfigError(f"метод указан в конфиге больше одного раза: {', '.join(dup)}")
    if args.methods:
        unknown = set(args.methods) - set(names)
        if unknown:
            raise ConfigError('неизвестные методы в --methods')
        cfg['methods'] = [s for s in cfg['methods'] if s['method'] in args.methods]
        names = [s['method'] for s in cfg['methods']]
    name, beta = cfg["name"], float(cfg.get("beta", 0.5))
    df = _load_data(cfg, settings, synthetic)
    df_hash = data_hash(df)
    split = _split(cfg, df, settings.data_dir / "splits" / f"{name}.json", df_hash)
    if args.stage == "holdout":
        _holdout_all(cfg, df, split, settings, beta, results_dir, df_hash, args.force, args.dev_sources)
    else:
        failed = []
        for spec in cfg["methods"]:
            method = str(spec.get("method"))
            run_dir = settings.data_dir / "runs" / name / method
            out_dir = results_dir / name / method / "dev"
            try:
                _dev(cfg, spec, df, split, settings, beta, run_dir, out_dir, df_hash)
            except CLEAN_ERRORS as err:  # остальные методы прогоняются; сообщения без ID и текстов
                print(f"dev {method}: не завершён — {err}", file=sys.stderr)
                failed.append(method)
        if failed:
            _fail(f"dev не завершён для {len(failed)} из {len(names)} методов: {', '.join(failed)}")
    if args.force and args.stage == "holdout":
        print(f"--force: повторная оценка отложенной выборки записана в {settings.data_dir / 'locks' / 'overrides.log'}; "
              "зафиксируйте это и причину в docs/journal")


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
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    data = SYNTHETIC_DATA if synthetic else cfg["data"]
    base = REPO_ROOT / data["dir"] if data.get("dir") else settings.data_dir
    df = _load_data(cfg, settings, synthetic)  # проверки файлов, правила и повторов id между файлами
    rule = LabelRule.from_yaml(base / data["rule"])
    for name in data["labeled"]:
        print(f"{name}: строк {len(load_labeled([base / name], rule))}")
    print(f"всего: {_counts(df)}")
    for flag, title in ((True, "да"), (False, "нет")):
        print(f"banks={title}: {_counts(df[df['banks'] == flag])}")
    given = cfg.get("split") or {}
    threshold = given.get("near_dup_threshold", DEFAULT_THRESHOLD)
    groups = _groups(df, {"near_dup_threshold": threshold})
    counts = pd.Series(list(groups)).value_counts()
    multi = counts[counts >= 2]
    print(f"почти-дубли (порог {threshold}): групп из 2+ текстов {len(multi)}, текстов в них {int(multi.sum())}")
    path = settings.data_dir / "splits" / f"{cfg['name']}.json"
    if not path.exists():
        state = "нет"
    elif Split.load(path).params.get("data_hash") == data_hash(df):
        state = "совпадает с данными"
    else:
        state = "data_hash не совпадает — перестроить осознанно"
    print(f"разбиение {path.name}: {state}")


def compare_results(args: argparse.Namespace) -> int:
    from appeals.experiments.exp1 import compare

    try:
        path = Path(args.experiment)
        if path.suffix != '.yaml':
            path = REPO_ROOT / 'experiments/configs' / f'{args.experiment}.yaml'
        cfg = yaml.safe_load(path.read_text(encoding='utf-8'))
        synthetic = args.data == 'synthetic'
        root = Path(args.results_dir or (SMOKE_RESULTS_DIR if synthetic else RESULTS_DIR))
        settings = load_settings(Path('.env'), state_dir=root / '_state' if synthetic else None)
        df = _load_data(cfg, settings, synthetic)
        sources = args.sources or [cfg['name']]
        # Сравнение только читает существующее разбиение, новое не строит.
        split_path = settings.data_dir / 'splits' / f"{cfg['name']}.json"
        if not split_path.exists():
            split_path = settings.data_dir / 'splits' / f'{sources[0]}.json'
        split = Split.load(split_path)
        frames = {}
        for spec in cfg['methods']:
            name = spec['method']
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
            frame.attrs.update(result_dir=directory, scores_sha256=digest)
            frames[name] = frame
        compare(root / cfg['name'], frames, df, split, beta=float(cfg.get('beta', .5)),
                beta_robustness=cfg.get('beta_robustness', [.25, 1.]),
                n_boot=int(cfg.get('bootstrap', {}).get('n_boot', 2000)))
        print(f"сравнение {cfg['name']}: агрегаты записаны")
    except (*CLEAN_ERRORS, OSError, ValueError, KeyError) as err:
        # Путь, содержимое повреждённого CSV/JSON и значения полей могут быть закрытыми.
        _fail(str(err) if isinstance(err, CLEAN_ERRORS) else 'не удалось прочитать входы сравнения')
    return 0


def figures(args: argparse.Namespace) -> int:
    from appeals.report.figures import build_figures
    from appeals.report.tables import build_tables

    try:
        paths = build_figures(args.experiment, results_root=Path(args.results_dir), out=Path(args.out))
        paths += build_tables(args.experiment, results_root=Path(args.results_dir), out=Path(args.tables_out))
        print(f'создано рисунков и таблиц: {len(paths)}')
    except (OSError, ValueError, KeyError):
        _fail('не удалось построить материалы: проверьте агрегаты, конфиг и согласование результатов')
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="appeals.cli", description="Прогон эксперимента")
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run", help="прогнать методы из конфига")
    p_run.add_argument("config", help="YAML-конфиг эксперимента")
    p_run.add_argument("--stage", choices=["dev", "holdout"], required=True)
    p_run.add_argument("--force", action="store_true",
                       help="повторно оценить отложенную выборку (пишется в overrides.log; агрегаты — в holdout-N/)")
    p_run.add_argument("--results-dir", "--out", dest="results_dir",
                       help="куда писать агрегаты (по умолчанию experiments/results; с --data synthetic — "
                            "experiments/results/smoke)")
    p_run.add_argument("--data", choices=["synthetic"],
                       help="synthetic: данные из data/synthetic-sample, состояние в <out>/_state (дымовой прогон)")
    p_run.add_argument("--fake", action="store_true", help="подделки вместо эмбеддера (и LLM) — для дымового прогона")
    p_run.add_argument('--methods', nargs='+', help='выбрать методы из конфига (продолжить частичный holdout)')
    p_run.add_argument('--dev-sources', nargs='+', help='имена прежних dev-прогонов; состав и fingerprints проверяются')
    p_compare = sub.add_parser('compare', help='парные сравнения по сохранённым оценкам holdout')
    p_compare.add_argument('experiment', help='имя эксперимента или путь к YAML')
    p_compare.add_argument('--data', choices=['synthetic'])
    p_compare.add_argument('--results-dir', '--out', dest='results_dir')
    p_compare.add_argument('--sources', nargs='+', help='имена прогонов с агрегатами и оценками; по умолчанию имя эксперимента')
    p_figures = sub.add_parser('figures', help='PNG 300 dpi и таблицы из агрегатов сравнения')
    p_figures.add_argument('experiment')
    p_figures.add_argument('--results-dir', default=str(RESULTS_DIR))
    p_figures.add_argument('--out', default=str(REPO_ROOT / 'docs/figures'))
    p_figures.add_argument('--tables-out', default=str(REPO_ROOT / 'docs/chapter1/generated'))
    p_check = sub.add_parser("check-data", help="проверить выгрузки и вывести агрегаты (ничего не пишет)")
    p_check.add_argument("config", help="YAML-конфиг эксперимента")
    p_check.add_argument("--data", choices=["synthetic"], help="synthetic: данные из data/synthetic-sample")
    args = parser.parse_args(argv)
    if args.command == 'compare':
        return compare_results(args)
    if args.command == 'figures':
        return figures(args)
    return check_data(args) if args.command == "check-data" else run(args)


if __name__ == "__main__":
    raise SystemExit(main())
