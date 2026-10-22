"""Прогон эксперимента: `python -m appeals.cli run CONFIG --stage dev|holdout [--force]`.

Раскладка (всё с ID и оценками — вне git, в APPEALS_DATA_DIR):
- данные — `data.dir` конфига (путь от корня репозитория), иначе APPEALS_DATA_DIR;
- разбиение — `<APPEALS_DATA_DIR>/splits/<name>.json`: создаётся при первом прогоне dev, дальше
  только читается (отложенная выборка оценивается на том же разбиении);
- состояние dev и поштучные оценки — `<APPEALS_DATA_DIR>/runs/<name>/<method>/`;
- замки отложенной выборки — `<APPEALS_DATA_DIR>/locks/`;
- агрегаты — `<results-dir>/<name>/<method>/{dev,holdout}/` (по умолчанию experiments/results).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

from appeals.config import ConfigError, Settings, load_settings
from appeals.data.groups import DEFAULT_THRESHOLD, near_duplicate_groups
from appeals.data.labels import LabelRule
from appeals.data.load import data_hash, load_labeled
from appeals.data.split import DEFAULT_SEED, Split, make_split
from appeals.eval.harness import DevResult, HarnessError, config_hash, run_dev, run_holdout
from appeals.eval.results import write_results
from appeals.models.base import CostLog

REPO_ROOT = Path(__file__).resolve().parents[2]
SPLIT_KEYS = ("holdout_frac", "n_folds", "n_repeats", "near_dup_threshold")


def _fail(message: str) -> None:
    print(f"ошибка: {message}", file=sys.stderr)
    raise SystemExit(2)


def _load_data(cfg: dict, settings: Settings) -> pd.DataFrame:
    data = cfg["data"]
    base = REPO_ROOT / data["dir"] if data.get("dir") else settings.data_dir
    rule = LabelRule.from_yaml(base / data["rule"])
    return load_labeled([base / p for p in data["labeled"]], rule)


def _split(cfg: dict, df: pd.DataFrame, path: Path) -> Split:
    params = {"holdout_frac": 0.5, "n_folds": 5, "n_repeats": 3, "near_dup_threshold": DEFAULT_THRESHOLD,
              "seed": DEFAULT_SEED, **cfg.get("split", {})}
    if path.exists():
        split = Split.load(path)
        if set(split.holdout_ids) | set(split.dev_ids) != set(df["id"].astype(str)):
            _fail(f"разбиение {path.name} построено на другой версии данных")
        saved = {**{k: split.params.get(k) for k in SPLIT_KEYS}, "seed": split.seed}
        if saved != {k: params[k] for k in (*SPLIT_KEYS, "seed")}:
            _fail(f"параметры split в конфиге не совпадают с сохранённым разбиением {path.name}")
        return split
    groups = near_duplicate_groups(df["text"].tolist(), threshold=params["near_dup_threshold"])
    split = make_split(df, groups, **params)
    split.save(path)
    return split


def _manifest(cfg: dict, spec: dict, digest: str, df_hash: str, split: Split, beta: float, cost: CostLog,
              n: int, stage: str) -> dict:
    return {"name": cfg["name"], "stage": stage, "method_spec": spec, "data_hash": df_hash,
            "split_fingerprint": split.fingerprint(), "config_hash": digest, "seed": split.seed, "beta": beta,
            "cost_per_item": cost.per_item(n)}


def _dev(cfg, spec, df, split, settings, beta, run_dir, out_dir, df_hash) -> None:
    dev = run_dev(spec, df, split, settings, beta)
    digest = config_hash(spec, dev.frozen, split.fingerprint(), df_hash)
    run_dir.mkdir(parents=True, exist_ok=True)
    dev.oof.to_csv(run_dir / "dev_oof.csv", index=False)
    state = {"method_spec": spec, "split_fingerprint": split.fingerprint(), "data_hash": df_hash, "beta": beta,
             "threshold": dev.threshold, "thresholds_by_repeat": dev.thresholds_by_repeat,
             "dev_metrics": dev.dev_metrics, "frozen": dev.frozen, "cost": vars(dev.cost)}
    (run_dir / "dev.json").write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    payload = {"stage": "dev", "method": spec["method"], "hypotheses": cfg.get("hypotheses", []),
               "threshold": dev.threshold, "thresholds_by_repeat": dev.thresholds_by_repeat,
               "metrics": dev.dev_metrics, "n_dev": len(split.dev_ids), "n_repeats": len(split.folds),
               "manifest": _manifest(cfg, spec, digest, df_hash, split, beta, dev.cost, len(dev.oof), "dev")}
    path = write_results(out_dir, payload, df)
    shown = ", ".join(f"{k}={v:.3f}" for k, v in dev.dev_metrics.items())
    print(f"dev {spec['method']}: порог {dev.threshold:.3f}; {shown} -> {path}")


def _load_dev(run_dir: Path, spec: dict, split: Split, df_hash: str, beta: float) -> DevResult:
    path = run_dir / "dev.json"
    if not path.exists():
        _fail(f"нет состояния dev для {spec['method']}: сначала запустите --stage dev")
    state = json.loads(path.read_text(encoding="utf-8"))
    current = {"method_spec": spec, "split_fingerprint": split.fingerprint(), "data_hash": df_hash, "beta": beta}
    if any(state.get(k) != v for k, v in current.items()):
        _fail(f"состояние dev для {spec['method']} устарело (метод, разбиение, данные или beta изменились): "
              "перезапустите --stage dev")
    oof = pd.read_csv(run_dir / "dev_oof.csv", dtype={"id": str})
    return DevResult(oof, state["threshold"], state["thresholds_by_repeat"], state["dev_metrics"],
                     CostLog(**state["cost"]), state["frozen"])


def _holdout(cfg, spec, df, split, settings, beta, run_dir, out_dir, df_hash, force) -> None:
    dev = _load_dev(run_dir, spec, split, df_hash, beta)
    n_boot = int(cfg.get("bootstrap", {}).get("n_boot", 2000))
    res = run_holdout(spec, dev, df, split, settings, lock_dir=settings.data_dir / "locks", beta=beta,
                      force=force, n_boot=n_boot)
    res.scores.to_csv(run_dir / "holdout_scores.csv", index=False)
    payload = {"stage": "holdout", "method": spec["method"], "hypotheses": cfg.get("hypotheses", []),
               "threshold": dev.threshold, "n_boot": n_boot, "metrics": res.metrics, "subgroups": res.subgroups,
               "manifest": _manifest(cfg, spec, res.config_hash, df_hash, split, beta, res.cost, len(res.scores),
                                     "holdout")}
    path = write_results(out_dir, payload, df)
    shown = ", ".join(f"{k}={res.metrics[k][0]:.3f} [{res.metrics[k][1]:.3f}; {res.metrics[k][2]:.3f}]"
                      for k in ("precision", "recall", "fbeta", "pr_auc"))
    print(f"holdout {spec['method']}: {shown} -> {path}")


def run(args: argparse.Namespace) -> int:
    try:
        settings = load_settings(Path(".env"))
    except ConfigError as err:
        _fail(str(err))
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    name, beta = cfg["name"], float(cfg.get("beta", 0.5))
    df = _load_data(cfg, settings)
    df_hash = data_hash(df)
    split = _split(cfg, df, settings.data_dir / "splits" / f"{name}.json")
    for spec in cfg["methods"]:
        run_dir = settings.data_dir / "runs" / name / spec["method"]
        out_dir = Path(args.results_dir) / name / spec["method"] / args.stage
        try:
            if args.stage == "dev":
                _dev(cfg, spec, df, split, settings, beta, run_dir, out_dir, df_hash)
            else:
                _holdout(cfg, spec, df, split, settings, beta, run_dir, out_dir, df_hash, args.force)
        except HarnessError as err:
            _fail(str(err))
    if args.force and args.stage == "holdout":
        print(f"--force: повторная оценка отложенной выборки записана в {settings.data_dir / 'locks' / 'overrides.log'}; "
              "зафиксируйте это и причину в docs/journal")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="appeals.cli", description="Прогон эксперимента")
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run", help="прогнать методы из конфига")
    p_run.add_argument("config", help="YAML-конфиг эксперимента")
    p_run.add_argument("--stage", choices=["dev", "holdout"], required=True)
    p_run.add_argument("--force", action="store_true",
                       help="повторно оценить отложенную выборку (пишется в overrides.log)")
    p_run.add_argument("--results-dir", default=str(REPO_ROOT / "experiments" / "results"),
                       help="куда писать агрегаты (по умолчанию experiments/results)")
    args = parser.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
