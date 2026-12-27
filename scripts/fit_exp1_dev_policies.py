"""Подобрать пороги и маршрутизацию по сохранённым групповым dev-оценкам."""

from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import asdict
import fcntl
import json
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

from appeals.cli import REPO_ROOT
from appeals.eval.metrics import best_threshold, binary_metrics
from appeals.eval.routing import apply_routing
from appeals.experiments.grouped import ROUTES, components_for, fit_route
from appeals.experiments.protocol import atomic_json
from collect_exp1_dev_votes import COMPONENTS, VOTES
from run_exp1_llm_exploratory import prepare_dev


def load_vote_scores(directory, fingerprint, records, *, selected=None):
    with (directory / "run.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        report = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        names = [name for name, _, _ in COMPONENTS]
        selected = set(names if selected is None else selected)
        if (report["data"] != "real" or report["split_fingerprint"] != fingerprint
                or any(report["components"][name]["coverage"] != 1 for name in selected)):
            raise ValueError("сбор голосов не завершён или относится к другому разбиению")
        with closing(sqlite3.connect((directory / "votes.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
            rows = db.execute("SELECT component, position, vote, label FROM attempts WHERE status = 'valid'")
            votes = {}
            for name, position, vote, label in rows:
                if name in names and name not in selected:
                    continue
                key = (name, position, vote)
                if (name not in names or position not in range(records)
                        or vote not in range(VOTES) or label not in (0, 1) or key in votes):
                    raise ValueError("некорректный сохранённый голос")
                votes[key] = label
    if len(votes) != len(selected) * records * VOTES:
        raise ValueError("неполный набор голосов")
    return {name: np.array([sum(votes[name, i, vote] for vote in range(VOTES)) / VOTES
                            for i in range(records)]) for name in names if name in selected}


def load_encoder_scores(directory, fingerprint, ids, beta):
    state = json.loads((directory / "dev.json").read_text(encoding="utf-8"))
    if (state["split_fingerprint"] != fingerprint or state["beta"] != beta
            or state["selected_spec"]["method"] != "encoder_lr"):
        raise ValueError("базовый dev относится к другому разбиению или метрике")
    oof = pd.read_csv(directory / "dev_oof.csv", dtype={"id": str}).set_index("id")
    if oof.index.has_duplicates or set(oof.index) != set(ids) or set(oof["repeat"]) != {0}:
        raise ValueError("сохранённые OOF-оценки не покрывают dev одним проходом")
    scores = oof.loc[ids, "score"].to_numpy(dtype=float)
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("некорректные OOF-оценки эмбеддингового классификатора")
    return scores, state["selected_spec"]


def fit(y, scores, encoder, beta, *, selected=None):
    results = {}
    selected = set([*scores, *ROUTES] if selected is None else selected)
    for method, probability in scores.items():
        if method not in selected:
            continue
        threshold = best_threshold(y, probability, beta=beta)
        metrics = binary_metrics(y, probability >= threshold, beta=beta)
        results[method] = {"threshold": threshold, "fbeta": metrics["fbeta"],
                           "confusion_counts": metrics["confusion_counts"]}
    components = {**scores, "encoder_lr": encoder}
    for name, stages in ROUTES.items():
        if name not in selected:
            continue
        first, second = (components[stage] for stage in stages)
        policy = fit_route(y, first, second, beta)
        decisions = apply_routing(first, second, policy)
        metrics = binary_metrics(y, decisions, beta=beta)
        routed = int(((first >= policy.low) & (first < policy.high)).sum())
        boundaries = {key: value if np.isfinite(value) else str(value)
                      for key, value in asdict(policy).items()}
        results[name] = {"policy": boundaries, "fbeta": metrics["fbeta"],
                         "confusion_counts": metrics["confusion_counts"], "routed": routed}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="приватный конфиг базового dev")
    parser.add_argument("--votes", type=Path, required=True, help="каталог завершённого сбора голосов")
    parser.add_argument("--out", type=Path, required=True, help="новый защищённый каталог")
    parser.add_argument("--methods", nargs="+", choices=[*(name for name, _, _ in COMPONENTS), *ROUTES])
    args = parser.parse_args()
    output, votes_dir = args.out.resolve(), args.votes.resolve()
    if any(path.is_relative_to(REPO_ROOT) for path in (output, votes_dir)) or (output.exists() and not args.methods):
        parser.error("укажите каталог голосов и новый каталог результата вне Git")
    try:
        frame, fingerprint, settings = prepare_dev(SimpleNamespace(config=args.config, synthetic=False), output)
        beta = 0.5
        components = set(components_for(args.methods)) if args.methods else None
        scores = load_vote_scores(votes_dir, fingerprint, len(frame),
                                  selected=components - {"encoder_lr"} if components else None)
        encoder, encoder_spec = None, None
        if components is None or "encoder_lr" in components:
            encoder, encoder_spec = load_encoder_scores(
                settings.data_dir / "runs/exp1_base/encoder_lr", fingerprint, frame.index.tolist(), beta,
            )
        results = fit(frame["label"].to_numpy(dtype=int), scores, encoder, beta, selected=args.methods)
        output.mkdir(mode=0o700, parents=True, exist_ok=bool(args.methods))
        report = {"stage": "dev_oof_tuning", "split_fingerprint": fingerprint, "records": len(frame),
                  "beta": beta, "encoder_spec": encoder_spec, "methods": results}
        target = output / "dev-policies.json"
        if target.exists():
            if json.loads(target.read_text()) != report:
                raise ValueError("сохранённый результат dev отличается")
        else:
            atomic_json(target, report)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
        print(f"Локальный подбор остановлен: {type(error).__name__}.", file=sys.stderr)
        return 2
    print("Локальный подбор завершён. Приватный отчёт в dev-policies.json.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
