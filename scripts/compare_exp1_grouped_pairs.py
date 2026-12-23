"""Рассчитать 28 пар по сохранённым прогнозам завершённого общего holdout."""

from __future__ import annotations

import argparse
from contextlib import closing
from itertools import combinations
import json
import math
from pathlib import Path
import sqlite3

import numpy as np
import yaml

from appeals.cli import _load_data
from appeals.config import load_settings
from appeals.data.load import data_hash
from appeals.eval.metrics import average_precision, binary_metrics
from appeals.experiments.exp1 import CONFIRMATORY_PAIRS, grouped_comparison_family
from appeals.experiments.grouped import BASE_METHODS, COMPONENTS, ROUTES, VOTES, combine_scores, valid_base_checkpoint
from appeals.experiments.protocol import atomic_json, digest
from check_exp1_grouped_freeze import PROJECT_ROOT, checked_seal, private_bundle
from freeze_exp1_grouped_dev import BETA, FreezeError, check_access, read_json
from freeze_exp1_grouped_three_outcomes import POLICY_FILE
from plan_exp1_grouped_holdout import CONTROLS
from score_exp1_grouped_base import RESERVATION_NAME


VOTE_METHODS = {name for name, _, _ in COMPONENTS}
SCORE_METHODS = {*BASE_METHODS, *VOTE_METHODS}
METHODS = SCORE_METHODS | ROUTES.keys()


def compare_pairs(labels, groups, decisions, comparison, original, *, seed, dependent_rows=False):
    """Reproduce archived families from verified, aligned decisions.

    Callers supplying OneJev decisions must verify their provenance and row ordering
    against the same split before invoking this calculation.
    """
    confirmatory = [tuple(pair) for pair in comparison["pairs"]]
    if (confirmatory != list(CONFIRMATORY_PAIRS) or comparison["controls"] != CONTROLS
            or set(decisions) - {"onejev"} != METHODS or set(comparison["methods"]) != METHODS
            or comparison["beta"] != BETA or comparison["correction"] != "holm"
            or not 0 < comparison["alpha"] < 1
            or any(type(comparison[key]) is not int or comparison[key] < 1
                   for key in ("bootstrap", "permutations"))):
        raise FreezeError("состав процедур или протокол подтверждающих сравнений изменился")
    if "onejev" in decisions:
        onejev = np.asarray(decisions["onejev"])
        if onejev.shape != labels.shape or not np.isin(onejev, [0, 1]).all():
            raise FreezeError("решения OneJev должны покрывать все строки и быть двоичными")
        decisions = {**decisions, "onejev": onejev}
    # The control labels refer to the same decisions as their standalone components.
    confirmed_keys = {frozenset(CONTROLS.get(name, name) for name in pair) for pair in confirmatory}
    exploratory = [pair for pair in combinations(sorted(METHODS), 2)
                   if frozenset(pair) not in confirmed_keys]

    def evaluate(pairs):
        return grouped_comparison_family(pairs, decisions, labels, groups, comparison,
                                         beta=BETA, seed=seed, dependent_rows=dependent_rows)

    reproduced = evaluate(confirmatory)
    if reproduced.keys() != original.keys():
        raise FreezeError("состав восьми исходных сравнений не совпадает с протоколом")
    confirmed = {}
    for key, current in reproduced.items():
        historical = original[key]
        mcn = current["mcnemar"]
        old_mcn = historical["mcnemar"]
        if (any(current[field] != historical[field] for field in current.keys() - {"mcnemar"})
                or any(mcn[field] != old_mcn[field] for field in ("b", "c"))
                or (mcn["pvalue"] is not None and mcn != old_mcn)):
            raise FreezeError(f"{key}: прогнозы не воспроизводят исходное сравнение и поправку Холма")
        # Legacy summaries may have applied the row-level test to dependent rows.
        confirmed[key] = {**historical, "mcnemar": mcn}
    result = {"beta": BETA, "confidence_level": 0.95,
              "effect_direction": "F_beta(first) - F_beta(second)",
              "control_aliases": CONTROLS, "confirmatory_pairs": confirmed,
              "exploratory_pairs": evaluate(exploratory)}
    if "onejev" in decisions:
        result["additional_exploratory_pairs"] = evaluate([("onejev", name) for name in sorted(METHODS)])
    return result


def verify_votes(path, run_hash, scores, records):
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("SELECT identity FROM contract").fetchall() != [(run_hash,)]:
            raise FreezeError("журнал голосов относится к другому проходу")
        attempts = db.execute("SELECT component, position, vote, status, label FROM attempts").fetchall()
    expected = {(name, pos, vote) for name in VOTE_METHODS
                for pos in range(records) for vote in range(VOTES)}
    if (len(attempts) != len(expected)
            or {(name, pos, vote) for name, pos, vote, _, _ in attempts} != expected
            or any(status != "valid" or label not in (0, 1) for _, _, _, status, label in attempts)):
        raise FreezeError("журнал голосов не покрывает все строки и повторы общего прохода")
    totals = {name: np.zeros(records) for name in VOTE_METHODS}
    for name, pos, _, _, label in attempts:
        totals[name][pos] += label
    if any(not np.array_equal(totals[name] / VOTES, scores[name]) for name in totals):
        raise FreezeError("сохранённые оценки LLM расходятся с журналом голосов")


def verify_decisions(directory, state, seal, split, holdout, scores, historical, *, legacy_archive):
    ids = split.holdout_ids
    binding = {"bundle": seal["protocol_hash"], "rows": len(ids),
               "texts_sha256": digest(holdout["text"].tolist())}
    if state.get("base_request") != binding or set(scores) != SCORE_METHODS:
        raise FreezeError("оценки не привязаны к полному набору упорядоченных строк и компонентов")
    base_path = directory / "base-scores.json"
    if not base_path.is_file() and not legacy_archive:
        raise FreezeError("отсутствует обязательная базовая контрольная точка base-scores.json")
    if base_path.exists():
        base = read_json(base_path)
        methods = base["methods"]
        if (not valid_base_checkpoint(base, state, binding)
                or any(methods[name]["scores"] != scores[name] for name in BASE_METHODS)):
            raise FreezeError("сохранённые базовые оценки расходятся с контрольной точкой")
    verify_votes(directory / "votes.sqlite", state["protocol_hash"], scores, len(ids))

    methods = seal["selection"]["methods"]
    if (set(methods) != METHODS or set(historical) != METHODS
            or any(methods[name]["components"] != components for name, components in ROUTES.items())
            or methods["all_cb"]["threshold"] is not None
            or any(not math.isfinite(methods[name]["threshold"]) for name in METHODS - {"all_cb"})):
        raise FreezeError("замороженные решения не покрывают согласованный состав процедур")
    try:
        combined = combine_scores(methods, scores, len(ids))
    except ValueError as error:
        raise FreezeError("сохранённые оценки или замороженные решения недопустимы") from error
    labels = holdout["label"].to_numpy(dtype=int)
    groups = np.array([split.groups[row_id] for row_id in ids])
    decisions = {name: np.asarray(item["decisions"]) for name, item in combined.items()}
    for name, prediction in decisions.items():
        metrics = historical[name]["metrics"]
        counts = binary_metrics(labels, prediction, BETA)["confusion_counts"]
        ap = average_precision(labels, scores.get(name, prediction))
        if (metrics["n"] != len(ids) or metrics["n_groups"] != len(np.unique(groups))
                or metrics["confusion_counts"] != counts
                or not math.isclose(metrics["average_precision"][0], ap, abs_tol=1e-14)
                or (name in ROUTES and historical[name]["routes_to_second_stage"] != combined[name]["routed"])):
            raise FreezeError(f"{name}: сохранённые решения расходятся с метриками общего прохода")
    return labels, groups, decisions


def load_verified_archive(settings, bundle, split, directory, config_path, *, read_only=False):
    state = read_json(directory / "reservation.json")
    package = checked_seal(directory / "protocol.json", state["protocol_hash"])
    run = package["config"]
    seal = checked_seal(bundle / "protocol.json", package["artifacts"]["bundle_hash"])
    policy = checked_seal(bundle / POLICY_FILE, package["artifacts"]["three_outcomes_hash"])
    data, fingerprint = split.params["data_hash"], split.fingerprint()
    expected = {"split": fingerprint, "data": data}
    if (state["status"] != "results_written" or state["forced"]
            or (state["split_hash"], state["data_hash"]) != (fingerprint, data)
            or run["stage"] != "grouped_holdout"
            or any(context[key] != value for context in (run, seal["config"], policy["config"])
                   for key, value in expected.items())
            or seal["config"]["stage"] != "grouped_dev_freeze" or seal["config"]["beta"] != BETA
            or policy["config"]["parent_protocol_hash"] != seal["protocol_hash"]):
        raise FreezeError("резервация, данные, разбиение или замороженный комплект расходятся")
    # A new inference pass must check the global access guard. Archived
    # comparisons can be reproduced after an authorized later pass.
    if not read_only:
        check_access(settings, split, resume_hash=state["protocol_hash"], reservation_directory=directory)
    access = settings.data_dir / "locks/holdout_access.log"
    access_key = [RESERVATION_NAME, state["protocol_hash"], fingerprint, data, "forced=no"]
    if sum(line.split("\t")[1:] == access_key for line in access.read_text().splitlines()) != 1:
        raise FreezeError("журнал не подтверждает единственный общий проход")
    saved = read_json(directory / "scores.json")
    if saved["protocol_hash"] != state["protocol_hash"]:
        raise FreezeError("сохранённые оценки относятся к другому проходу")
    historical = read_json(directory / "metrics.json")
    frame = _load_data(yaml.safe_load(config_path.read_text()), settings)
    ids = split.holdout_ids
    if (data_hash(frame) != data or frame.attrs.get("label_rule_version") != split.params["label_rule_version"]
            or not ids or len(ids) != len(set(ids)) or not frame["id"].is_unique
            or set(ids) - split.groups.keys() or set(ids) - set(frame["id"])
            or {split.groups[row_id] for row_id in ids}
            & {split.groups[row_id] for row_id in split.dev_ids}):
        raise FreezeError("данные, правило метки, строки или исходные группы не совпадают с разбиением")
    holdout = frame.set_index("id").loc[ids]
    # The original executor predates the base checkpoint and source fingerprint.
    # Its completed reservation is the authoritative positional scores archive.
    legacy_archive = "executor_sources" not in package["artifacts"]
    labels, groups, decisions = verify_decisions(directory, state, seal, split, holdout, saved["scores"],
                                                historical["methods"], legacy_archive=legacy_archive)
    provenance = {
        "base_scores": "legacy_completed_reservation" if legacy_archive else "verified_checkpoint",
        "protocol_hash": state["protocol_hash"],
        "scores_hash": digest(saved["scores"]),
        "split_fingerprint": fingerprint,
    }
    return frame, holdout, labels, groups, decisions, run["comparison"], historical, provenance


def compare_saved(settings, bundle, split, directory, config_path):
    _, _, labels, groups, decisions, comparison, historical, provenance = load_verified_archive(
        settings, bundle, split, directory, config_path, read_only=True,
    )
    result = compare_pairs(labels, groups, decisions, comparison, historical["confirmatory_pairs"],
                           seed=split.seed, dependent_rows=split.params.get("dependent_rows") is True)
    return {**result, "provenance": provenance}



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="конфиг исходной выгрузки")
    args = parser.parse_args()
    blocker = None
    try:
        settings = load_settings(PROJECT_ROOT / ".env")
        root = settings.data_dir.resolve(strict=True)
        if root.is_relative_to(PROJECT_ROOT):
            raise FreezeError("APPEALS_DATA_DIR должен находиться вне репозитория")
        blocker = root / "exp1-pairwise-blocker.json"
        bundle, split = private_bundle(settings)
        key = digest([split.params["data_hash"], split.fingerprint()])
        directory = root / "locks" / "reservations" / RESERVATION_NAME / key
        if directory.resolve() != directory or directory.stat().st_mode & 0o077:
            raise FreezeError("резервация должна находиться в приватном каталоге")
        result = compare_saved(settings, bundle, split, directory, args.config)
        atomic_json(directory / "pairwise-comparison.json", result)
        blocker.unlink(missing_ok=True)
    except Exception as error:
        if isinstance(error, FreezeError):
            detail = str(error)
        elif isinstance(error, FileNotFoundError) and error.filename:
            detail = f"отсутствует обязательный файл или каталог {Path(error.filename).name}"
        else:
            # Frame and line identify the failed check without printing input values.
            from traceback import extract_tb
            frames = extract_tb(error.__traceback__)
            step = next((frame for frame in reversed(frames) if frame.filename == __file__), frames[-1])
            detail = f"ошибка проверки комплекта ({type(error).__name__}, {step.name}, строка {step.lineno})"
        if blocker is not None:
            try:
                atomic_json(blocker, {"status": "blocked", "reason": detail})
            except OSError:
                print("Запись блокера в защищённый каталог недоступна.")
        print("Сравнение остановлено. Проверьте комплект в защищённом каталоге.")
        return 2
    print("Сравнение 28 пар записано в защищённом каталоге.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
