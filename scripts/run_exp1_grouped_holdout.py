"""Проверить готовность или провести единственный общий holdout эксперимента 1."""

from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import replace
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from traceback import extract_tb

import numpy as np
import yaml

from appeals.cli import _load_data
from appeals.config import load_settings
from appeals.data.load import data_hash
from appeals.eval.bootstrap import mcnemar
from appeals.eval.harness import _append_access, _freeze_lock, _metrics_with_ci
from appeals.eval.results import _clean
from appeals.experiments.exp1 import comparison_family
from appeals.experiments.exp3 import evaluate_three_way
from appeals.experiments.protocol import atomic_json, digest, freeze_protocol, reserve_holdout
from check_exp1_grouped_freeze import PROJECT_ROOT, checked_seal, private_bundle, restore_checked_bundle
from appeals.experiments.grouped import ROUTES, combine_scores, standalone_calls
from collect_exp1_dev_votes import COMPONENTS, VOTES, setup_database, summary
from exp1_grouped_api import APIProfile, APIProfileError, collect_api_votes, score_jobs
from freeze_exp1_grouped_dev import BASE_METHODS, BETA, FreezeError, check_access
from freeze_exp1_grouped_three_outcomes import POLICY_FILE, load_bound_policies
from plan_exp1_grouped_holdout import plan
from render_grouped_holdout_results import render_grouped_holdout
from score_exp1_grouped_base import RESERVATION_NAME


def run_base(args, *, request=None):
    script_name = "check_exp1_grouped_freeze.py" if request is None else "score_exp1_grouped_base.py"
    flag = "--base-only" if request is None else "--reserved"
    command = [str(args.base_python.absolute()), str(PROJECT_ROOT / "scripts" / script_name), flag]
    env = {**os.environ, "PYTHONPATH": str(args.base_source.resolve())}
    return subprocess.run(command, input=None if request is None else json.dumps(request),
                          text=True, env=env, stdout=subprocess.PIPE,
                          stderr=None if request is None else subprocess.DEVNULL,
                          check=True, timeout=600).stdout


def base_scores(args, reservation, bundle_hash, texts):
    binding = {"bundle": bundle_hash, "texts_sha256": digest(texts), "rows": len(texts)}
    checkpoint = reservation.directory / "base-scores.json"
    if checkpoint.exists():
        try:
            saved = json.loads(checkpoint.read_text())
            valid = (reservation.state.get("base_request") == binding
                     and reservation.state.get("base_checkpoint_hash") == digest(saved)
                     and saved["binding"] == binding and saved["protocol_hash"] == reservation.state["protocol_hash"]
                     and saved.get("methods_hash") == digest(saved["methods"])
                     and set(saved["methods"]) == set(BASE_METHODS))
        except (ValueError, KeyError, TypeError):
            valid = False
        if not valid:
            raise FreezeError("базовая контрольная точка относится к другому пакету")
        return saved["methods"]
    if "base_request" in reservation.state or "base_checkpoint_hash" in reservation.state:
        raise FreezeError("неопределённый исход базовой оценки; повторное вычисление запрещено")
    reservation.state["base_request"] = binding
    atomic_json(reservation.directory / "reservation.json", reservation.state)
    request = {"protocol_hash": reservation.state["protocol_hash"], "texts": texts}
    result = json.loads(run_base(args, request=request))
    if (result["data"] != "real" or result["records"] != len(texts)
            or result["fixture_hash"] != binding["texts_sha256"] or result["protocol_hash"] != bundle_hash
            or result["reservation_hash"] != request["protocol_hash"] or set(result["methods"]) != set(BASE_METHODS)):
        raise FreezeError("базовые оценки не привязаны к зарезервированному пакету")
    saved = {"binding": binding, "protocol_hash": request["protocol_hash"],
             "methods": result["methods"], "methods_hash": digest(result["methods"])}
    atomic_json(checkpoint, saved)
    reservation.state["base_checkpoint_hash"] = digest(saved)
    atomic_json(reservation.directory / "reservation.json", reservation.state)
    return result["methods"]


def llm_scores(directory, settings, profile, jobs, backend, run_hash, n_records):
    with closing(sqlite3.connect(directory / "votes.sqlite")) as db:
        setup_database(db, (run_hash,))
        try:
            report = collect_api_votes(db, settings, profile, jobs, expected_backend=backend)
        except Exception:
            atomic_json(directory / "llm-usage.json", summary(db, jobs, profile))
            raise
        atomic_json(directory / "llm-usage.json", report)
        if report["status"] != "ok":
            raise FreezeError("неполный набор голосов; сводное сравнение остановлено")
        scores = {name: np.zeros(n_records) for name, _, _ in COMPONENTS}
        for name, position, total in db.execute("""SELECT component, position, sum(label)
                FROM attempts WHERE status = 'valid' GROUP BY component, position"""):
            scores[name][position] = total / VOTES
    return {name: values.tolist() for name, values in scores.items()}, report


def summarize(labels, groups, banks, scores, methods, scenarios, comparison, *, seed, dependent_rows=False):
    n = len(labels)
    decisions = combine_scores(methods, scores, n)
    scores = {name: np.asarray(values) for name, values in scores.items()}
    for name in ROUTES:
        scores[name] = np.asarray(decisions[name]["decisions"])
    thresholds = {name: item["threshold"] for name, item in methods.items()}
    for name in ROUTES:
        thresholds[name] = None
    samples = comparison["bootstrap"]
    assignments = {name: np.asarray(item["decisions"]) for name, item in decisions.items()}
    for alias, source in comparison["controls"].items():
        assignments[alias] = assignments[source]

    def metrics(name, mask):
        return _metrics_with_ci(labels[mask], scores[name][mask], thresholds[name],
                                groups[mask], BETA, samples, seed)

    per_method = {
        name: {"score_kind": "decision" if name in ROUTES or name == "all_cb" else "uncalibrated_score",
               "metrics": metrics(name, np.ones(n, dtype=bool)),
               "subgroups": {"banks": metrics(name, banks), "other": metrics(name, ~banks)},
               "logical_calls_if_executed_separately": standalone_calls(name, n)}
        for name in methods
    }
    for name in ROUTES:
        routed = decisions[name]["routed"]
        per_method[name]["routes_to_second_stage"] = routed
        per_method[name]["logical_calls_if_executed_separately"] = standalone_calls(name, n, routed)

    family = comparison_family(comparison["pairs"], assignments, labels, groups, beta=BETA,
                               n_boot=samples, n_permutations=comparison["permutations"],
                               seed=seed, alpha=comparison["alpha"])
    pairs = {}
    for first, second in comparison["pairs"]:
        key = f"{first} vs {second}"
        result = family[key]
        pairs[key] = {"fbeta_difference_ci": result["diff_fbeta_ci"],
                      "n_boot_valid": result["n_boot_valid"], "permutation": result["permutation"],
                      "mcnemar": mcnemar(labels, assignments[first], assignments[second],
                                         groups=groups, dependent=dependent_rows),
                      "holm": result["holm"]}

    three_way = {}
    for name, policies in scenarios.items():
        matrix = np.column_stack([scores[stage] for stage in ROUTES.get(name, [name])])
        rows = []
        for policy in policies:
            outcomes, quality = evaluate_three_way(labels, matrix, policy)
            shares = {key: quality[key] for key in ("keep", "cut", "review")}
            item = {"x": policy.x, "y_max": policy.y_max, "basis": policy.basis, **quality,
                    "automatic_share": shares["cut"] + shares["keep"],
                    "counts": {key: int((outcomes == key).sum()) for key in shares}}
            routed = 0
            if len(policy.boundaries) == 2:
                low, high = policy.boundaries[0]
                routed = int(((matrix[:, 0] >= low) & (matrix[:, 0] < high)).sum())
                item["routes_to_second_stage"] = routed
            item["logical_calls_if_executed_separately"] = standalone_calls(name, n, routed)
            rows.append(item)
        three_way[name] = rows
    return _clean({"methods": per_method, "confirmatory_pairs": pairs, "three_outcomes": three_way})


def lock_group(settings, split, package, methods):
    lock_dir = settings.data_dir / "locks"
    methods = sorted(set(methods) | {"keywords", "onejev"})
    with _freeze_lock(settings):
        fingerprint, data = split.fingerprint(), split.params["data_hash"]
        run_hash = package["protocol_hash"]
        root = lock_dir / "reservations" / RESERVATION_NAME
        directory = root / digest([data, fingerprint])
        check_access(settings, split, resume_hash=run_hash, reservation_directory=directory)
        reservation = reserve_holdout(run_hash, data, fingerprint, root)
        locks = {}
        try:
            atomic_json(reservation.directory / "protocol.json", package)
            for name in methods:
                key = digest([run_hash, name])
                path = lock_dir / f"{key}.lock"
                locks[path] = {"method": name, "config_hash": key, "status": "started",
                               "split_fingerprint": fingerprint, "data_hash": data, "protocol_hash": run_hash}
                atomic_json(path, locks[path])
            access_log = lock_dir / "holdout_access.log"
            entries = access_log.read_text().splitlines() if access_log.exists() else []
            if not any(line.split("\t")[1:5] == [RESERVATION_NAME, run_hash, fingerprint, data]
                       for line in entries):
                _append_access(lock_dir, RESERVATION_NAME, run_hash, fingerprint, data, False)
        except BaseException:
            reservation.finish("failed")
            raise
    return reservation, locks


def execute(args, settings, split, seal, cfg, profiles, models, scenarios, policy_hash):
    protocol, profile, comparison = profiles
    config = seal["config"]
    package = freeze_protocol(
        {"stage": "grouped_holdout", "split": split.fingerprint(), "data": config["data"],
         "api_profile": {"max_input_bytes": profile.max_input_bytes, "limits": profile.limits,
                         "execution_admitted": profile.execution_admitted, "max_attempts_per_vote": 1},
         "comparison": comparison, "registry_hash": digest(protocol)},
        {}, {"bundle_hash": seal["protocol_hash"], "three_outcomes_hash": policy_hash,
             "executor_sources": digest({name: (PROJECT_ROOT / "scripts" / name).read_bytes().hex()
                                         for name in ("run_exp1_grouped_holdout.py", "exp1_grouped_api.py",
                                                      "collect_exp1_dev_votes.py", "score_exp1_grouped_base.py")})},
    )
    methods = seal["selection"]["methods"]
    reservation, locks = lock_group(settings, split, package, methods)
    status = "failed"
    try:
        # The lease and legacy lock files exist before the data loader is called.
        frame = _load_data(cfg, settings)
        if (data_hash(frame) != config["data"]
                or frame.attrs.get("label_rule_version") != split.params["label_rule_version"]):
            raise FreezeError("выгрузка или правило метки отличаются от сохранённого разбиения")
        holdout = frame.set_index("id").loc[split.holdout_ids]
        texts = holdout["text"].tolist()
        jobs = score_jobs(models, texts)
        if any(job.size > profile.max_input_bytes for job in jobs):
            raise FreezeError("превышен байтовый предел; запросов к LLM не было")
        base = base_scores(args, reservation, seal["protocol_hash"], texts)
        scores, usage = llm_scores(reservation.directory, settings, profile, jobs,
                                   config["llm_backend"], package["protocol_hash"], len(texts))
        scores.update({name: item["scores"] for name, item in base.items()})
        labels = holdout["label"].to_numpy(dtype=int)
        groups = np.array([split.groups[row_id] for row_id in split.holdout_ids])
        banks = holdout["banks"].to_numpy(dtype=bool)
        atomic_json(reservation.directory / "scores.json",
                    {"protocol_hash": package["protocol_hash"], "scores": scores})
        aggregate = {
            **summarize(labels, groups, banks, scores, methods, scenarios, comparison, seed=split.seed,
                        dependent_rows=split.params.get("dependent_rows") is True),
            "usage": usage,
            "base_cost": {name: item["cost"] for name, item in base.items()},
        }
        atomic_json(reservation.directory / "metrics.json", aggregate)
        render_grouped_holdout(_clean(aggregate), reservation.directory / "comparison")
        status = "results_written"
    finally:
        reservation.finish(status)
        for path, state in locks.items():
            atomic_json(path, {**state, "status": status})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="приватный конфиг данных")
    parser.add_argument("--api-profile", type=Path, required=True, help="приватный допущенный профиль API")
    parser.add_argument("--protocol", type=Path, default=PROJECT_ROOT / "experiments/configs/protocol.yaml")
    parser.add_argument("--base-python", type=Path, required=True)
    parser.add_argument("--base-source", type=Path, required=True)
    parser.add_argument("--execute", action="store_true", help="выполнить один реальный проход")
    args = parser.parse_args()
    try:
        settings = load_settings(PROJECT_ROOT / ".env")
        bundle, split = private_bundle(settings)
        seal = checked_seal(bundle / "protocol.json")
        profile = APIProfile.from_registry(yaml.safe_load(args.api_profile.read_text(encoding="utf-8")),
                                           seal["config"]["max_input_bytes"])
        if args.api_profile.resolve().is_relative_to(PROJECT_ROOT) or not profile.execution_admitted:
            raise FreezeError("нужен приватный профиль с явно подтверждённым допуском")
        protocol = yaml.safe_load(args.protocol.read_text(encoding="utf-8"))
        planned = plan(seal, split, protocol, api_profile=profile)
        if planned["blockers"]:
            raise FreezeError("бюджет или допуск не подтверждены")
        comparison = planned["comparison"]
        alpha = protocol["statistics"]["alpha"]
        if (comparison["correction"] != "holm" or not 0 < alpha < 1
                or any(type(comparison[k]) is not int or comparison[k] < 1 for k in ("bootstrap", "permutations"))):
            raise FreezeError("недопустимые параметры статистического сравнения")
        comparison["alpha"] = alpha
        if not args.execute:
            check_access(settings, split)
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        data = cfg["data"]
        base = PROJECT_ROOT / data["dir"] if data.get("dir") else settings.data_dir
        if (not data["labeled"]
                or not all((base / name).is_file() and os.access(base / name, os.R_OK)
                           for name in (data["rule"], *data["labeled"]))):
            raise FreezeError("исходная выгрузка или правило метки недоступны")
        policy_hash = checked_seal(bundle / POLICY_FILE)["protocol_hash"]
        policies = load_bound_policies(bundle, seal)
        if policy_hash != checked_seal(bundle / POLICY_FILE)["protocol_hash"]:
            raise FreezeError("печать политик #8 изменилась во время проверки")
        run_base(args)
        with TemporaryDirectory() as cache:
            models, _ = restore_checked_bundle(
                bundle, split, replace(settings, cache_dir=Path(cache)),
                llm_only=True, require_matching_runtime=True,
            )
            if args.execute:
                execute(args, settings, split, seal, cfg, (protocol, profile, comparison), models, policies,
                        policy_hash)
    except Exception as error:
        if type(error) in (FreezeError, APIProfileError):
            detail = str(error)
        else:
            frames = extract_tb(error.__traceback__)
            step = next((frame for frame in reversed(frames) if frame.filename == __file__), frames[0])
            detail = f"{type(error).__name__} в {step.name}, строка {step.lineno}"
        print(f"Общий holdout остановлен: {detail}.", file=sys.stderr)
        return 2
    print("Общий holdout завершён. Агрегаты сохранены в защищённом журнале."
          if args.execute else "Допуск, лимиты и снимки проверены. Резервация не создавалась.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
