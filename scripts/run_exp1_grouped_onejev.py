"""Зафиксировать план и провести отдельную оценку OneJev для задачи №76."""

import argparse
import csv
import fcntl
from hashlib import file_digest
import math
import os
from pathlib import Path
import signal
import sys
import time
from traceback import extract_tb
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from appeals.config import load_settings
from appeals.eval.harness import _append_access, _freeze_lock, _metrics_with_ci
from appeals.eval.results import _clean, check_no_raw
from appeals.experiments.protocol import atomic_json, digest, reserve_holdout
from appeals.experiments.grouped import ROUTES, standalone_calls
from compare_exp1_grouped_pairs import (
    BETA, METHODS, RESERVATION_NAME, compare_pairs, load_verified_archive,
)
from check_exp1_grouped_freeze import PROJECT_ROOT, private_bundle
from freeze_exp1_grouped_dev import FreezeError, check_access, read_json
from prepare_onejev_dev import PROFILE_PATH, check_artifacts, gpu_budget, run, time_limit
from render_grouped_holdout_results import render_grouped_holdout

RUN = "exp1-grouped-onejev-issue76"


def dev_threshold(path, profile, split):
    saved = read_json(path)
    client = PROJECT_ROOT / "src/appeals/models/onejev.py"
    with client.open("rb") as stream:
        client_hash = file_digest(stream, "sha256").hexdigest()
    result = saved["result"]
    threshold = result["threshold"]
    if (saved["profile_hash"] != digest({key: value for key, value in saved.items() if key != "profile_hash"})
            or saved["profile"] != profile or saved["split_hash"] != split.fingerprint()
            or saved["client_source_sha256"] != client_hash
            or saved["holdout_max_requests"] != len(split.holdout_ids)
            or result["dev_records"] != len(split.dev_ids) or not math.isfinite(threshold)):
        raise FreezeError("профиль OneJev на dev не соответствует разбиению или клиенту")
    return threshold, saved


def evaluate(args, settings, split, package, holdout, saved_dev, planned):
    profile = saved_dev["profile"]
    budget = profile["budget"]
    run_hash = digest(package)
    data, fingerprint = split.params["data_hash"], split.fingerprint()
    locks = settings.data_dir / "locks"
    root = locks / "reservations" / RUN
    expected_text = holdout["text"]
    if any(not isinstance(text, str) or len(text) > profile["input"]["max_chars"] for text in expected_text):
        raise FreezeError("входной предел OneJev превышен")
    env = {key: value for key, value in os.environ.items()
           if key in {"PATH", "LD_LIBRARY_PATH", "LANG", "LC_ALL", "CUDA_VISIBLE_DEVICES"}}
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               QEV_DEBIAS=str(profile["engine"]["debias"]), NO_PROXY="*", no_proxy="*")
    check_artifacts(args, profile, env)
    reservation = None
    work_dir = root / digest([data, fingerprint])
    work_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
    original_dir = locks / "reservations" / RESERVATION_NAME / work_dir.name
    original_hash = read_json(original_dir / "reservation.json")["protocol_hash"]

    def previous_gpu_samples():
        samples = []
        for attempt in range(1, reservation.state["attempts"]):
            log = work_dir / f"attempt-{attempt}-gpu.log"
            if not log.exists():
                # A process killed before its finally block leaves its
                # temporary backend directory and original measurement log.
                manifest = work_dir / f"attempt-{attempt}-backend.json"
                if not manifest.exists():
                    # The reservation was interrupted before any request
                    # could be made in this attempt.
                    continue
                name = read_json(manifest)["directory"]
                if Path(name).name != name or not name.startswith("backend-"):
                    raise FreezeError("недопустимый каталог измерений")
                log = work_dir / name / "gpu.log"
            with log.open(newline="", encoding="utf-8") as stream:
                attempt_samples = list(csv.reader(stream))
            gpu_budget(attempt_samples, budget)
            samples.extend(attempt_samples)
        return samples

    def acquire():
        nonlocal reservation
        with _freeze_lock(settings):
            if read_json(settings.data_dir / f"{RUN}-plan.json") != package:
                raise FreezeError("план дополнительного прохода изменился после фиксации")
            existing = (work_dir / "reservation.json").exists()
            check_access(settings, split, resume_hash=original_hash, reservation_directory=original_dir,
                         additional_reservation=(work_dir, run_hash) if existing else None)
            entries = (locks / "holdout_access.log").read_text().splitlines()
            access_key = [RUN, run_hash, fingerprint, data, "forced=no"]
            related = [line.split("\t")[1:] for line in entries
                       if line.split("\t")[3:5] == [fingerprint, data]]
            expected = [[RESERVATION_NAME, original_hash, fingerprint, data, "forced=no"]]
            logged = access_key in related
            if logged and existing:
                expected.append(access_key)
            if sorted(related) != sorted(expected):
                raise FreezeError("журнал доступа не соответствует резервациям")
            path = work_dir / "predictions.json"
            reason = {"issue": 76, "reason": args.reason}
            if existing:
                state = read_json(work_dir / "reservation.json")
                if (state["forced"] or state["data_hash"] != data or state["split_hash"] != fingerprint
                        or read_json(work_dir / "plan.json") != package
                        or read_json(work_dir / "reason.json") != reason):
                    raise FreezeError("резервация, план или основание допуска изменились")
            else:
                atomic_json(work_dir / "plan.json", package)
                atomic_json(work_dir / "reason.json", reason)
                atomic_json(path, {"plan_hash": run_hash, "rows": [], "pending": None, "elapsed_seconds": 0.0})
            if not logged and read_json(path) != {"plan_hash": run_hash, "rows": [], "pending": None, "elapsed_seconds": 0.0}:
                raise FreezeError("начальная контрольная точка не соответствует журналу доступа")
            reservation = reserve_holdout(run_hash, data, fingerprint, root)
            if not logged:
                _append_access(locks, RUN, run_hash, fingerprint, data, False)
        return path

    def score(model, rows, _profile):
        if model.frozen_state() != saved_dev["result"]["request_contract"]:
            raise FreezeError("контракт запросов отличается от dev")
        path = acquire()
        checkpoint = read_json(path)
        predictions = checkpoint["rows"]
        previous_count = len(predictions)
        elapsed = checkpoint["elapsed_seconds"]
        if (checkpoint["plan_hash"] != run_hash or checkpoint["pending"] is not None
                or [row["id"] for row in predictions] != rows.index.tolist()[:previous_count]
                or not all(math.isfinite(row["score"]) and 0 <= row["score"] <= 1 for row in predictions)
                or not math.isfinite(elapsed) or not 0 <= elapsed < budget["holdout_time_seconds"]):
            raise FreezeError("контрольная точка повреждена, бюджет исчерпан или исход запроса неизвестен")
        if reservation.resumed:
            samples = previous_gpu_samples()
            with (Path(backend) / "gpu.log").open(newline="", encoding="utf-8") as stream:
                samples.extend(csv.reader(stream))
            gpu_budget(samples, budget)
            if len({(row[1].strip(), row[2].strip()) for row in samples}) != 1:
                raise FreezeError("условия замера GPU изменились")
        atomic_json(work_dir / f"attempt-{reservation.state['attempts']}-backend.json",
                    {"directory": Path(backend).name})
        started = time.monotonic()
        signal.alarm(math.ceil(budget["holdout_time_seconds"] - elapsed))
        try:
            for row_id, text in rows["text"].iloc[previous_count:].items():
                # Persist the intent before invoking the model. An ambiguous
                # request cannot be retried under the one-attempt budget.
                atomic_json(path, {**checkpoint, "pending": row_id})
                value, = model.predict_proba([text], None)
                calls = len(predictions) + 1 - previous_count
                if (not math.isfinite(value) or not 0 <= value <= 1 or model.cost.failures
                        or model.cost.llm_calls != calls or model.cost.network_attempts != 2 * calls):
                    raise FreezeError("недопустимая оценка или число запросов OneJev")
                predictions.append({"id": row_id, "score": float(value)})
                checkpoint.update(pending=None, elapsed_seconds=elapsed + time.monotonic() - started)
                atomic_json(path, checkpoint)
        finally:
            signal.alarm(0)
        count = len(rows)
        remaining = count - previous_count
        seconds = elapsed + time.monotonic() - started
        if (model.cost.llm_calls != remaining or model.cost.network_attempts != 2 * remaining
                or seconds > budget["holdout_time_seconds"]
                or model.cost.failures):
            raise FreezeError("число запросов отличается от допущенного бюджета")
        return {"elapsed_seconds": seconds, "requests": count,
                "transport_requests": 2 * count,
                "calculated_llama_calls_upper_bound": budget["max_llama_calls_per_text"] * count}

    status = "failed"
    try:
        resources_path = work_dir / "resources.json"
        if resources_path.exists():
            # The inference and its measurement were committed. Recover only
            # the report, preserving the original resource profile exactly.
            checkpoint = read_json(acquire())
            resources = read_json(resources_path)
            if (checkpoint["plan_hash"] != run_hash or checkpoint["pending"] is not None
                    or [row["id"] for row in checkpoint["rows"]] != holdout.index.tolist()
                    or resources["requests"] != len(holdout)
                    or resources["transport_requests"] != 2 * len(holdout)
                    or resources["request_contract"] != saved_dev["result"]["request_contract"]):
                raise FreezeError("сохранённые прогнозы или ресурсы не соответствуют плану")
            planned(reservation.directory, resources)
            status = "results_written"
            return
        with TemporaryDirectory(prefix="backend-", dir=work_dir) as backend:
            try:
                resources = run(args, Path(backend), holdout, profile, env, score=score)
            finally:
                if reservation is not None:
                    for log in Path(backend).glob("*.log"):
                        log.replace(reservation.directory / f"attempt-{reservation.state['attempts']}-{log.name}")
        if reservation.resumed:
            # Include measurements from every attempt, keeping log files
            # distinct for auditing the cumulative resource budget.
            samples = previous_gpu_samples()
            with (work_dir / f"attempt-{reservation.state['attempts']}-gpu.log").open(newline="", encoding="utf-8") as stream:
                samples.extend(csv.reader(stream))
            gpu = resources["gpu"]
            if {(row[1].strip(), row[2].strip()) for row in samples} != {(gpu["name"], gpu["driver"])}:
                raise FreezeError("условия замера GPU изменились")
            gpu.update(samples=len(samples), peak_device_mib=gpu_budget(samples, budget))
            resources["resumed_attempts"] = reservation.state["attempts"]
        atomic_json(resources_path, resources)
        planned(reservation.directory, resources)
        status = "results_written"
    finally:
        if reservation is not None:
            reservation.finish(status)


def execute(args):
    settings = load_settings(PROJECT_ROOT / ".env")
    root = settings.data_dir.resolve(strict=True)
    if root.is_relative_to(PROJECT_ROOT):
        raise FreezeError("требуется APPEALS_DATA_DIR вне репозитория")
    for path in (args.dev_profile, args.config):
        if not path.resolve(strict=True).is_relative_to(root):
            raise FreezeError("конфиг и профиль dev должны находиться в защищённом каталоге")
    if yaml.safe_load(args.config.read_text()).get("execution_admitted") is False:
        raise FreezeError("реальное выполнение запрещено конфигом")
    bundle, split = private_bundle(settings)
    data, fingerprint = split.params["data_hash"], split.fingerprint()
    directory = root / "locks" / "reservations" / RESERVATION_NAME / digest([data, fingerprint])
    if directory.resolve() != directory or directory.stat().st_mode & 0o077:
        raise FreezeError("исходная резервация должна быть приватной")
    frame, holdout, labels, groups, decisions, comparison, historical, provenance = load_verified_archive(
        settings, bundle, split, directory, args.config, read_only=args.stage != "freeze",
    )
    profile = yaml.safe_load(PROFILE_PATH.read_text())
    threshold, saved = dev_threshold(args.dev_profile, profile, split)
    package = {
        "issue": 76, "profile_hash": saved["profile_hash"], "threshold_dev": threshold,
        "archive": provenance, "historical_aggregate_hash": digest(historical),
        "comparison": comparison,
        "additional_exploratory_pairs": [["onejev", method] for method in sorted(METHODS)],
        "request_limit": len(holdout), "time_limit_seconds": profile["budget"]["holdout_time_seconds"],
        "failure_policy": "stop_on_first_failure_no_retry_no_fallback",
        "resource_conditions": "one CUDA GPU; serial cold pass; 1 Hz device samples; inference and checkpoint wall time",
        "executor_sha256": digest({
            name: (PROJECT_ROOT / "scripts" / name).read_text(encoding="utf-8")
            for name in ("run_exp1_grouped_onejev.py", "prepare_onejev_dev.py", "compare_exp1_grouped_pairs.py",
                         "freeze_exp1_grouped_dev.py")
        }),
    }
    plan_path = root / f"{RUN}-plan.json"
    if args.stage == "freeze":
        compare_pairs(labels, groups, decisions, comparison, historical["confirmatory_pairs"],
                      seed=split.seed, dependent_rows=split.params.get("dependent_rows") is True)
        with _freeze_lock(settings):
            reserved = root / "locks" / "reservations" / RUN / digest([data, fingerprint])
            if (reserved / "reservation.json").exists():
                raise FreezeError("план нельзя менять после резервирования")
            if plan_path.exists() and read_json(plan_path) != package:
                previous = read_json(plan_path)
                atomic_json(root / f"{RUN}-plan-{digest(previous)}.json", previous)
            atomic_json(plan_path, package)
        return
    if args.stage != "summarize" and read_json(plan_path) != package:
        raise FreezeError("план дополнительного прохода изменился после фиксации")
    if args.stage == "summarize":
        # Reproduction uses the original executor fingerprint from the sealed
        # run; the current analysis code may have been updated afterwards.
        stored = read_json(plan_path)
        if {k: v for k, v in stored.items() if k != "executor_sha256"} != {
                k: v for k, v in package.items() if k != "executor_sha256"}:
            raise FreezeError("данные или настройки отличаются от плана")
        package = stored


    def summarize(out, resources):
        saved_predictions = read_json(out / "predictions.json")
        rows = saved_predictions["rows"]
        scores = np.asarray([row["score"] for row in rows])
        if (saved_predictions["plan_hash"] != digest(package)
                or [row["id"] for row in rows] != split.holdout_ids
                or not np.isfinite(scores).all() or not ((scores >= 0) & (scores <= 1)).all()):
            raise FreezeError("прогнозы OneJev не покрывают архив в порядке разбиения")
        for row, label, group in zip(rows, labels, groups, strict=True):
            expected = {"label": int(label), "group": str(group),
                        "decision": int(row["score"] >= threshold)}
            if any(key in row and row[key] != value for key, value in expected.items()):
                raise FreezeError("метка, группа или решение OneJev отличаются от разбиения и порога")
            row.update(expected)
        atomic_json(out / "predictions.json", saved_predictions)
        pairs = compare_pairs(labels, groups, {**decisions, "onejev": scores >= threshold}, comparison,
                              historical["confirmatory_pairs"], seed=split.seed,
                              dependent_rows=split.params.get("dependent_rows") is True)
        archive_scores = read_json(directory / "scores.json")["scores"]
        methods = {}
        for name, item in historical["methods"].items():
            values = np.asarray(archive_scores.get(name, decisions[name]))
            # Decisions are verified against frozen component scores; use the
            # original threshold for ranking methods and the binary route output.
            threshold_old = read_json(bundle / "protocol.json")["selection"]["methods"][name]["threshold"]
            if name in ROUTES:
                threshold_old = None
            metrics = _metrics_with_ci(labels, values, threshold_old, groups,
                                       BETA, comparison["bootstrap"], split.seed)
            methods[name] = {**item, "metrics": metrics, "coverage": 1.0,
                             "score_kind": "decision" if name in ROUTES or name == "all_cb" else "uncalibrated_score",
                             "logical_calls_if_executed_separately": standalone_calls(
                                 name, len(labels), item.get("routes_to_second_stage", 0))}

        methods["onejev"] = {
            "metrics": _metrics_with_ci(labels, scores, threshold, groups, BETA, comparison["bootstrap"], split.seed),
            "coverage": 1.0, "score_kind": "uncalibrated_score",
            "logical_calls_if_executed_separately": len(labels),
            "subgroups": {
                name: _metrics_with_ci(labels[mask], scores[mask], threshold, groups[mask],
                                       BETA, comparison["bootstrap"], split.seed)
                for name, mask in (("banks", holdout.banks.to_numpy(dtype=bool)),
                                   ("other", ~holdout.banks.to_numpy(dtype=bool)))
            },
        }
        aggregate = _clean({
            **historical, **pairs, "methods": methods,
            "base_cost": {**historical.get("base_cost", {}), "onejev": {
                "seconds": resources["elapsed_seconds"], "network_attempts": resources["transport_requests"],
                "llm_calls": resources["requests"],
            }},
            "ap_note": "AP для двоичных скоров использует один нетривиальный порог и уровень включения всех строк. "
                       "Такие скоры не ранжируют обращения внутри каждого решения.",
            "onejev_resources": {key: value for key, value in resources.items() if key != "request_contract"},
        })
        check_no_raw(aggregate, frame)
        atomic_json(out / "metrics.json", aggregate)
        render_grouped_holdout(aggregate, out / "comparison")

    if args.stage == "summarize":
        out = root / "locks" / "reservations" / RUN / digest([data, fingerprint])
        state = read_json(out / "reservation.json")
        key = [RUN, digest(package), fingerprint, data, "forced=no"]
        entries = (root / "locks/holdout_access.log").read_text().splitlines()
        if (read_json(out / "plan.json") != package or state["protocol_hash"] != digest(package)
                or state["status"] != "results_written" or state["forced"]
                or sum(line.split("\t")[1:] == key for line in entries) != 1):
            raise FreezeError("завершённая резервация не соответствует плану")
        with (out / "lease").open("a+b") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            summarize(out, read_json(out / "resources.json"))
        return
    evaluate(args, settings, split, package, holdout, saved, summarize)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "holdout", "summarize"))
    for name in ("config", "dev-profile", "weights", "tokenizer", "qev-python", "llama-server"):
        parser.add_argument(f"--{name}", type=Path, required=name in ("config", "dev-profile"))
    parser.add_argument("--reason", help="основание авторского допуска, записывается в защищённом журнале")
    args = parser.parse_args()
    if args.stage == "holdout" and not all((args.reason and args.reason.strip(), args.weights, args.tokenizer,
                                            args.qev_python, args.llama_server)):
        parser.error("для holdout нужны основание допуска и пути ко всем артефактам")
    signal.signal(signal.SIGALRM, time_limit)
    try:
        execute(args)
    except Exception as error:
        step = extract_tb(error.__traceback__)[-1]
        print(f"Дополнение остановлено ({type(error).__name__}, {step.name}, строка {step.lineno}).",
              file=sys.stderr)
        return 2
    print("План зафиксирован." if args.stage == "freeze" else
          "Девять процедур сведены в защищённом каталоге.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
