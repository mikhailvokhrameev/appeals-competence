"""Fail-closed preflight for a future protected runner. No transport or model loading."""
import hashlib
import json
import os
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from pathlib import Path

from appeals.data.load import data_hash
from appeals.experiments.budget import VerifiedProbeContext, request_context, validate_request_size
from appeals.experiments.nested_cache import digest
from appeals.experiments.nested_plan import _folds


def check_protected(profile: dict, *, observed: dict, probe_device: Callable[[], str],
                    context: VerifiedProbeContext, load_dev: Callable,
                    requests: Callable[[object, list], Iterable[tuple[list[dict], int]]],
                    state: Path) -> list:
    """Compare the author-approved manifest with independently measured runtime facts.

    The caller supplies the complete worst-case schedule, including retries, and
    a device probe that reports the available GPU identity or fails.
    """
    if profile.get("mode") != "protected" or profile.get("execution_admitted") is not True:
        raise ValueError("требуется допуск автора")
    approved = profile.get("manifest")
    required = {"models", "instructions", "parser", "source", "lock", "python", "dependencies",
                "tokenizer", "device", "data_hash", "rule_hash"}
    if (not isinstance(approved, dict) or not required <= approved.keys()
            or any(not approved[k] for k in required) or approved != observed):
        raise ValueError("несовместимые артефакты или версии")
    if not isinstance(context, VerifiedProbeContext) or context.tokenizer_fingerprint != approved["tokenizer"]:
        raise ValueError("несовместимый токенизатор")
    device = probe_device()
    if not isinstance(device, str) or not device.startswith("cuda:") or device != approved["device"]:
        raise ValueError("требуется отдельный профиль устройства")
    limits = profile.get("limits", {})
    for name in ("max_model_calls", "max_input_tokens_per_call", "max_tokens",
                 "max_inner_folds", "max_outer_folds"):
        if type(limits.get(name)) is not int or limits[name] <= 0:
            raise ValueError("отсутствует квота")
    private = os.environ.get("APPEALS_DATA_DIR")
    repository = Path(__file__).resolve().parents[3]
    if (not private or not state.resolve().is_relative_to(Path(private).resolve())
            or state.resolve().is_relative_to(repository)):
        raise ValueError("требуется защищённый каталог")
    journal_path = state / "nested-access.log"
    if journal_path.is_symlink():
        raise ValueError("недопустимый путь журнала")
    with journal_path.open("a", encoding="utf-8") as journal:
        journal.write(json.dumps({"time": datetime.now(timezone.utc).isoformat(),
                                  "profile": digest(profile), "operation": "preflight"}) + "\n")
    dev = load_dev()
    if data_hash(dev) != approved["data_hash"]:
        raise ValueError("несовместимые данные")
    folds, _ = _folds(dev, profile)
    schedule = approved.get("schedule")
    if not isinstance(schedule, dict) or type(schedule.get("calls")) is not int or schedule["calls"] <= 0:
        raise ValueError("требуется утверждённое расписание")
    if schedule["calls"] > limits["max_model_calls"]:
        raise ValueError("превышена квота")
    total = calls = 0
    fingerprint = hashlib.sha256()
    with request_context(max_input_tokens=limits["max_input_tokens_per_call"],
                         context_window=context.context_window, count_tokens=context.count_tokens):
        for messages, output in requests(dev, folds):
            validate_request_size(messages, output, required=True)
            fingerprint.update(digest([messages, output]).encode())
            calls += 1
            total += context.count_tokens(messages) + output
            if calls > limits["max_model_calls"] or total > limits["max_tokens"]:
                raise ValueError("превышена квота")
    if calls != schedule["calls"] or fingerprint.hexdigest() != schedule.get("sha256"):
        raise ValueError("несовместимое расписание")
    return folds
