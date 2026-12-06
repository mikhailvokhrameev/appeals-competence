"""Проверить приватный комплект exp1 без оценки на данных и вызовов LLM."""

from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from traceback import extract_tb
import warnings

from sklearn.exceptions import InconsistentVersionWarning

from appeals.config import load_settings
from appeals.data.split import Split
from appeals.eval.harness import _score_contract
from appeals.eval.routing import RoutingPolicy
from appeals.experiments.protocol import artifact_identity, digest, restore_model, runtime_identity
from collect_exp1_dev_votes import COMPONENTS
from freeze_exp1_grouped_dev import BASE_METHODS, BETA, FreezeError, read_json

PROMPTS = {name for name, _, _ in COMPONENTS}
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOTS = set(BASE_METHODS) | PROMPTS
ROUTES = {"cascade": ["llm_zero", "llm_verify"], "hybrid": ["encoder_lr", "llm_few"]}


def checked_seal(path, expected=None):
    seal = read_json(path)
    payload = {key: value for key, value in seal.items() if key != "protocol_hash"}
    if digest(payload) != seal["protocol_hash"] or (expected and seal["protocol_hash"] != expected):
        raise FreezeError(f"{path.name}: контрольная сумма протокола не совпадает")
    return seal


def restore_checked_bundle(bundle, split, settings, *, base_only=False, llm_only=False,
                           require_matching_runtime=False):
    seal = checked_seal(bundle / "protocol.json")
    config, selection, artifacts = seal["config"], seal["selection"], seal["artifacts"]
    expected = {"experiment": "exp1", "stage": "grouped_dev_freeze", "holdout_admitted": False,
                "split": split.fingerprint(), "data": split.params["data_hash"], "beta": BETA}
    if any(config[key] != value for key, value in expected.items()):
        raise FreezeError("комплект не соответствует текущему разбиению exp1")
    methods = selection["methods"]
    if (set(methods) != SNAPSHOTS | ROUTES.keys() or set(config["specs"]) != SNAPSHOTS
            or set(artifacts["snapshots"]) != SNAPSHOTS or set(selection["prompts"]) != PROMPTS
            or set(artifacts["base_protocols"]) != set(BASE_METHODS)):
        raise FreezeError("состав комплекта не соответствует плану")
    for name, method in methods.items():
        threshold = method["threshold"]
        if name == "all_cb" and threshold is None:
            continue
        if type(threshold) not in (int, float) or not math.isfinite(threshold):
            raise FreezeError(f"{name}: недопустимый порог")
    for name, stages in ROUTES.items():
        method = methods[name]
        if method["components"] != stages or method["threshold"] != 0.5:
            raise FreezeError(f"{name}: недопустимый состав маршрута")
        RoutingPolicy(**{key: float(value) for key, value in method["policy"].items()})

    if settings.fake_backends:
        raise FreezeError("отключите поддельные бэкенды для проверки реального комплекта")
    expected_states, runtimes = {}, {}
    if not base_only:
        url, _, model = settings.require_llm()
        if digest([url, model, settings.llm_deployment_version]) != config["llm_backend"]:
            raise FreezeError("текущий LLM-бэкенд отличается от зафиксированного")
        expected_states.update(selection["prompts"])
        runtimes["комплект"] = seal["runtime"]
    for name in BASE_METHODS:
        base = checked_seal(bundle / f"{name}.protocol.json", artifacts["base_protocols"][name])
        if (base["config"]["selected"] != config["specs"][name]
                or any(base["config"][key] != config[key] for key in ("split", "data", "beta"))
                or base["selection"]["threshold"] != methods[name]["threshold"]
                or base["artifacts"]["snapshot_sha256"] != artifacts["snapshots"][name]
                or base["artifacts"]["identity"]["fake"] is not False):
            raise FreezeError(f"{name}: исходная печать расходится с комплектом")
        if llm_only:
            continue
        if name == "encoder_lr":
            encoder = artifact_identity(Path(settings.embedder_path))
            if base["artifacts"]["identity"]["encoder"] != encoder:
                raise FreezeError("текущий артефакт эмбеддера отличается от зафиксированного")
        expected_states[name] = base["selection"]["frozen"]
        runtimes[name] = base["runtime"]

    snapshots = {}
    for name in sorted(SNAPSHOTS):
        path = bundle / f"{name}.pkl"
        if path.is_symlink():
            raise FreezeError(f"{name}: снимок должен находиться в комплекте")
        blob = path.read_bytes()
        if sha256(blob).hexdigest() != artifacts["snapshots"][name]:
            raise FreezeError(f"{name}: контрольная сумма снимка не совпадает")
        if name in expected_states:
            snapshots[name] = blob

    current = runtime_identity()
    differences = {name: sorted(key for key in current if old.get(key) != current[key])
                   for name, old in runtimes.items()}
    for name, changed in differences.items():
        if changed:
            print(f"{name}: отличаются {', '.join(changed)}", file=sys.stderr)
    if require_matching_runtime and any(differences.values()):
        raise FreezeError("для расчёта оценок нужна исходная среда снимков")

    models = {}
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        for name, blob in snapshots.items():
            restored = restore_model(blob, settings)
            state = restored.frozen_state()
            if name in BASE_METHODS:
                state = _score_contract(state, config["specs"][name])
            if digest(state) != digest(expected_states[name]):
                raise FreezeError(f"{name}: состояние после восстановления отличается от печати")
            models[name] = restored
    return models, not any(differences.values())


def check_bundle(bundle, split, settings, *, base_only=False, llm_only=False):
    with TemporaryDirectory() as cache:
        isolated = replace(settings, cache_dir=Path(cache))
        _, matched = restore_checked_bundle(bundle, split, isolated, base_only=base_only, llm_only=llm_only)
    return matched


def private_bundle(settings):
    split = Split.load(settings.data_dir / "splits" / "exp1.json")
    root = (settings.data_dir / "frozen").resolve()
    bundle = root / f"exp1-grouped-{split.fingerprint()}"
    if (root.is_relative_to(PROJECT_ROOT) or bundle.is_symlink()
            or bundle.stat().st_mode & 0o077):
        raise FreezeError("комплект должен быть приватным каталогом вне репозитория")
    return bundle, split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--base-only", action="store_true", help="восстановить только базовые модели")
    group.add_argument("--llm-only", action="store_true", help="восстановить только LLM-компоненты")
    args = parser.parse_args()
    try:
        settings = load_settings(PROJECT_ROOT / ".env")
        bundle, split = private_bundle(settings)
        matched = check_bundle(bundle, split, settings, base_only=args.base_only, llm_only=args.llm_only)
    except Exception as error:
        if type(error) is FreezeError:
            detail = f" {error}"
        else:
            frames = extract_tb(error.__traceback__)
            step = next((frame for frame in reversed(frames) if frame.filename == __file__), frames[0])
            detail = f" {step.name}, строка {step.lineno}."
        print(f"Проверка остановлена: {type(error).__name__}.{detail}", file=sys.stderr)
        return 2
    restored = "Снимки LLM" if args.llm_only else "Базовые снимки" if args.base_only else "Снимки"
    print(f"Контрольные суммы проверены. {restored} восстановлены. Допуск holdout в комплекте отсутствует.")
    return 0 if matched else 1


if __name__ == "__main__":
    raise SystemExit(main())
