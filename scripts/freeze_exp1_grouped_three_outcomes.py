"""Подобрать и зафиксировать исследовательские политики трёх исходов на dev."""

from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml

from appeals.config import load_settings
from appeals.eval.harness import _freeze_lock
from appeals.experiments.exp3 import ThreeWayPolicy, fit_three_way
from appeals.experiments.protocol import atomic_json, digest, freeze_protocol, runtime_identity
from check_exp1_grouped_freeze import PROJECT_ROOT, ROUTES, checked_seal, private_bundle
from freeze_exp1_grouped_dev import BETA, FreezeError, check_access, read_json, vote_evidence
from run_exp1_llm_exploratory import prepare_dev

SINGLE_STAGE = ("tfidf_lr", "encoder_lr", "llm_zero", "llm_few")
METHODS = set(SINGLE_STAGE) | ROUTES.keys()
POLICY_FILE = "three-outcomes.protocol.json"
DEFAULT_SCENARIOS = PROJECT_ROOT / "experiments/configs/exp1_grouped_three_outcomes.yaml"


def validate_registry(registry):
    roster, scenarios = registry["methods"], registry["scenarios"]
    if (registry["version"] != "exp1-grouped-three-outcomes-1" or set(roster) != METHODS
            or len(roster) != len(METHODS) or not scenarios):
        raise FreezeError("реестр сценариев не соответствует составу #8")
    keys = set()
    for case in scenarios:
        if (set(case) != {"x", "y_max", "basis"}
                or any(type(case[name]) not in (int, float) or not 0 <= case[name] <= 1
                       for name in ("x", "y_max"))
                or not isinstance(case["basis"], str) or not case["basis"].strip()):
            raise FreezeError("нужны допустимые X/Y и явное обоснование сценария")
        keys.add((case["x"], case["y_max"]))
    if len(keys) != len(scenarios):
        raise FreezeError("сценарии X/Y должны быть уникальны")
    limit = registry["max_policy_optimizations"]
    if type(limit) is not int or len(METHODS) * len(scenarios) > limit:
        raise FreezeError("превышен лимит подбора политик #8")


def base_oof(name, path, seal, split, bundle):
    state = read_json(path / "dev.json")
    original = checked_seal(bundle / f"{name}.protocol.json", seal["artifacts"]["base_protocols"][name])
    if (state["selected_spec"] != seal["config"]["specs"][name]
            or state["split_fingerprint"] != split.fingerprint()
            or state["data_hash"] != split.params["data_hash"] or state["beta"] != BETA
            or state["threshold"] != original["selection"]["threshold"]
            or state["final_state"]["protocol_hash"] != original["protocol_hash"]):
        raise FreezeError(f"{name}: состояние базового dev расходится с комплектом")
    raw = (path / "dev_oof.csv").read_bytes()
    frame = pd.read_csv(BytesIO(raw), dtype={"id": str}).set_index("id")
    ids = split.dev_ids
    if frame.index.has_duplicates or set(frame.index) != set(ids) or set(frame["repeat"]) != {0}:
        raise FreezeError(f"{name}: ожидаются OOF-оценки всех строк dev за один проход")
    scores = frame.loc[ids, "score"].to_numpy(dtype=float)
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise FreezeError(f"{name}: недопустимые OOF-оценки")
    return scores, sha256(raw).hexdigest()


def fit_policies(registry, labels, scores):
    validate_registry(registry)
    policies = {}
    for name in registry["methods"]:
        matrix = np.column_stack([scores[stage] for stage in ROUTES[name]]) if name in ROUTES else scores[name]
        fitted = []
        for scenario in registry["scenarios"]:
            policy = fit_three_way(labels, matrix, **scenario).to_dict()
            policy["boundaries"] = [[value if np.isfinite(value) else str(value) for value in pair]
                                    for pair in policy["boundaries"]]
            fitted.append(policy)
        policies[name] = fitted
    return policies


def load_bound_policies(bundle, parent):
    path = bundle / POLICY_FILE
    if path.is_symlink():
        raise FreezeError("печать политик #8 должна находиться в комплекте")
    seal = checked_seal(path)
    config = seal["config"]
    if (config["stage"] != "grouped_three_outcomes_dev"
            or config["parent_protocol_hash"] != parent["protocol_hash"]
            or any(config[key] != parent["config"][key] for key in ("split", "data"))
            or config["routes"] != ROUTES
            or seal["artifacts"]["dev_scores"] != parent["artifacts"]["dev_scores"]):
        raise FreezeError("политики #8 относятся к другому комплекту")
    registry = config["registry"]
    validate_registry(registry)
    raw = seal["selection"]["policies"]
    if set(raw) != METHODS:
        raise FreezeError("политики #8 не покрывают согласованный состав")
    policies = {}
    for name, entries in raw.items():
        if len(entries) != len(registry["scenarios"]):
            raise FreezeError(f"{name}: зафиксированы не все сценарии")
        fitted = []
        for case, entry in zip(registry["scenarios"], entries, strict=True):
            bounds = tuple(tuple(float(value) for value in pair) for pair in entry["boundaries"])
            if (any(entry[key] != value for key, value in case.items())
                    or len(bounds) != (2 if name in ROUTES else 1)
                    or any(not low <= high for low, high in bounds)
                    or not 0 <= entry["auto_share_dev"] <= 1):
                raise FreezeError(f"{name}: зафиксированная политика расходится со сценарием")
            fitted.append(ThreeWayPolicy(**{**entry, "boundaries": bounds}))
        policies[name] = fitted
    return policies


def freeze(args, settings, split, bundle):
    registry = yaml.safe_load(args.scenarios.read_text(encoding="utf-8"))
    validate_registry(registry)
    votes_dir = args.votes.resolve()
    if votes_dir.is_relative_to(PROJECT_ROOT):
        raise FreezeError("каталог голосов должен быть вне репозитория")
    target = bundle / POLICY_FILE
    with _freeze_lock(settings):
        if target.exists() or target.is_symlink():
            raise FreezeError("политики #8 уже зафиксированы для этого комплекта")
        check_access(settings, split)
        seal = checked_seal(bundle / "protocol.json")
        config, artifacts = seal["config"], seal["artifacts"]
        if (config["stage"] != "grouped_dev_freeze" or config["holdout_admitted"] is not False
                or config["split"] != split.fingerprint() or config["data"] != split.params["data_hash"]):
            raise FreezeError("комплект не соответствует текущему разбиению exp1")
        if seal["runtime"] != runtime_identity():
            raise FreezeError("для подбора #8 нужна среда, в которой зафиксирован комплект LLM")

        dev, fingerprint, _ = prepare_dev(SimpleNamespace(config=args.config, synthetic=False), None)
        if fingerprint != split.fingerprint() or dev.index.tolist() != split.dev_ids:
            raise FreezeError("выгрузка dev или порядок строк отличаются от замороженного разбиения")
        scores, contract, backend = vote_evidence(votes_dir, dev, split, settings, config["max_input_bytes"])
        if contract != artifacts["votes_contract"] or backend != config["llm_backend"]:
            raise FreezeError("контракт LLM-голосов отличается от комплекта")
        base_run = settings.data_dir / "runs" / "exp1_base"
        encoder, encoder_sha = base_oof("encoder_lr", base_run / "encoder_lr", seal, split, bundle)
        tfidf, tfidf_sha = base_oof("tfidf_lr", base_run / "tfidf_lr", seal, split, bundle)
        frozen_scores = {**scores, "encoder_lr": encoder}
        if (encoder_sha != artifacts["encoder_oof_sha256"]
                or digest({name: values.tolist() for name, values in frozen_scores.items()}) != artifacts["dev_scores"]):
            raise FreezeError("сохранённые оценки изменились после фиксации комплекта")
        policies = fit_policies(registry, dev["label"].to_numpy(dtype=int), {**frozen_scores, "tfidf_lr": tfidf})
        frozen = freeze_protocol(
            {"stage": "grouped_three_outcomes_dev", "parent_protocol_hash": seal["protocol_hash"],
             "split": fingerprint, "data": config["data"], "registry": registry,
             "routes": ROUTES},
            {"policies": policies},
            {"encoder_oof_sha256": encoder_sha, "tfidf_oof_sha256": tfidf_sha,
             "dev_scores": artifacts["dev_scores"]},
        )
        check_access(settings, split)
        atomic_json(target, frozen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="приватный конфиг базового dev")
    parser.add_argument("--votes", type=Path, required=True, help="каталог завершённого сбора голосов")
    parser.add_argument("--scenarios", type=Path, default=DEFAULT_SCENARIOS)
    args = parser.parse_args()
    try:
        settings = load_settings(PROJECT_ROOT / ".env")
        bundle, split = private_bundle(settings)
        freeze(args, settings, split, bundle)
    except Exception as error:
        detail = f" {error}" if type(error) is FreezeError else ""
        print(f"Фиксация #8 остановлена: {type(error).__name__}.{detail}", file=sys.stderr)
        return 2
    print(f"Сценарии #8 зафиксированы в {POLICY_FILE}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
