"""Рассчитать приватный план общего holdout без чтения выборки и резервирования."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import yaml

from appeals.config import ConfigError, load_settings
from appeals.experiments.budget import build_execution_graph, summarize_budget, validate_budget
from appeals.experiments.protocol import digest
from appeals.models.llm.preflight import load_research_context
from check_exp1_grouped_freeze import PROJECT_ROOT, ROUTES, SNAPSHOTS, checked_seal, private_bundle
from freeze_exp1_grouped_dev import BETA, FreezeError, check_access

CONTROLS = {"cascade_first_stage": "llm_zero", "cascade_verify_all": "llm_verify"}


def plan(seal, split, protocol):
    config, methods = seal["config"], seal["selection"]["methods"]
    expected = {"experiment": "exp1", "stage": "grouped_dev_freeze", "split": split.fingerprint(),
                "data": split.params["data_hash"], "beta": BETA}
    if any(config[key] != value for key, value in expected.items()):
        raise FreezeError("комплект не соответствует текущему разбиению exp1")
    if set(methods) != SNAPSHOTS | ROUTES.keys() or set(config["specs"]) != SNAPSHOTS:
        raise FreezeError("состав комплекта не соответствует общему сравнению")
    for route, stages in ROUTES.items():
        if methods[route]["components"] != stages:
            raise FreezeError(f"{route}: состав маршрута изменился")
    declared_controls = protocol.get("comparison_controls", {})
    if {name: item["source"] for name, item in declared_controls.items()} != CONTROLS:
        raise FreezeError("контроли каскада расходятся с замороженными компонентами")
    stats = protocol["statistics"]
    pairs = stats["confirmatory_pairs"]
    available = set(methods) | CONTROLS.keys()
    if (not pairs or any(len(pair) != 2 or pair[0] == pair[1] or set(pair) - available for pair in pairs)
            or len({frozenset(pair) for pair in pairs}) != len(pairs)):
        raise FreezeError("семейство пар сравнения не соответствует составу методов")

    n_holdout = len(split.holdout_ids)
    if n_holdout == 0:
        raise FreezeError("сохранённый holdout пуст")
    max_input_tokens = protocol["search"]["budget"]["max_input_tokens_per_call"]
    # Each component scores all rows once for the standalone controls. Routing and
    # declared scenarios can reuse those same vectors, including second-stage scores.
    nodes = build_execution_graph(
        {"grids": {name: [spec] for name, spec in sorted(config["specs"].items())},
         "n_holdout": n_holdout, "max_input_tokens_per_call": max_input_tokens}, [], stage="holdout",
    )
    estimate = summarize_budget(nodes)
    blockers = []
    if protocol.get("execution_admitted") is not True:
        blockers.append("author_admission_missing")
    try:
        validate_budget(estimate, protocol.get("stage_limits", {}).get("holdout"))
        budget_status = "within_declared_limits"
    except (ValueError, ConfigError):
        budget_status = "limits_missing_invalid_or_exceeded"
        blockers.append("stage_budget_missing_invalid_or_exceeded")

    return {
        "stage": "holdout_plan",
        "execution_enabled": False,
        "workload": estimate,
        "budget_status": budget_status,
        "holdout_records": n_holdout,
        "max_input_bytes_at_freeze": config["max_input_bytes"],
        "proposed_max_input_tokens_per_call": max_input_tokens,
        "logical_calls_by_component": {
            node["resolved_spec"]["method"]: node["logical_calls_bound"]
            for node in nodes if node["logical_calls_bound"]
        },
        "comparison": {"methods": sorted(methods), "controls": CONTROLS, "pairs": pairs,
                       "beta": BETA, "bootstrap": stats["bootstrap"]["n_resamples"],
                       "permutations": stats["test"]["n_resamples"], "correction": stats["correction"]},
        "blockers": blockers,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROJECT_ROOT / "experiments/configs/protocol.yaml")
    parser.add_argument("--probe-context", type=Path, help="приватный YAML проверенного токенизатора")
    args = parser.parse_args()
    try:
        settings = load_settings(PROJECT_ROOT / ".env")
        bundle, split = private_bundle(settings)
        seal = checked_seal(bundle / "protocol.json")
        protocol = yaml.safe_load(args.protocol.read_text(encoding="utf-8"))
        result = plan(seal, split, protocol)
        blockers = result["blockers"]
        check_access(settings, split)
        result["access_history"] = "no_matching_records_in_local_logs"
        url, _, model = settings.require_llm()
        if settings.fake_backends or digest([url, model, settings.llm_deployment_version]) != seal["config"]["llm_backend"]:
            blockers.append("llm_backend_mismatch")
        if args.probe_context is None:
            blockers.append("verified_tokenizer_context_required")
        else:
            try:
                load_research_context(args.probe_context, settings)
            except ConfigError:
                blockers.append("verified_tokenizer_context_required")
        # This bundle format contains binary policies only. A declared grid in
        # the registry is insufficient until its fitted policies are bound.
        blockers.extend(["three_outcome_policies_not_bound", "grouped_holdout_runner_not_connected"])
    except Exception as error:
        detail = f" {error}" if type(error) is FreezeError else ""
        print(f"Планирование остановлено: {type(error).__name__}.{detail}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
