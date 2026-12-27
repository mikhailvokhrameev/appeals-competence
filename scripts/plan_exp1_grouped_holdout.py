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
from appeals.experiments.grouped import comparison_plan
from appeals.models.llm.preflight import load_research_context
from check_exp1_grouped_freeze import PROJECT_ROOT, ROUTES, SNAPSHOTS, checked_seal, private_bundle
from exp1_grouped_api import APIProfile, APIProfileError
from collect_exp1_dev_votes import COMPONENTS, VOTES
from freeze_exp1_grouped_dev import BETA, FreezeError, check_access, check_routes
from freeze_exp1_grouped_three_outcomes import POLICY_FILE, load_bound_policies
from run_exp1_llm_exploratory import MAX_OUTPUT_TOKENS

CONTROLS = {"cascade_first_stage": "llm_zero", "cascade_verify_all": "llm_verify"}


def plan(seal, split, protocol, *, api_profile=None):
    config, methods = seal["config"], seal["selection"]["methods"]
    expected = {"experiment": "exp1", "stage": "grouped_dev_freeze", "split": split.fingerprint(),
                "data": split.params["data_hash"], "beta": BETA}
    if any(config[key] != value for key, value in expected.items()):
        raise FreezeError("комплект не соответствует текущему разбиению exp1")
    if set(methods) != SNAPSHOTS | ROUTES.keys() or set(config["specs"]) != SNAPSHOTS:
        raise FreezeError("состав комплекта не соответствует общему сравнению")
    check_routes(methods)
    if config.get("comparison") != comparison_plan(methods, protocol):
        raise FreezeError("протокол сравнения отличается от замороженного плана; требуется новая фиксация dev")
    declared_controls = protocol.get("comparison_controls", {})
    if {name: item["source"] for name, item in declared_controls.items()} != CONTROLS:
        raise FreezeError("контроли каскада расходятся с замороженными компонентами")
    stats = protocol["statistics"]
    bootstrap, test = stats["bootstrap"], stats["test"]
    samples, permutations = bootstrap["n_resamples"], test["n_resamples"]
    # Exact enumeration sizes are powers of two. Both limits must allow the same sizes.
    exact_limit = test["exact_enumeration_limit"]
    alpha = stats["alpha"]
    if (stats["metric"] != "fbeta_difference" or stats["confidence_level"] != 0.95
            or stats["sampling_unit"] != "original_group" or stats["correction"] != "holm"
            or bootstrap["method"] != "paired_group" or bootstrap["interval_method"] != "paired_group_percentile"
            or bootstrap["invalid_resample_policy"] != "report_undefined_metrics_and_valid_draw_count_no_silent_replacement"
            or test["method"] != "paired_group_permutation" or test["alternative"] != "two_sided"
            or test["monte_carlo_correction"] != "(extreme+1)/(draws+1)"
            or stats["additional_analysis"] != "mcnemar_if_assumptions_hold"
            or stats["equivalence_margin"] is not None
            or type(alpha) not in (int, float) or not 0 < alpha < 1
            or any(type(value) is not int or value < 1 for value in (samples, permutations, exact_limit))
            or exact_limit.bit_length() != permutations.bit_length()):
        raise FreezeError("недопустимые параметры статистического сравнения")
    pairs = stats["confirmatory_pairs"]
    available = set(methods) | CONTROLS.keys()
    if (not pairs or any(len(pair) != 2 or pair[0] == pair[1] or set(pair) - available for pair in pairs)
            or len({frozenset(pair) for pair in pairs}) != len(pairs)):
        raise FreezeError("семейство пар сравнения не соответствует составу методов")

    n_holdout = len(split.holdout_ids)
    if n_holdout == 0:
        raise FreezeError("сохранённый holdout пуст")
    # Each component scores all rows once for the standalone controls. Routing and
    # declared scenarios can reuse those same vectors, including second-stage scores.
    if api_profile is None:
        max_input_tokens = protocol["search"]["budget"]["max_input_tokens_per_call"]
        nodes = build_execution_graph(
            {"grids": {name: [spec] for name, spec in sorted(config["specs"].items())},
             "n_holdout": n_holdout, "max_input_tokens_per_call": max_input_tokens}, [], stage="holdout",
        )
        estimate = summarize_budget(nodes)
        calls_by_component = {node["resolved_spec"]["method"]: node["logical_calls_bound"]
                              for node in nodes if node["logical_calls_bound"]}
        admitted = protocol.get("execution_admitted") is True
    else:
        max_input_tokens = None
        calls_by_component = {}
        for name, _, _ in COMPONENTS:
            spec = config["specs"][name]
            if (spec["method"] != name or spec["scoring_mode"] != "votes"
                    or spec["n_runs"] != VOTES or spec["max_tokens"] != MAX_OUTPUT_TOKENS):
                raise FreezeError(f"{name}: зафиксированные параметры не подходят профилю API")
            calls_by_component[name] = n_holdout * VOTES
        calls = sum(calls_by_component.values())
        estimate = {"lr_fits": 0, "policy_optimizations": 0, "logical_llm_calls": calls,
                    "tokens": None, "network_attempts": calls}
        admitted = api_profile.execution_admitted

    blockers = []
    if not admitted:
        blockers.append("author_admission_missing")
    try:
        if api_profile is None:
            validate_budget(estimate, protocol.get("stage_limits", {}).get("holdout"))
        else:
            api_profile.validate_limits(estimate)
        budget_status = "within_declared_limits"
    except (ValueError, ConfigError):
        budget_status = "limits_missing_invalid_or_exceeded"
        blockers.append("stage_budget_missing_invalid_or_exceeded")

    return {
        "stage": "holdout_plan",
        "execution_enabled": False,
        "input_contract": "verified_tokenizer" if api_profile is None else "utf8_message_content_bytes",
        "workload": estimate,
        "budget_status": budget_status,
        "holdout_records": n_holdout,
        "max_input_bytes_at_freeze": config["max_input_bytes"],
        "proposed_max_input_tokens_per_call": max_input_tokens,
        "logical_calls_by_component": calls_by_component,
        "comparison": {"methods": sorted(methods), "controls": CONTROLS, "pairs": pairs,
                       "beta": BETA, "bootstrap": samples, "permutations": permutations,
                       "correction": stats["correction"], "alpha": alpha},
        "blockers": blockers,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROJECT_ROOT / "experiments/configs/protocol.yaml")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--probe-context", type=Path, help="приватный YAML проверенного токенизатора")
    group.add_argument("--api-profile", type=Path, help="YAML профиля доступного API")
    args = parser.parse_args()
    try:
        settings = load_settings(PROJECT_ROOT / ".env")
        bundle, split = private_bundle(settings)
        seal = checked_seal(bundle / "protocol.json")
        protocol = yaml.safe_load(args.protocol.read_text(encoding="utf-8"))
        profile = None
        if args.api_profile is not None:
            profile = APIProfile.from_registry(yaml.safe_load(args.api_profile.read_text(encoding="utf-8")),
                                               seal["config"]["max_input_bytes"])
        result = plan(seal, split, protocol, api_profile=profile)
        blockers = result["blockers"]
        check_access(settings, split)
        result["access_history"] = "no_matching_records_in_local_logs"
        url, _, model = settings.require_llm()
        if settings.fake_backends or digest([url, model, settings.llm_deployment_version]) != seal["config"]["llm_backend"]:
            blockers.append("llm_backend_mismatch")
        if profile is not None:
            result["token_accounting"] = "server_usage_when_reported"
        elif args.probe_context is None:
            blockers.append("verified_tokenizer_context_required")
        else:
            try:
                load_research_context(args.probe_context, settings)
            except ConfigError:
                blockers.append("verified_tokenizer_context_required")
        policy_path = bundle / POLICY_FILE
        if policy_path.exists() or policy_path.is_symlink():
            policies = load_bound_policies(bundle, seal)
            result["three_outcome_scenarios_by_method"] = {name: len(items) for name, items in policies.items()}
        else:
            blockers.append("three_outcome_policies_not_bound")
    except Exception as error:
        detail = f" {error}" if type(error) in (FreezeError, APIProfileError) else ""
        print(f"Планирование остановлено: {type(error).__name__}.{detail}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
