"""Finite dev-only selection; OOF estimates are optimistic tuning estimates."""
from dataclasses import dataclass
import json

from appeals.eval.harness import DevResult, HarnessError, run_dev, finalize_dev
from appeals.models import registry
from appeals.models.base import CostLog


@dataclass
class SelectionResult:
    selected_spec: dict
    candidate_results: list[DevResult]
    threshold: float | None
    criterion: float
    cost: CostLog
    reason: str
    dev: DevResult


def validate_candidates(candidates):
    """Resolve finite candidates and reject seed tuning before any fit."""
    if not candidates:
        raise HarnessError("нет кандидатов")
    specs = [registry.resolve_spec(spec) for spec in candidates]
    def seeds(value, path=()):
        found = {}
        if isinstance(value, dict):
            for key, child in value.items():
                if key == "seed" or key.endswith("_seed"):
                    found[path + (key,)] = child
                else:
                    found.update(seeds(child, path + (key,)))
        elif isinstance(value, list):
            for index, child in enumerate(value):
                found.update(seeds(child, path + (index,)))
        return found
    maps = [seeds(spec) for spec in specs]
    for path in set().union(*(set(mapping) for mapping in maps)):
        values = [mapping[path] for mapping in maps if path in mapping]
        if any(value != values[0] for value in values[1:]):
            raise HarnessError("seed нельзя подбирать по качеству")
    return specs


def select_method(candidates, df, split, settings, beta=0.5, *, dataset_hash=None) -> SelectionResult:
    """Select solely by Fβ, then logical calls and canonical full specification.

    Callers supply a predeclared finite space. Seed variation is sensitivity analysis,
    never a search dimension. Real execution requires the author admission gate.
    """
    specs = validate_candidates(candidates)
    from appeals.experiments.execution import at, candidate_path, planned
    results = []
    for spec in specs:
        with at(candidate_path(spec, winner=False)):
            results.append(run_dev(spec, df, split, settings, beta, freeze_final=False, dataset_hash=dataset_hash))
    def key(result):
        return (-result.dev_metrics['fbeta'], result.cost.llm_calls,
                json.dumps(result.selected_spec, sort_keys=True, ensure_ascii=False, default=str))
    chosen = planned("select", "select", len(split.dev_ids), min, results, key=key)
    cost = CostLog()
    for result in results:
        cost.add(result.cost)
    with at(candidate_path(chosen.selected_spec, winner=True)):
        finalize_dev(chosen.selected_spec, chosen, df, split, settings, beta, dataset_hash=dataset_hash)
    return SelectionResult(chosen.selected_spec, results, chosen.threshold,
                           chosen.dev_metrics['fbeta'], cost,
                           'max Fbeta; min logical LLM calls; canonical specification', chosen)


def declared_candidates(name: str, protocol: dict) -> list[dict]:
    """Resolve supported 16D finite spaces. 16H supplies learned-policy resolvers.

    No field may be silently dropped: unfinished contracts abort before fitting.
    """
    import inspect
    definition = protocol.get("methods", {}).get(name)
    if not definition or definition.get("admitted") is False:
        raise HarnessError("method is not admitted in declared protocol")
    if name in {"cascade", "hybrid"}:
        fixed = definition.get("fixed_proposal", {})
        if fixed.get("failure_policy") != "abort_incomplete_scores":
            raise HarnessError("routing requires abort_incomplete_scores")
        result = []
        if name == "hybrid":
            if set(fixed) != {"failure_policy"}:
                raise HarnessError("unsupported routing fixed fields")
            encoders = declared_candidates("encoder_lr", protocol)
            few = declared_candidates("llm_few", protocol)
            for candidate in definition.get("candidates", []):
                if set(candidate) != {"encoder_candidate", "few_candidate", "routing"} or candidate["routing"] != "exact_group_oof":
                    raise HarnessError("unsupported routing candidate")
                if any(type(candidate[field]) is not int or candidate[field] < 0
                       for field in ("encoder_candidate", "few_candidate")):
                    raise HarnessError("invalid routing component index")
                try:
                    result.append({"method": "hybrid", "cheap": encoders[candidate["encoder_candidate"]],
                                   "llm": few[candidate["few_candidate"]]})
                except (IndexError, TypeError):
                    raise HarnessError("invalid routing component index") from None
        else:
            expected = {"verify_prompt", "verify_scoring", "verify_runs", "verify_temperature", "verify_max_tokens", "failure_policy"}
            if set(fixed) != expected:
                raise HarnessError("unsupported cascade fixed fields")
            first = declared_candidates("llm_zero", protocol)[0]
            if first.get("scoring", first.get("scoring_mode")) != "votes":
                raise HarnessError("cascade first stage requires votes")
            for candidate in definition.get("candidates", []):
                if candidate != {"first_stage": "llm_zero_candidate_0", "second_stage": "verify_votes_3", "routing": "exact_group_oof"}:
                    raise HarnessError("unsupported cascade component reference")
                second = {"method": "llm_zero", "prompt": fixed["verify_prompt"],
                          "scoring": fixed["verify_scoring"], "n_runs": fixed["verify_runs"],
                          "temperature": fixed["verify_temperature"], "max_tokens": fixed["verify_max_tokens"]}
                result.append({"method": "cascade", "first_stage_spec": first, "second_stage_spec": second})
        if not result:
            raise HarnessError("empty routing candidate space")
        return result
    if name not in {"tfidf_lr", "all_cb", "encoder_lr", "llm_zero", "llm_few", "llm_verify"}:
        raise HarnessError("unsupported artifact/scoring fields require explicit verified resolver")
    if name == "all_cb":
        if definition.get("candidates") != [{"decision": 1}]:
            raise HarnessError("unsupported all_cb decision")
        return [{"method": "all_cb"}]
    allowed = set(inspect.signature(registry._METHODS[name]).parameters) - {"settings"}
    if name == "encoder_lr":
        allowed |= {"C", "class_weight", "seed", "max_iter", "embedder_artifact"}
    elif name in {"llm_zero", "llm_few", "llm_verify"}:
        from appeals.models.llm.prompting import LLMPrompt
        allowed |= set(inspect.signature(LLMPrompt).parameters) - {"client", "prompt_path", "embedder"}
        allowed |= {"scoring", "prompt_sha", "parser_version", "render_version", "selection_policy"}
        if name == "llm_few":
            allowed.add("embedder_artifact")
    fixed = definition.get("fixed_proposal", {})
    candidates = definition.get("candidates", [])
    if not candidates:
        raise HarnessError("empty declared candidate space")
    result = []
    for candidate in candidates:
        params = {**fixed, **candidate}
        if set(params) - allowed:
            raise HarnessError("unsupported declared parameters: " + ", ".join(sorted(set(params) - allowed)))
        if name in {"llm_zero", "llm_few", "llm_verify"} and "prompt_sha" not in params:
            from hashlib import sha256
            from appeals.models.registry import REPO_ROOT
            params["prompt_sha"] = sha256((REPO_ROOT / params["prompt"]).read_bytes()).hexdigest()
        if set(definition.get("required_fields", [])) - set(params):
            raise HarnessError("incomplete declared parameter specification")
        result.append({"method": name, **params})
    return result
