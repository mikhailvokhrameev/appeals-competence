"""Offline byte envelope for the nested comparison."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

from appeals.config import Settings
from appeals.experiments.nested_budget import components
from appeals.experiments.nested_cache import digest
from appeals.models.llm.prompting import LLMPrompt
from appeals.models.onejev import system_one_request
from appeals.models.registry import build

ATTEMPTS_PER_CALL = 2


def input_bytes(messages: list[dict]) -> int:
    # Fixed role order is tracked independently. Server chat framing is unknown.
    return sum(len(message["content"].encode("utf-8")) for message in messages)


def _longest_examples(fit: pd.DataFrame) -> list[tuple[str, int]]:
    longest = [
        sorted(fit.loc[fit.label == label, "text"], key=lambda text: -len(text.encode("utf-8")))[:2]
        for label in (1, 0)
    ]
    return [(text, label) for pair in zip(*longest, strict=True)
            for text, label in zip(pair, (1, 0), strict=True)]


def _account(row: dict, sizes: list[int], votes: int) -> None:
    row["logical_calls"] += len(sizes) * votes
    row["input_bytes"] += sum(sizes) * votes
    row["max_input_bytes"] = max(row["max_input_bytes"], max(sizes))


def schedule_bytes(plan: dict, frame: pd.DataFrame) -> tuple[dict, dict]:
    """Account for all candidates, including full second-stage outer controls."""
    data = frame.assign(id=frame.id.astype(str)).sort_values("id").set_index("id")
    settings = Settings(data_dir=Path("."), cache_dir=Path("."), fake_backends=True)
    models: dict[tuple[str, str], LLMPrompt] = {}
    for method, variants in plan["llm_candidates"].items():
        for variant, spec in variants.items():
            model = build(spec, settings)
            if not isinstance(model, LLMPrompt):
                raise ValueError("несовместимая модель LLM")
            models[method, variant] = model
    rows: dict[tuple[str, ...], dict] = {}
    shape_maxima: dict[tuple[str, str], list[int]] = {}
    outer_bound: dict[str, int] = defaultdict(int)
    partitions_sha = hashlib.sha256()
    stages = list(components(plan))
    for fold in plan["folds"]:
        train = data.drop(index=fold["test"])
        partitions = [(train.drop(index=ids), ids, "inner") for ids in fold["inner"]]
        partitions.append((train, fold["test"], "outer_control"))
        for fit, ids, phase in partitions:
            sizes_by_shape = {}
            bound = _longest_examples(fit)
            for shape, model in models.items():
                nearest = model.example_selection == "nearest"
                if model.k_shot and not nearest:
                    model.fit(fit.text.tolist(), fit.label.to_numpy(), fit.reset_index()[["id"]])
                lengths = []
                for text in data.loc[ids, "text"]:
                    examples = bound if nearest else model.selected_examples(text)
                    messages = model.render_messages(text, examples)
                    lengths.append([len(message["content"].encode("utf-8")) for message in messages])
                sizes_by_shape[shape] = [sum(pair) for pair in lengths]
                maxima = shape_maxima.setdefault(shape, [0, 0, 0])
                for index, value in enumerate((max(sizes_by_shape[shape]), *map(max, zip(*lengths)))):
                    maxima[index] = max(maxima[index], value)
                partitions_sha.update(bytes.fromhex(digest([fold["repeat"], fold["fold"], phase,
                                                            ids, shape, lengths])))
            selected: dict[tuple[str, str], list[tuple[int, int, int]]] = defaultdict(list)
            for method, candidate, stage, source, variant in stages:
                shape = source, variant
                model = models[shape]
                row = rows.setdefault((phase, method, candidate, stage), dict(
                    phase=phase, method=method, candidate=candidate, stage=stage,
                    shape="/".join(shape), roles=["system", "user"], max_tokens=model.max_tokens,
                    logical_calls=0, input_bytes=0, max_input_bytes=0,
                    examples=("top_two_utf8_per_class" if model.example_selection == "nearest"
                              else model.example_selection),
                ))
                sizes = sizes_by_shape[shape]
                _account(row, sizes, model.n_runs)
                if phase == "outer_control":
                    selected[method, stage].append((len(sizes) * model.n_runs,
                                                    sum(sizes) * model.n_runs,
                                                    len(sizes) * model.n_runs * model.max_tokens))
            for candidates in selected.values():
                for field, values in zip(("logical_calls", "input_bytes", "output_token_reserve"),
                                         zip(*candidates), strict=True):
                    outer_bound[field] += max(values)
    classes = list(rows.values())
    for row in classes:
        row["attempts"] = row["logical_calls"] * ATTEMPTS_PER_CALL
        row["attempt_input_bytes"] = row["input_bytes"] * ATTEMPTS_PER_CALL
        row["attempt_output_token_reserve"] = row["attempts"] * row["max_tokens"]
    totals = {
        phase: {field: sum(row[field] for row in classes if row["phase"] == phase)
                for field in ("logical_calls", "attempts", "input_bytes", "attempt_input_bytes",
                              "attempt_output_token_reserve")}
        for phase in ("inner", "outer_control")
    }
    onejev = []
    for variant in plan["onejev_definitions"]:
        question, order = variant.split("/")
        if any(len(text) > 4096 for text in data.text):
            raise ValueError("превышен предел OneJev")
        # Use the same System One object as the local runner. Its transport has its own budget.
        sizes = [len(json.dumps(system_one_request(text, question, order), ensure_ascii=False).encode("utf-8"))
                 for text in dict.fromkeys(data.text)]
        attempts = len(sizes) * ATTEMPTS_PER_CALL
        onejev.append(dict(variant=variant, logical_uses=15 * len(data),
                          calls_with_reuse=len(sizes), attempts=attempts,
                          max_reset_requests=attempts, max_payload_bytes=max(sizes),
                          attempt_payload_bytes=sum(sizes) * ATTEMPTS_PER_CALL))
    schedule = dict(classes=classes, totals=totals, onejev=onejev,
                    shape_envelopes={"/".join(shape): dict(total=values[0], system=values[1], user=values[2])
                                     for shape, values in shape_maxima.items()},
                    outer_selected_bound=dict(
                        outer_bound, attempts=outer_bound["logical_calls"] * ATTEMPTS_PER_CALL,
                        attempt_input_bytes=outer_bound["input_bytes"] * ATTEMPTS_PER_CALL,
                        attempt_output_token_reserve=outer_bound["output_token_reserve"] * ATTEMPTS_PER_CALL,
                    ),
                    partitions_sha256=partitions_sha.hexdigest(),
                    llm_reuse_credit=0, attempts_per_call=ATTEMPTS_PER_CALL)
    return schedule, {"/".join(shape): (models[shape], *maxima) for shape, maxima in shape_maxima.items()}


def plan_fingerprints(plan: dict) -> dict:
    return {key: digest(plan[key]) for key in ("llm_candidates", "onejev_definitions", "instructions",
                                               "source", "lock", "python", "dependencies")} | {
        key: plan[key] for key in ("data_hash", "rule_hash", "split_hash", "config_hash")
    }
