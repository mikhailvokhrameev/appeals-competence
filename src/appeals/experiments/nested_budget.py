"""Synthetic request schedule. Outer alternatives are mutually exclusive except OneJev."""
from collections import defaultdict
from pathlib import Path

from appeals.config import Settings
from appeals.experiments.budget import request_context, validate_request_size
from appeals.experiments.nested_cache import digest, onejev_key, vote_key
from appeals.models.llm.prompting import LLMPrompt
from appeals.models.registry import build


def words(messages):
    return sum(len(m["content"].split()) for m in messages)


def components(plan):
    for method, variants in plan["llm_candidates"].items():
        for name in variants:
            yield method, name, "single", method, name
    for name in plan["procedures"]["cascade"]:
        first, second = name.split("_")
        yield "cascade", name, "first", "llm_zero", first
        yield "cascade", name, "second", "llm_verify", second
    for name in plan["procedures"]["hybrid"]:
        yield "hybrid", name, "second", "llm_few", name


def fold_partitions(data, fold):
    """Yield the eligible training records and evaluation IDs for each partition."""
    train = data.drop(index=fold["test"])
    for ids in fold["inner"]:
        yield train.drop(index=ids), ids
    yield train, fold["test"]


def schedule(plan, frame, maximum):
    data = frame.assign(id=frame.id.astype(str)).sort_values("id").set_index("id")
    settings = Settings(data_dir=Path("."), cache_dir=Path("."), fake_backends=True)
    specs = plan["llm_candidates"]
    stages = list(components(plan))
    orders = sum(c["calls_per_appeal"] for c in plan["onejev_candidates"])
    per_record = orders + sum(specs[source][variant]["n_runs"] for _, _, _, source, variant in stages)
    logical = per_record * sum(len(f["test"]) + sum(map(len, f["inner"])) for f in plan["folds"])
    if maximum is not None and (type(maximum) is not int or logical > maximum):
        raise ValueError("превышен лимит логических запросов")

    rows = []
    unique = set()
    by_repeat = defaultdict(set)
    by_method = defaultdict(set)
    outer_bound = 0
    onejev = {}
    for variant in plan["onejev_definitions"]:
        keys = {}
        for identifier, text in data.text.items():
            if len(text) > 4096:
                raise ValueError("превышен предел OneJev")
            keys[identifier] = digest(onejev_key(variant, text))
        onejev[variant] = keys

    fixed = {}
    with request_context(max_input_tokens=8192, context_window=8256, count_tokens=words):
        for fold in plan["folds"]:
            outer_bound += len(fold["test"]) * sum(
                max(spec["n_runs"] for spec in variants.values()) for variants in specs.values()
            )
            # Full controls for cascade and hybrid, including the second stage.
            outer_bound += len(fold["test"]) * sum(
                next(iter(specs[method].values()))["n_runs"] for method in specs
            )
            for index, (fit, ids) in enumerate(fold_partitions(data, fold)):
                outer = index == len(fold["inner"])
                common = dict(repeat=fold["repeat"], fold=fold["fold"],
                              inner=None if outer else index)
                for method, grid in plan["baseline_candidates"].items():
                    for candidate, spec in enumerate(grid):
                        rows.append(dict(**common, method=method, candidate=candidate, spec=spec,
                                         stage="single", logical=0, unique=0, conditional=outer))
                        if method == "encoder_lr":
                            rows.append(dict(**common, method="hybrid", candidate=candidate, spec=spec,
                                             stage="first", logical=0, unique=0, conditional=outer))
                rendered = {}
                for method, candidate, stage, source, variant in stages:
                    spec = specs[source][variant]
                    if (source, variant) not in rendered:
                        model = build(spec, settings)
                        if not isinstance(model, LLMPrompt):
                            raise ValueError("несовместимая модель")
                        model.fit(fit.text.tolist(), fit.label.to_numpy(), fit.reset_index()[["id"]])
                        keys = set()
                        for text in data.loc[ids, "text"]:
                            if not model.k_shot and (source, variant, text) in fixed:
                                keys.update(fixed[source, variant, text])
                                continue
                            messages = model._messages(text)
                            validate_request_size(messages, model.max_tokens, required=True)
                            votes = {digest(vote_key(messages, model.temperature, run, False, model.max_tokens))
                                     for run in range(model.n_runs)}
                            if not model.k_shot:
                                fixed[source, variant, text] = votes
                            keys.update(votes)
                        rendered[source, variant] = keys
                    keys = rendered[source, variant]
                    unique.update(keys)
                    by_repeat[fold["repeat"]].update(keys)
                    by_method[method].update(keys)
                    rows.append(dict(**common, method=method, candidate=candidate, stage=stage,
                                     logical=len(ids) * spec["n_runs"], unique=len(keys),
                                     conditional=outer))
                for candidate in plan["onejev_candidates"]:
                    for order in candidate["orders"]:
                        variant = candidate["question"] + "/" + order
                        keys = {onejev[variant][i] for i in ids}
                        unique.update(keys)
                        by_repeat[fold["repeat"]].update(keys)
                        by_method["onejev"].update(keys)
                        rows.append(dict(**common, method="onejev", candidate=candidate["question"],
                                         stage=order, orders=candidate["orders"], logical=len(ids),
                                         unique=len(keys), conditional=False))
    if sum(row["logical"] for row in rows) != logical:
        raise ValueError("несогласованный бюджет")
    inner_calls = sum(row["logical"] for row in rows
                      if row["inner"] is not None and row["method"] != "onejev")
    onejev_unique = sum(len(set(keys.values())) for keys in onejev.values())
    return dict(rows=rows, logical=logical, unique=len(unique),
                execution_bound=inner_calls + outer_bound + onejev_unique,
                unique_by_repeat={str(k): len(v) for k, v in by_repeat.items()},
                unique_by_method={k: len(v) for k, v in by_method.items()},
                onejev_unique=onejev_unique,
                max_requests=maximum, device="cpu-synthetic")
