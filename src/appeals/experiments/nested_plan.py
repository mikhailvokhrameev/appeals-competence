"""Детерминированная подготовка вложенной CV без вызовов моделей."""

import hashlib
import json
import platform
from importlib.metadata import distributions
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import yaml

from appeals.data.groups import near_duplicate_groups
from appeals.data.load import data_hash, load_labeled
from appeals.data.labels import LabelRule
from appeals.data.split import grouped_inputs
from appeals.experiments.nested_budget import schedule
from appeals.experiments.nested_cv import build_nested_folds
from appeals.models.onejev import variant_definition
from appeals.models.registry import resolve_spec


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _folds(df, profile: dict) -> tuple[list[dict], dict[str, int]]:
    groups = near_duplicate_groups(df.text.tolist(), threshold=profile["grouping"]["threshold"])
    ids, gid, _, _ = grouped_inputs(df, groups)
    cv = profile["cv"]
    limits = profile["limits"]
    outer_count = cv["repeats"] * cv["outer"]
    if outer_count > limits["max_outer_folds"] or outer_count * cv["inner"] > limits["max_inner_folds"]:
        raise ValueError("превышен лимит фолдов")

    if (cv["repeats"], cv["outer"], cv["inner"]) != (3, 5, 5):
        raise ValueError("профиль требует три повтора схемы 5 × 5")
    ordered = df.assign(id=ids, group=[gid[i] for i in ids]).sort_values("id")
    k = 2 * profile["llm"]["examples_per_class"]
    graph = build_nested_folds(ordered, seed=cv["seed"], k_values=(k,))
    folds: list[dict] = []
    for fold in graph:
        train = ordered.iloc[fold["train_idx"]]
        folds.append({
            "repeat": fold["repeat"],
            "fold": fold["fold"],
            "test": ordered.iloc[fold["val_idx"]].id.tolist(),
            "inner": [train.iloc[val].id.tolist() for _, val in fold["inner_folds"]],
        })
    return folds, gid


def load_profile(root: Path, config: Path) -> tuple[bytes, dict]:
    raw = config.read_bytes()
    profile = yaml.safe_load(raw)
    if not isinstance(profile, dict) or profile.get("mode") != "synthetic":
        raise ValueError("защищённый профиль требует отдельного допуска автора")
    reference = root / "experiments/configs/nested_v1.yaml"
    if raw != reference.read_bytes() or profile.get("execution_admitted") is not False:
        raise ValueError("несовместимый профиль nested_v1")
    if profile["empty_branch"] != "infeasible":
        raise ValueError("unsupported three-outcome empty branch rule")
    statistics = profile["statistics"]
    if (statistics["inference"] != "descriptive_only"
            or statistics["correction"] != "none_descriptive_only"
            or statistics["mcnemar"] != "disabled_dependent_observations"
            or statistics["selection"] != "maximum_mean_then_unstable_leader_pairs"
            or statistics["bootstrap"]["confidence"] != 0.95
            or statistics["bootstrap"]["unit"] != "group_all_repeats"):
        raise ValueError("несовместимое правило сравнения")
    if len(profile["procedures"]) != 9 or profile["limits"]["max_model_calls"] != 0:
        raise ValueError("некорректный состав синтетического плана")
    return raw, profile


def prepare(root: Path, config: Path, out: Path, data: dict, *, include_onejev_average: bool = False, max_requests: int | None = None) -> tuple[dict, pd.DataFrame]:
    raw, profile = load_profile(root, config)
    base = root / data["dir"]
    rule = base / data["rule"]
    df = load_labeled([base / name for name in data["labeled"]], LabelRule.from_yaml(rule))
    plan = build_plan(root, raw, profile, df, rule, include_onejev_average=include_onejev_average)
    target = out / "nested-plan.json"
    if target.exists():
        previous = json.loads(target.read_bytes())
        if not isinstance(previous, dict):
            raise ValueError("несовместимый план, требуется новый каталог")
        previous_budget = previous.pop("budget", {})
        if previous != json.loads(json.dumps(plan)) or not isinstance(previous_budget, dict):
            raise ValueError("несовместимый план, требуется новый каталог")
        if max_requests is None:
            max_requests = previous_budget.get("max_requests")
        elif max_requests != previous_budget.get("max_requests"):
            raise ValueError("несовместимый план, требуется новый каталог")
    plan["budget"] = schedule(plan, df, max_requests)
    content = json.dumps(plan, sort_keys=True, ensure_ascii=False).encode()
    out.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(dir=out, delete=False)
    try:
        with tmp:
            tmp.write(content)
        target.hardlink_to(tmp.name)
    except FileExistsError:
        if target.read_bytes() != content:
            raise ValueError("несовместимый план, требуется новый каталог")
    finally:
        Path(tmp.name).unlink()
    return plan, df


def build_plan(root: Path, raw: bytes, profile: dict, df: pd.DataFrame, rule: Path, *,
               include_onejev_average: bool = False) -> dict:
    """Build the frozen request grid and fold manifest without executing or writing it."""
    folds, groups = _folds(df, profile)
    split = {"groups": groups, "folds": folds}
    llm = profile["llm"]
    llm_candidates: dict[str, dict[str, dict]] = {}
    for method in ("llm_zero", "llm_few", "llm_verify"):
        candidates = llm_candidates[method] = {}
        for variant in profile["procedures"][method]:
            prompt, _, strategy = variant.partition("_")
            version = {"original": 1, "revised": 2}[prompt]
            prefix = "verify_nested" if method == "llm_verify" else "classify"
            spec = {
                "method": method, "prompt": f"experiments/prompts/{prefix}_v{version}.md",
                "scoring_mode": "votes", "n_runs": llm["votes"],
                "temperature": llm["temperature"], "max_tokens": llm["max_tokens"],
            }
            if strategy:
                spec.update(k_shot=2 * llm["examples_per_class"], example_selection=strategy,
                            seed=profile["example_selection"]["seed"])
            if strategy == "nearest":
                spec["embedder_artifact"] = "fake"
            candidates[variant] = resolve_spec(spec)
    question_versions = [f"{question}-v1" for question in profile["procedures"]["onejev"]]
    order_sets = [[order] for order in profile["onejev_orders"]]
    if include_onejev_average:
        order_sets.append(list(profile["onejev_orders"]))
    onejev_candidates = [
        {"question": question, "orders": orders, "calls_per_appeal": len(orders)}
        for question in question_versions
        for orders in order_sets
    ]
    onejev_definitions = {
        f"{question}/{order}": variant_definition(question, order)
        for question in question_versions
        for order in profile["onejev_orders"]
    }
    sources = sorted((root / "src/appeals").rglob("*.py"))
    plan = {
        "kind": "synthetic_plan",
        "procedures": profile["procedures"],
        "procedure_order": list(profile["procedures"]),
        "statistics": profile["statistics"],
        "scenarios": profile["scenarios"],
        "baseline_candidates": {
            "all_cb": [resolve_spec({"method": "all_cb"})],
            **{
                method: [
                    resolve_spec({
                        "method": method, "C": c,
                        "class_weight": {"uniform": None, "balanced": "balanced"}[weight],
                        **({"embedder_artifact": "fake"} if method == "encoder_lr" else {}),
                    })
                    for weight in profile["procedures"][method]
                    for c in profile["lr_C"]
                ]
                for method in ("tfidf_lr", "encoder_lr")
            },
        },
        # Preserve the original plan key for consumers of the few-shot grid.
        "few_shot_candidates": llm_candidates["llm_few"],
        "llm_candidates": llm_candidates,
        "onejev_candidates": onejev_candidates,
        "onejev_definitions": onejev_definitions,
        "include_onejev_average": include_onejev_average,
        "onejev_unique_stub_requests": len(df) * len(onejev_definitions),
        "example_selection": profile["example_selection"],
        **split,
        "split_hash": hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest(),
        "data_hash": data_hash(df),
        "rule_hash": _digest(rule),
        "config_hash": hashlib.sha256(raw).hexdigest(),
        "artifacts": profile["artifacts"],
        "instructions": {p.name: _digest(p) for p in (root / "experiments/prompts").glob("*_v[12].md")},
        "source": {str(p.relative_to(root)): _digest(p) for p in sources},
        "lock": _digest(root / "uv.lock"),
        "python": platform.python_version(),
        "dependencies": {d.name: d.version for d in distributions()},
    }
    return plan
