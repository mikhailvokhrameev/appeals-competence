import json
from pathlib import Path

from appeals.cli import main


def test_nested_baselines_cli_saves_complete_outer_decisions(tmp_path):
    config = Path("experiments/configs/nested_v1.yaml")
    assert main(["nested-baselines-smoke", str(config), "--out", str(tmp_path)]) == 0

    plan = json.loads((tmp_path / "nested-plan.json").read_text())
    selections = json.loads((tmp_path / "baselines/selections.json").read_text())
    results = json.loads((tmp_path / "baselines/outer.json").read_text())
    assert len(selections) == len(results) == 15
    for fold, selection, result in zip(plan["folds"], selections, results, strict=True):
        assert result["repeat"] == selection["repeat"] == fold["repeat"]
        assert result["fold"] == selection["fold"] == fold["fold"]
        assert list(result["ids"]) == fold["test"]
        assert selection["procedures"]["all_cb"]["threshold"] is None
        assert result["procedures"]["all_cb"]["decisions"] == [1] * len(fold["test"])
        for method in ("tfidf_lr", "encoder_lr"):
            trials = selection["procedures"][method]["trials"]
            assert {(trial["spec"]["C"], trial["spec"]["class_weight"]) for trial in trials} == {
                (c, weight) for c in (.01, .1, 1, 10, 100) for weight in (None, "balanced")
            }
            assert len(result["procedures"][method]["decisions"]) == len(fold["test"])
            assert result["procedures"][method]["cost"]["llm_calls"] == 0


def test_fixed_outer_fold_selection_ignores_external_labels(tmp_path):
    from appeals.cli import REPO_ROOT, SYNTHETIC_DATA
    from appeals.experiments.nested_baselines import run_baselines
    from appeals.experiments.nested_plan import prepare

    config = REPO_ROOT / "experiments/configs/nested_v1.yaml"
    plan, dev = prepare(REPO_ROOT, config, tmp_path, SYNTHETIC_DATA)
    fold = plan["folds"][0]
    plan = {**plan, "folds": [fold]}
    original = tmp_path / "original"
    changed = tmp_path / "changed"
    run_baselines(plan, dev, original)
    mask = dev.id.astype(str).isin(fold["test"])
    dev.loc[mask, "label"] = 1 - dev.loc[mask, "label"]
    run_baselines(plan, dev, changed)

    before, after = [
        json.loads((path / "selections.json").read_text())[0]["procedures"]
        for path in (original, changed)
    ]
    for method in before:
        assert before[method]["spec"] == after[method]["spec"]
        assert before[method]["threshold"] == after[method]["threshold"]
        assert [trial["fbeta"] for trial in before[method]["trials"]] == [
            trial["fbeta"] for trial in after[method]["trials"]
        ]
    outer_before, outer_after = [
        json.loads((path / "outer.json").read_text())[0]["procedures"]
        for path in (original, changed)
    ]
    for method in before:
        assert outer_before[method]["decisions"] == outer_after[method]["decisions"]
    assert outer_before["all_cb"]["metrics"]["confusion_counts"] != outer_after["all_cb"]["metrics"]["confusion_counts"]


def test_exact_ties_compare_calls_and_only_comparable_tokens():
    from fractions import Fraction

    from appeals.experiments.nested_baselines import Trial, choose_trial
    from appeals.models.base import CostLog

    simple = Trial({}, .5, Fraction(2, 4), CostLog(llm_calls=2, tokens_in=100, calls_with_prompt_tokens=2))
    cheap = Trial({}, .5, Fraction(1, 2), CostLog(llm_calls=2, tokens_in=20, calls_with_prompt_tokens=2))
    expensive = Trial({}, .5, Fraction(1, 2), CostLog(llm_calls=3, tokens_in=1, calls_with_prompt_tokens=3))
    assert choose_trial([expensive, simple, cheap], same_token_accounting=True) is cheap
    assert choose_trial([expensive, simple, cheap]) is simple
    cheap.cost.calls_with_prompt_tokens = 1
    assert choose_trial([expensive, simple, cheap], same_token_accounting=True) is simple
