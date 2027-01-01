import pandas as pd
import pytest

from appeals.experiments.nested_comparison import compare


def example():
    dev = pd.DataFrame({"id": list("abcd"), "label": [1, 1, 0, 0]})
    folds = []
    results = []
    for repeat, predictions in enumerate(([1, 0, 1, 0], [1, 1, 0, 0], [0, 0, 0, 0])):
        for fold, part in enumerate((slice(0, 1), slice(1, 4))):
            key = dict(repeat=repeat, fold=fold)
            ids = dev.id.tolist()[part]
            folds.append(dict(**key, test=ids))
            results.append(dict(**key, ids=ids, procedures={"hybrid": {"decisions": predictions[part]}}))
    return dict(folds=folds, procedures={"hybrid": []}), dev, results


def test_repeat_metrics():
    report = compare(*example())
    row, = report["rows"]
    assert report["status"] == "complete"
    assert row["mean_repeat_fbeta"] == pytest.approx(.5)
    assert [r["fbeta"] for r in row["repeats"]] == pytest.approx([.5, 1, 0])
    first = row["repeats"][0]
    assert first["confusion_counts"] == dict(tp=1, tn=1, fp=1, fn=1)
    assert first["tn_rate"] == first["fn_rate"] == .5


def test_duplicate_masks_missing_and_refusal():
    plan, dev, results = example()
    results[1]["ids"] = ["b", "b", "d"]
    outcome = results[1]["procedures"]["hybrid"]
    outcome.update(decisions=[None, 1, 0], vote_failures={"empty": 2})
    report = compare(plan, dev, results)
    assert report["status"] == "incomplete"
    row, = report["rows"]
    assert row["mean_repeat_fbeta"] is None
    first = row["repeats"][0]
    assert first["missing"] == first["duplicates"] == first["refusals"] == 1
    assert first["vote_failures"] == {"empty": 2}
    assert first["fbeta"] is None


@pytest.mark.parametrize("label, rate", [(1, "tn_rate"), (0, "fn_rate")])
def test_undefined_rate(label, rate):
    plan, dev, results = example()
    dev["label"] = label
    assert compare(plan, dev, results)["rows"][0]["repeats"][0][rate] == "—"


def test_synthetic_comparison(tmp_path):
    import json

    from appeals.cli import main

    args = ["experiments/configs/nested_v1.yaml", "--out", str(tmp_path)]
    assert main(["nested-plan", *args]) == 0
    plan = json.loads((tmp_path / "nested-plan.json").read_text())
    methods = ["all_cb", "tfidf_lr", "encoder_lr", "llm_zero", "llm_few", "llm_verify",
               "cascade", "hybrid", "onejev"]
    for stage, names in zip(("baselines", "llm", "routing", "onejev"),
                            (methods[:3], methods[3:6], methods[6:8], methods[8:]), strict=True):
        directory = tmp_path / stage
        directory.mkdir()
        results = []
        for fold in plan["folds"]:
            ids = fold["test"]
            procedures = {name: {"decisions": [1] * len(ids)} for name in names}
            results.append(dict(repeat=fold["repeat"], fold=fold["fold"], ids=ids, procedures=procedures))
        (directory / "outer.json").write_text(json.dumps(results))
    assert main(["nested-comparison-smoke", *args]) == 0
    report = json.loads((tmp_path / "binary-comparison.json").read_text())
    assert report["status"] == "complete"
    assert [row["method"] for row in report["rows"]] == methods
    assert len(methods) == 9
    assert len(report["pairs"]) == 36
    assert report["selection"]["leaders"] == methods
    (tmp_path / "onejev/outer.json").unlink()
    assert main(["nested-comparison-smoke", *args]) == 2
    report = json.loads((tmp_path / "binary-comparison.json").read_text())
    assert report["status"] == "incomplete"


def test_paired_groups_and_choice():
    plan, dev, results = example()
    plan["groups"] = dict(a=0, b=1, c=1, d=1)
    plan["statistics"] = {"bootstrap": {"seed": 1, "draws": 100}}
    plan["procedures"]["control"] = []
    for result in results:
        procedures = result["procedures"]
        procedures["hybrid"]["cost"] = dict(llm_calls=1)
        procedures["control"] = dict(decisions=[1] * len(result["ids"]), cost=dict(llm_calls=0))
    report = compare(plan, dev, results)
    pair, = report["pairs"]
    assert pair["difference"] == pytest.approx(.5 - 5 / 9)
    assert pair["interval"] == pytest.approx([2 / 3 - 1, 1 / 3 - 5 / 13])
    assert report["selection"]["method"] == "control"
    assert pair["sign_change"] and not pair["includes_zero"]
    assert not pair["unstable"]


@pytest.mark.parametrize("predictions,sign,zero,choice", [
    ([1, 0, 0, 0], True, True, "hybrid"),
    ([0, 0, 0, 0], False, True, "hybrid"),
    ([1, 1, 0, 0], False, False, "control"),
])
def test_instability_conditions(predictions, sign, zero, choice):
    plan, dev, results = example()
    plan["groups"] = dict(a=0, b=0, c=1, d=1) if not any(predictions) else dict(a=0, b=1, c=1, d=1)
    plan["statistics"] = {"bootstrap": {"seed": 1, "draws": 100}}
    plan["procedures"]["control"] = []
    for result in results:
        procedures = result["procedures"]
        procedures["hybrid"]["cost"] = dict(llm_calls=0)
        decisions = [predictions[dev.id.tolist().index(key)] for key in result["ids"]]
        procedures["control"] = dict(decisions=decisions, cost=dict(llm_calls=1))
    report = compare(plan, dev, results)
    pair, = report["pairs"]
    assert (pair["sign_change"], pair["includes_zero"]) == (sign, zero)
    assert pair["unstable"] == (sign and zero)
    assert report["selection"]["method"] == choice


@pytest.mark.parametrize("coverage,choice", [(1, "second"), (0, "hybrid")])
def test_exact_tie_with_partial_tokens(coverage, choice):
    plan, dev, results = example()
    plan["groups"] = dict(a=0, b=1, c=1, d=1)
    plan["statistics"] = {"bootstrap": {"seed": 1, "draws": 100}}
    plan["procedures"].update(second=[], third=[])
    for result in results:
        procedures = result["procedures"]
        decisions = procedures["hybrid"]["decisions"]
        for name, tokens in [("hybrid", 3), ("second", 1), ("third", 2)]:
            cost = dict(llm_calls=1, tokens_in=tokens, calls_with_prompt_tokens=1)
            if name == "third":
                cost["calls_with_prompt_tokens"] = coverage
            procedures[name] = dict(decisions=decisions, cost=cost)
    report = compare(plan, dev, results)
    assert report["selection"]["method"] == choice
    assert report["standalone_costs"]["third"]["tokens_in"] == (12 if coverage else None)


def test_multiple_challengers_and_equal_cost_leader():
    plan, dev, results = example()
    plan["groups"] = dict(a=0, b=1, c=1, d=1)
    plan["statistics"] = {"bootstrap": {"seed": 1, "draws": 100}}
    plan["procedures"].update(second=[], leader=[])
    for result in results:
        procedures = result["procedures"]
        procedures["hybrid"]["cost"] = dict(llm_calls=2)
        procedures["second"] = dict(decisions=procedures["hybrid"]["decisions"],
                                    cost=dict(llm_calls=1))
        procedures["leader"] = dict(decisions=[int(key == "a") for key in result["ids"]],
                                    cost=dict(llm_calls=1))
    choice = compare(plan, dev, results)["selection"]
    assert choice["candidates"] == ["hybrid", "second", "leader"]
    assert choice["method"] == "leader"
    assert choice["reason"] == "leader_on_equal_cost"
    for result in results:
        result["procedures"]["leader"]["cost"]["llm_calls"] = 3
    assert compare(plan, dev, results)["selection"]["method"] == "second"
