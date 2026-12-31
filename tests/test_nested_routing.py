import json

import numpy as np

from appeals.cli import REPO_ROOT, main
from appeals.experiments.nested_routing import evaluate_pair, select_pair


def test_joint_choice_and_routed_failure():
    labels = np.array([0, 0, 1, 1])
    first = [0, .5, .5, 1]
    # The perfect verifier needs four calls. The weaker verifier needs only two.
    chosen = select_pair(labels, {
        "perfect": ([0, 1, 0, 1], labels),
        "partial": (first, [1, 0, 1, 0]),
    })
    assert [trial["second_calls"] for trial in chosen["trials"]] == [4, 2]
    assert chosen["variant"] == "partial"
    assert chosen["fbeta"] == 1
    assert chosen["policy"] == {"low": .5, "high": 1, "second_threshold": 1}
    result = evaluate_pair(chosen, labels, first, [1, 1, 1, 0])
    assert result["routed"] == [False, True, True, False]
    assert result["decisions"] == [0, 1, 1, 1]
    assert result["corrected"] == result["spoiled"] == 1
    assert result["second_calls"] == 2
    assert result["call_share"] == .5
    failed = evaluate_pair(chosen, labels, first, [np.nan, 0, np.nan, 0])
    assert failed["decisions"] == [0, 0, None, 1]
    assert failed["metrics"] is None
    assert failed["status"] == "incomplete"
    assert failed["second"]["metrics"] is None
    assert failed["second_calls"] == 2

    missing = select_pair(labels, {"invalid": (first, [0, 0, np.nan, 1])})
    assert missing["variant"] is None


def test_nested_routes(tmp_path):
    config = REPO_ROOT / "experiments/configs/nested_v1.yaml"
    assert main(["nested-routing-smoke", str(config), "--out", str(tmp_path)]) == 0
    selections = json.loads((tmp_path / "routing/selections.json").read_text())
    outer = json.loads((tmp_path / "routing/outer.json").read_text())
    assert len(outer) == len(selections) == 15
    for selection, result in zip(selections, outer, strict=True):
        for method in ("cascade", "hybrid"):
            chosen = selection["procedures"][method]
            assert len(chosen["trials"]) == 4
            assert [trial["variant"] for trial in chosen["trials"]] == (
                ["original_original", "original_revised", "revised_original", "revised_revised"]
                if method == "cascade" else
                ["original_random", "original_nearest", "revised_random", "revised_nearest"]
            )
            if method == "hybrid":
                assert len(chosen["encoder_trials"]) == 10
                assert all(trial["first"]["spec"] == chosen["first"]["spec"] for trial in chosen["trials"])
            scored = result["procedures"][method]
            assert scored["second_calls"] == sum(scored["routed"])
            assert len(scored["three_outcomes"]) == 2
            for case, frozen in zip(scored["three_outcomes"], chosen["three_outcomes"], strict=True):
                assert case["policy"] == frozen["policy"]
                if case["status"] == "fitted":
                    assert sum(case["counts"].values()) == len(result["ids"])
                    low, high = map(float, frozen["policy"]["boundaries"][0])
                    assert case["second_calls"] == sum(low <= value < high for value in scored["first"]["scores"])
            for stage in ("first", "second"):
                assert len(scored[stage]["scores"]) == len(result["ids"])
                assert scored[stage]["metrics"] is not None
