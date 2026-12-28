import json

import pytest

from appeals.cli import main
from appeals.experiments.nested_onejev import paired_scores


@pytest.mark.parametrize("last, delta", [([.2, .8], 0), ([.3, .7], .1)])
def test_paired_scores_compare_semantic_cb(last, delta):
    ids = ["synthetic-a", "synthetic-b"]
    first = list(zip(ids, [.2, .8]))
    second = list(zip(ids, last))
    assert paired_scores(ids, first, second)["mean_absolute_delta"] == pytest.approx(delta)


@pytest.mark.parametrize("bad", [[("a", .2)], [("b", .8), ("a", .2)],
                                 [("a", float("nan")), ("b", .8)]])
def test_paired_scores_reject_corrupt_results(bad):
    with pytest.raises(ValueError):
        paired_scores(["a", "b"], [("a", .2), ("b", .8)], bad)


@pytest.mark.parametrize("average", [False, True])
def test_nested_onejev_smoke(tmp_path, average):
    args = ["nested-onejev-smoke", "experiments/configs/nested_v1.yaml", "--out", str(tmp_path)]
    if average:
        args.append("--include-average")
    assert main(args) == 0
    report = json.loads((tmp_path / "onejev" / "onejev-nested.json").read_text())
    assert len(report["folds"]) == 15
    assert len(report["repeats"]) == 3
    assert report["mean_repeat_fbeta"] == pytest.approx(sum(row["fbeta"] for row in report["repeats"]) / 3)
    plan = json.loads((tmp_path / "nested-plan.json").read_text())
    assert report["synthetic_requests"] == plan["onejev_unique_stub_requests"] == 4 * len(plan["groups"])
    assert len(report["candidates"]) == (6 if average else 4)
    for candidate in report["candidates"]:
        assert candidate["calls_per_appeal"] == len(candidate["orders"])
    for fold in report["folds"]:
        assert set(fold["sensitivity"]) == {"original-v1", "revised-v1"}
        assert all(row["mean_absolute_delta"] == 0 for row in fold["sensitivity"].values())


@pytest.mark.parametrize("biased, expected", [(False, 0), (True, .4)])
def test_nested_onejev_compares_wire_permutations(tmp_path, monkeypatch, biased, expected):
    from appeals.models import onejev

    class Stub:
        status = 200

        def __init__(self, host, port, timeout):
            assert host == "127.0.0.1"

        def request(self, method, path, body, headers):
            choice = json.loads(body)["questions"]["competence"]
            first, second = choice["criteria"]
            first_score = .7 if biased or first == "cb" else .3
            # Deliberately return the mapping in the reverse key order.
            self.probabilities = {second: 1 - first_score, first: first_score}

        def getresponse(self):
            return self

        def read(self, limit):
            return json.dumps({"answers": {"competence": {"probabilities": self.probabilities}}}).encode()

        def close(self):
            pass

    monkeypatch.setattr(onejev, "_SyntheticConnection", Stub)
    args = ["nested-onejev-smoke", "experiments/configs/nested_v1.yaml", "--out", str(tmp_path), "--include-average"]
    assert main(args) == 0
    report = json.loads((tmp_path / "onejev" / "onejev-nested.json").read_text())
    for fold in report["folds"]:
        for diagnostic in fold["sensitivity"].values():
            assert diagnostic["mean_absolute_delta"] == pytest.approx(expected)
            assert diagnostic["mean_delta_cb_last_minus_first"] == pytest.approx(-expected)
        averages = [row for row in fold["candidates"] if row["calls_per_appeal"] == 2]
        assert [row["threshold"] for row in averages] == pytest.approx([.5 if biased else .7] * 2)


@pytest.mark.parametrize("probabilities", [{"cb": .7}, {"cb": .7, "other": .4}])
def test_nested_onejev_rejects_bad_wire_result_before_table(tmp_path, monkeypatch, probabilities):
    from appeals.models import onejev

    def read(self, limit):
        return json.dumps({"answers": {"competence": {"probabilities": probabilities}}}).encode()

    monkeypatch.setattr(onejev._SyntheticResponse, "read", read)
    assert main(["nested-onejev-smoke", "experiments/configs/nested_v1.yaml", "--out", str(tmp_path)]) == 2
    assert not (tmp_path / "onejev").exists()
