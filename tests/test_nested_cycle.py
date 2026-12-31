import csv
import json

import pytest

from appeals.cli import main
from appeals.models.embeddings import FakeEmbedder
from appeals.models.llm.client import FakeLLM, LLMClient


CONFIG = "experiments/configs/nested_v1.yaml"
STAGES = ("baselines", "llm", "routing", "onejev")


@pytest.fixture(scope="module")
def cycle(tmp_path_factory):
    out = tmp_path_factory.mktemp("nested-cycle")
    assert main(["nested-cycle-smoke", CONFIG, "--out", str(out)]) == 0
    return out


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_nested_cycle(cycle, tmp_path, monkeypatch):
    plan = load(cycle / "nested-plan.json")
    aggregate = cycle / "binary-comparison.json"
    report = load(aggregate)
    groups = plan["groups"]
    folds = {(f["repeat"], f["fold"]): f["test"] for f in plan["folds"]}
    assert len(folds) == 15
    for repeat in range(3):
        covered = [key for (r, _), ids in folds.items() if r == repeat for key in ids]
        assert sorted(covered) == sorted(groups)
    for fold in plan["folds"]:
        outer = set(fold["test"])
        train = set(groups) - outer
        assert {groups[k] for k in outer}.isdisjoint(groups[k] for k in train)
        assert sorted(k for part in fold["inner"] for k in part) == sorted(train)
        for part in fold["inner"]:
            assert {groups[k] for k in part}.isdisjoint(groups[k] for k in train - set(part))

    methods = set(plan["procedure_order"])
    fold_methods = {key: set() for key in folds}
    for stage in STAGES:
        rows = load(cycle / stage / "outer.json")
        assert {(r["repeat"], r["fold"]) for r in rows} == folds.keys()
        for row in rows:
            assert row["ids"] == folds[row["repeat"], row["fold"]]
            observed = fold_methods[row["repeat"], row["fold"]]
            assert observed.isdisjoint(row["procedures"])
            observed.update(row["procedures"])
            for outcome in row["procedures"].values():
                assert len(outcome["decisions"]) == len(row["ids"])
                assert set(outcome["decisions"]) <= {0, 1}
    assert all(observed == methods for observed in fold_methods.values())
    assert len(methods) == len(report["rows"]) == 9
    assert {row["method"] for row in report["rows"]} == methods
    for row in report["rows"]:
        repeats = row["repeats"]
        assert len(repeats) == 3
        assert all(not (r["missing"] or r["duplicates"] or r["refusals"] or r["vote_failures"])
                   for r in repeats)
        assert row["mean_repeat_fbeta"] == pytest.approx(sum(r["fbeta"] for r in repeats) / 3)
    assert len({(p["left"], p["right"]) for p in report["pairs"]}) == 36
    costs = report["standalone_costs"]
    assert costs["all_cb"] == {"llm_calls": 0, "tokens_in": 0}
    assert costs["llm_zero"]["llm_calls"] == 3 * len(groups) * 3
    assert costs["llm_zero"]["tokens_in"] > 0
    assert len(report["three_outcomes"]) == 2
    for scenario in report["three_outcomes"]:
        assert scenario["procedures"].keys() == methods
        assert all(p["complete"] and len(p["folds"]) == 15 for p in scenario["procedures"].values())

    def unavailable(*args, **kwargs):
        pytest.fail("rendering attempted to call a model")

    monkeypatch.setattr(FakeLLM, "complete", unavailable)
    monkeypatch.setattr(LLMClient, "complete", unavailable)
    monkeypatch.setattr(FakeEmbedder, "encode", unavailable)
    standalone = tmp_path / "aggregate.json"
    standalone.write_bytes(aggregate.read_bytes())
    rendered = tmp_path / "tables"
    assert main(["nested-render", str(standalone), "--out", str(rendered)]) == 0
    for name in ("binary.csv", "pairs.csv", "three-outcomes.csv"):
        content = (rendered / name).read_bytes()
        assert content == (cycle / "tables" / name).read_bytes()
        assert all(key not in content.decode() for key in ('"ids"', '"text"', '"groups"', '"scores"'))
    with (rendered / "binary.csv").open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    assert len(records) == 9
    for record, row in zip(records, report["rows"], strict=True):
        assert record["method"] == row["method"]
        assert float(record["mean_repeat_fbeta"]) == row["mean_repeat_fbeta"]
        assert [float(record[f"fbeta_{i}"]) for i in range(1, 4)] == [r["fbeta"] for r in row["repeats"]]
    with (rendered / "pairs.csv").open(newline="", encoding="utf-8") as stream:
        assert len(list(csv.DictReader(stream))) == 36
    with (rendered / "three-outcomes.csv").open(newline="", encoding="utf-8") as stream:
        assert len(list(csv.DictReader(stream))) == 2 * 9 * 15


def test_failed_votes_are_sent_to_operator(tmp_path, monkeypatch):
    original = FakeLLM.complete

    def refuse(self, *args, **kwargs):
        self.fail_every = 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(FakeLLM, "complete", refuse)
    out = tmp_path / "refusal"
    assert main(["nested-cycle-smoke", CONFIG, "--out", str(out)]) == 2
    report = load(out / "binary-comparison.json")
    assert report["status"] == "incomplete"
    assert report["pairs"] == [] and report["selection"] is None
    zero = next(row for row in report["rows"] if row["method"] == "llm_zero")
    assert all(r["refusals"] > 0 and r["fbeta"] is None for r in zero["repeats"])
    selections = load(out / "llm" / "selections.json")
    assert all(any(trial["vote_failures"] for trial in fold["procedures"]["llm_zero"]["trials"])
               for fold in selections)
    for scenario in report["three_outcomes"]:
        for fold in scenario["procedures"]["llm_zero"]["folds"]:
            assert fold["status"] == "no_selected_variant"
            assert fold["counts"] == {"keep": 0, "cut": 0, "review": fold["n"]}
    with (out / "tables" / "three-outcomes.csv").open(newline="", encoding="utf-8") as stream:
        failed = [row for row in csv.DictReader(stream) if row["method"] == "llm_zero"]
    assert len(failed) == 2 * 15
    assert all(row["review"] == row["n"] for row in failed)


@pytest.mark.parametrize("aggregate", [None, {"kind": "synthetic_nested_comparison", "rows": [],
                                            "pairs": [{"interval": [0]}]}])
def test_render_rejects_malformed_aggregate(tmp_path, aggregate):
    source = tmp_path / "aggregate.json"
    source.write_text(json.dumps(aggregate), encoding="utf-8")
    out = tmp_path / "tables"
    assert main(["nested-render", str(source), "--out", str(out)]) == 2
    assert not out.exists()


def test_cycle_keeps_existing_result_directory(tmp_path):
    archive = tmp_path / "existing"
    archive.mkdir()
    existing = archive / "binary.csv"
    existing.write_text("existing\n", encoding="utf-8")
    assert main(["nested-cycle-smoke", CONFIG, "--out", str(archive)]) == 2
    source = tmp_path / "aggregate.json"
    source.write_text(json.dumps({"kind": "synthetic_nested_comparison"}), encoding="utf-8")
    assert main(["nested-render", str(source), "--out", str(archive)]) == 2
    assert list(archive.iterdir()) == [existing]
    assert existing.read_text(encoding="utf-8") == "existing\n"
