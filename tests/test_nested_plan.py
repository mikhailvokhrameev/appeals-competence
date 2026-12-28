import json
from pathlib import Path

from appeals.cli import main


def test_nested_plan(tmp_path):
    profile = Path("experiments/configs/nested_v1.yaml")
    args = ["nested-plan", str(profile), "--out", str(tmp_path)]
    assert main(args) == 0
    path = tmp_path / "nested-plan.json"
    original = path.read_bytes()
    plan = json.loads(original)
    assert len(plan["procedures"]) == 9
    assert len(plan["folds"]) == 15
    for name in ("original", "revised"):
        random = plan["few_shot_candidates"][f"{name}_random"]
        nearest = plan["few_shot_candidates"][f"{name}_nearest"]
        assert random["k_shot"] == nearest["k_shot"] == 4
        assert random["seed"] == nearest["seed"] == 20261023
        assert random["prompt_sha"] == nearest["prompt_sha"]
        assert random["example_selection"] == "random"
        assert nearest["example_selection"] == "nearest"
    groups = plan["groups"]
    for repeat in range(3):
        folds = [f for f in plan["folds"] if f["repeat"] == repeat]
        assert sorted(i for f in folds for i in f["test"]) == sorted(groups)
        for fold in folds:
            test = set(fold["test"])
            assert len(fold["inner"]) == 5
            assert sorted(i for part in fold["inner"] for i in part) == sorted(set(groups) - test)
            for part in [fold["test"], *fold["inner"]]:
                assert {groups[i] for i in part}.isdisjoint(groups[i] for i in set(groups) - set(part))
    assert main([*args, "--data", "real"]) != 0
    assert path.read_bytes() == original
    assert main(args) == 0
    assert path.read_bytes() == original
    path.write_text("{}")
    assert main(args) != 0
    assert path.read_text() == "{}"


def test_changed_data_rejected(tmp_path, monkeypatch):
    from appeals.experiments import nested_plan

    args = ["nested-plan", "experiments/configs/nested_v1.yaml", "--out", str(tmp_path)]
    assert main(args) == 0
    path = tmp_path / "nested-plan.json"
    original = path.read_bytes()
    load = nested_plan.load_labeled

    def changed(*args):
        frame = load(*args)
        frame.loc[frame.index[0], "text"] += " "
        return frame

    monkeypatch.setattr(nested_plan, "load_labeled", changed)
    assert main(args) != 0
    assert path.read_bytes() == original
