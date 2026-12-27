import json
import shutil
import sys
from pathlib import Path

import pytest
import yaml

from appeals import cli
from appeals.models.embeddings import Embedder
from scripts import prepare_base_dev, prepare_exp1_reduced_plan

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("generator", ["base", "reduced"])
def test_generated_bundle_runs_plan_after_move(generator, tmp_path, monkeypatch, capsys):
    original = tmp_path / "original"
    moved = tmp_path / "moved"
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("APPEALS_DATA_DIR", str(tmp_path / "data"))
    if generator == "base":
        monkeypatch.setattr(Embedder, "artifact_fingerprint", lambda self: "synthetic-fingerprint")
        monkeypatch.setattr(sys, "argv", ["prepare_base_dev", str(original)])
        prepare_base_dev.main()
        name = "exp1_base.yaml"
    else:
        monkeypatch.setattr(sys, "argv", ["prepare_exp1_reduced_plan", "experiments/configs/exp1.yaml", str(original)])
        prepare_exp1_reduced_plan.main()
        name = "exp1.yaml"
    shutil.move(original, moved)
    capsys.readouterr()
    assert cli.main(["run", str(moved / name), "--stage", "plan", "--data", "synthetic", "--fake"]) == 0
    assert json.loads(capsys.readouterr().out)["dev_records"] == 60


def test_compare_reads_protocol_from_moved_bundle(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(ROOT)
    original = tmp_path / "original"
    monkeypatch.setattr(sys, "argv", ["prepare_exp1_reduced_plan", "experiments/configs/exp1.yaml", str(original)])
    prepare_exp1_reduced_plan.main()
    moved = tmp_path / "moved"
    shutil.move(original, moved)

    def stop_after_protocol(*args):
        raise cli.ConfigError("protocol loaded")

    monkeypatch.setattr(cli, "_load_data", stop_after_protocol)
    with pytest.raises(SystemExit):
        cli.main(["compare", str(moved / "exp1.yaml"), "--data", "synthetic"])
    assert "protocol loaded" in capsys.readouterr().err


@pytest.mark.parametrize("reference", ["absolute", "project"])
def test_legacy_protocol_paths_still_work(reference, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(ROOT)
    config = yaml.safe_load((ROOT / "experiments/configs/exp1.yaml").read_text())
    protocol = ROOT / "experiments/configs/protocol.yaml"
    config["protocol"] = str(protocol) if reference == "absolute" else "experiments/configs/protocol.yaml"
    path = tmp_path / "exp1.yaml"
    path.write_text(yaml.safe_dump(config))
    (tmp_path / "protocol.yaml").write_text("protocol_version: wrong\n")
    assert cli.main(["run", str(path), "--stage", "plan", "--data", "synthetic", "--fake"]) == 0
    assert json.loads(capsys.readouterr().out)["dev_records"] == 60


def test_reduced_generator_accepts_moved_bundle(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    original = tmp_path / "original"
    monkeypatch.setattr(sys, "argv", ["prepare_exp1_reduced_plan", "experiments/configs/exp1.yaml", str(original)])
    prepare_exp1_reduced_plan.main()
    moved = tmp_path / "moved"
    shutil.move(original, moved)
    monkeypatch.setattr(sys, "argv", ["prepare_exp1_reduced_plan", str(moved / "exp1.yaml"), str(tmp_path / "reduced")])
    prepare_exp1_reduced_plan.main()
    assert (tmp_path / "reduced/protocol.yaml").is_file()
