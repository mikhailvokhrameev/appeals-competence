"""Каждый конфиг из experiments/configs проходит этап dev на синтетике с подделками (дымовой прогон)."""
from pathlib import Path

import pytest

from appeals import cli

CONFIGS = sorted((Path(__file__).resolve().parents[1] / "experiments" / "configs").glob("*.yaml"))
# Словарь, протокол и профили отдельных скриптов не передаются в CLI run.
# Исследовательские конфиги проверяются отдельными тестами.
NOT_EXPERIMENTS = {
    "keywords_lexicon.yaml",
    "protocol.yaml",
    "exp1.yaml",
    "exp1_base.yaml",
    "exp1_llm.yaml",
    "exp1_grouped_api.yaml",
    "exp1_grouped_three_outcomes.yaml",
    "exp2.yaml",
    "exp2_reduced.yaml",
}


@pytest.fixture(autouse=True)
def _hermetic(tmp_path, monkeypatch):
    """.env разработчика не читается (cwd — пустой каталог); данные Банка недоступны."""
    monkeypatch.delenv("APPEALS_DATA_DIR", raising=False)
    monkeypatch.delenv("APPEALS_CACHE_DIR", raising=False)
    monkeypatch.delenv("APPEALS_FAKE_BACKENDS", raising=False)
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize("cfg", [c for c in CONFIGS if c.name not in NOT_EXPERIMENTS], ids=lambda c: c.name)
def test_config_smoke(cfg, tmp_path):
    out = tmp_path / "out"
    rc = cli.main(["run", str(cfg), "--stage", "dev", "--data", "synthetic", "--fake", "--out", str(out)])
    assert rc == 0
    assert list((out / cfg.stem).glob("*/dev/metrics.json"))


def test_exp1_base_is_listed():
    assert "exp1_base.yaml" in {c.name for c in CONFIGS}


def test_exp1_protocol_is_shared_and_unadmitted():
    import yaml
    configs = {p.name: yaml.safe_load(p.read_text()) for p in CONFIGS}
    protocol = configs["protocol.yaml"]
    for name in ["exp1.yaml", "exp1_base.yaml", "exp1_llm.yaml"]:
        config = configs[name]
        assert config["protocol_version"] == protocol["protocol_version"]
        assert config["selection_space"] == "protocol.methods"
        assert config["execution_admitted"] is False


def test_agreed_design_and_confirmatory_family():
    from hashlib import sha256

    import yaml
    from appeals.models.llm import client
    from appeals.eval.selection import declared_candidates

    files = {p.stem: yaml.safe_load(p.read_text()) for p in CONFIGS}
    protocol = files["protocol"]
    assert protocol["status"] == "design_agreed_execution_pending"
    parser_digest = sha256(Path(client.__file__).read_bytes()).hexdigest()
    for name in ("llm_zero", "llm_verify", "llm_few"):
        assert protocol["methods"][name]["fixed_proposal"]["parser_version"] == parser_digest
    cv = protocol["cv_proposal"]
    assert (cv["outer_folds"], cv["outer_repeats"], cv["inner_folds"], cv["inner_repeats"]) == (5, 3, 5, 1)
    assert protocol["execution_admitted"] is False and protocol["stage_limits"] == {}
    for name in ("exp1", "exp1_base", "exp1_llm"):
        assert (files[name]["split"]["n_folds"], files[name]["split"]["n_repeats"]) == (5, 1)
        assert "keywords" not in {spec["method"] for spec in files[name]["methods"]}
    for name in ("tfidf_lr", "encoder_lr"):
        grid = declared_candidates(name, protocol)
        assert len(grid) == 10
        assert {(s["C"], s["class_weight"]) for s in grid} == {
            (c, w) for c in (.01, .1, 1, 10, 100) for w in (None, "balanced")
        }
    assert [s["k_shot"] for s in declared_candidates("llm_few", protocol)] == [2, 4, 8]
    cascade, = declared_candidates("cascade", protocol)
    for stage in ("first_stage_spec", "second_stage_spec"):
        s = cascade[stage]
        assert (s["scoring"], s["n_runs"], s["temperature"], s["max_tokens"]) == ("votes", 3, .7, 64)
    names = {s["method"] for s in files["exp1"]["methods"]}
    controls = protocol["comparison_controls"]
    for control in controls.values():
        assert control["source"] in names
        source, = declared_candidates(control["source"], protocol)
        stage = cascade[control["component"]]
        for field in ("prompt", "scoring", "n_runs", "temperature", "max_tokens"):
            assert source[field] == stage[field]
    pairs = set(map(tuple, protocol["statistics"]["confirmatory_pairs"]))
    assert pairs == {("tfidf_lr", "all_cb"), ("encoder_lr", "all_cb"), ("encoder_lr", "tfidf_lr"),
                     ("llm_few", "llm_zero"), ("cascade", "cascade_first_stage"),
                     ("cascade", "cascade_verify_all"), ("hybrid", "encoder_lr"), ("hybrid", "llm_few")}
    assert all(a in names and b in names | controls.keys() for a, b in pairs)
