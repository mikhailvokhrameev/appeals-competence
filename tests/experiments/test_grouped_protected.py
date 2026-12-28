"""Isolated checks of the protected API executor and the common command."""

import json
from pathlib import Path
from types import SimpleNamespace
import sqlite3

import numpy as np
import pytest
import yaml

from appeals import cli
from appeals.config import Settings
from appeals.experiments.protocol import ProtocolError, digest
from collect_exp1_dev_votes import COMPONENTS, Job, collect, setup_database, summary
from freeze_exp1_grouped_dev import FreezeError
from run_exp1_grouped_holdout import lock_group, llm_scores
from run_exp1_llm_exploratory import SyntheticCompletions


ROOT = Path(__file__).resolve().parents[2]


def test_protected_command_requires_explicit_complete_holdout(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("APPEALS_DATA_DIR", str(tmp_path / "private"))
    cfg = yaml.safe_load((ROOT / "experiments/configs/exp1_base.yaml").read_text())
    cfg.update(split_name="exp1", protocol=str(ROOT / "experiments/configs/protocol.yaml"))
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg))
    profile = tmp_path / "api.yaml"
    profile.write_text("execution_admitted: true\n")
    for extra in ([], ["--api-profile", str(profile), "--methods", "all_cb"],
                  ["--api-profile", str(profile)]):
        with pytest.raises(SystemExit) as err:
            cli.main(["run", str(config), "--stage", "holdout", *extra])
        assert err.value.code == 2
    assert not (tmp_path / "private").exists()


def test_group_reservation_resumes_only_matching_context(tmp_path):
    settings = Settings(tmp_path, tmp_path / "cache")
    split = SimpleNamespace(fingerprint=lambda: "split", params={"data_hash": "data"})
    package = {"protocol_hash": "first"}
    reservation, _ = lock_group(settings, split, package, ["all_cb"])
    with pytest.raises(ProtocolError):
        lock_group(settings, split, package, ["all_cb"])
    reservation.finish("failed")
    with pytest.raises(FreezeError):
        lock_group(settings, split, {"protocol_hash": "changed"}, ["all_cb"])
    resumed, _ = lock_group(settings, split, package, ["all_cb"])
    assert resumed.resumed
    resumed.finish("results_written")
    with pytest.raises(ProtocolError):
        lock_group(settings, split, package, ["all_cb"])
    assert len((tmp_path / "locks/holdout_access.log").read_text().splitlines()) == 1


def test_failed_group_setup_blocks_individual_holdout(sample_df, sample_split, settings, monkeypatch):
    import json
    import run_exp1_grouped_holdout as executor
    from appeals.data.load import data_hash
    from appeals.eval import harness

    spec = {"method": "all_cb"}
    dev = harness.run_dev(spec, sample_df, sample_split, settings, n_boot=5)
    split = SimpleNamespace(fingerprint=sample_split.fingerprint, params={"data_hash": data_hash(sample_df)})
    lock_dir = settings.data_dir / "locks"
    original = executor.atomic_json

    def fail_protocol(path, content):
        if path.name == "protocol.json":
            raise RuntimeError("synthetic failure")
        return original(path, content)

    monkeypatch.setattr(executor, "atomic_json", fail_protocol)
    with pytest.raises(RuntimeError, match="synthetic failure"):
        lock_group(settings, split, {"protocol_hash": "group"}, ["all_cb"])
    reservation = next((lock_dir / "reservations").rglob("reservation.json"))
    assert json.loads(reservation.read_text())["status"] == "failed"
    assert not list(lock_dir.glob("*.lock"))
    assert not (lock_dir / "holdout_access.log").exists()
    access = reservation.with_name("access.jsonl").read_text()
    monkeypatch.setattr(harness, "_predict", lambda *a: pytest.fail("unexpected evaluation"))
    assert harness.check_holdout_lock(spec, dev, sample_df, sample_split, lock_dir)
    for force in (False, True):
        with pytest.raises(harness.HoldoutLockedError):
            harness.run_holdout(spec, dev, sample_df, sample_split, settings, lock_dir, force=force, n_boot=5)
    assert json.loads(reservation.read_text())["attempts"] == 1
    assert reservation.with_name("access.jsonl").read_text() == access
    assert not (lock_dir / "holdout_access.log").exists()


def test_incomplete_votes_block_binary_comparison_but_allow_review():
    import numpy as np
    from appeals.experiments.exp3 import ThreeWayPolicy
    from run_exp1_grouped_holdout import summarize

    policy = ThreeWayPolicy(((.2, .8),), .5, .5, "synthetic", 0.)
    result = summarize(np.array([0, 1]), np.arange(2), np.array([False, True]),
                       {"llm_zero": [None, 1.]}, {"llm_zero": {"threshold": .5}},
                       {"llm_zero": [policy]}, {}, seed=1)
    assert result["status"] == "incomplete"
    assert result["methods"] == {} and result["confirmatory_pairs"] == []
    assert result["three_outcomes"]["llm_zero"][0]["counts"] == {"review": 1, "keep": 1, "cut": 0}


def test_three_votes_budget_and_incomplete_usage(tmp_path):
    jobs = [Job(name, 0, [{"content": "synthetic"}]) for name, _, _ in COMPONENTS]
    limits = SimpleNamespace(max_input_bytes=100, max_attempts=9)
    with sqlite3.connect(tmp_path / "votes.sqlite") as db:
        setup_database(db, ("context",))
        with pytest.raises(ValueError):
            collect(db, SyntheticCompletions(), None, jobs,
                    SimpleNamespace(max_input_bytes=1, max_attempts=9))
        assert summary(db, jobs, limits)["attempts"] == 0

        class InvalidOnce(SyntheticCompletions):
            calls = 0

            def create(self, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    return SimpleNamespace(choices=[], usage=None)
                return super().create(**kwargs)

        transport = InvalidOnce()
        collect(db, transport, None, jobs, limits, record_context_rejection=True, single_attempt=True)
        collect(db, transport, None, jobs, limits, record_context_rejection=True, single_attempt=True)
        assert transport.calls == 9
        report = summary(db, jobs, limits)
        assert report["status"] == "incomplete"
        assert report["logical_llm_calls"] == report["attempts"] == 9
        assert report["incomplete_attempts"] == 1
        assert report["usage"]["total_tokens"]["reporting_attempts"] == 8
        with pytest.raises(ValueError):
            setup_database(db, ("changed",))


@pytest.mark.parametrize("interrupt_after", ["checkpoint", "votes"])
def test_protected_executor_reuses_scores_for_all_methods_and_resume(tmp_path, monkeypatch, interrupt_after):
    import pandas as pd
    import run_exp1_grouped_holdout as executor
    from appeals.experiments.exp3 import fit_three_way
    from appeals.experiments.grouped import ROUTES
    from exp1_grouped_api import APIProfile

    frame = pd.DataFrame({"id": ["a", "b", "c", "d"],
                          "text": ["ЖКХ", "банк", "ЖКХ", "банк"],
                          "label": [0, 1, 0, 1], "banks": [False, True, True, False]})
    frame.attrs["label_rule_version"] = "synthetic"
    monkeypatch.setattr(executor, "data_hash", lambda _: "data")
    monkeypatch.setattr(executor, "_load_data", lambda *_: frame)
    split = SimpleNamespace(fingerprint=lambda: "split", seed=1,
                            params={"data_hash": "data", "label_rule_version": "synthetic"},
                            holdout_ids=frame.id.tolist(), groups=dict(zip(frame.id, frame.id)))
    settings = Settings(tmp_path, tmp_path / "cache", fake_backends=True)
    names = [name for name, _, _ in COMPONENTS]
    base = {"all_cb": [1.] * 4, "tfidf_lr": [.1, .9, .1, .9], "encoder_lr": [.2, .8, .2, .8]}
    methods = {name: {"threshold": .5} for name in [*base, *names]}
    methods["all_cb"]["threshold"] = None
    for name in ROUTES:
        methods[name] = {"threshold": .5, "policy": {"low": .25, "high": .75, "second_threshold": .5}}
    # Use the same routing policy shape as the production fitter.
    from appeals.experiments.grouped import fit_route
    from dataclasses import asdict
    for name in ROUTES:
        methods[name]["policy"] = asdict(fit_route(frame.label.to_numpy(), np.array(base["encoder_lr"]),
                                                   frame.label.to_numpy(), .5))
    seal = {"config": {"data": "data", "llm_backend": "synthetic"},
            "protocol_hash": "bundle", "selection": {"methods": methods}}
    scenarios = {name: [fit_three_way(frame.label.to_numpy(),
                    np.column_stack([frame.label, frame.label]) if name in ROUTES else frame.label.to_numpy(),
                    x=.5, y_max=.5, basis="synthetic")] for name in [*names, *ROUTES]}
    comparison = {"controls": {}, "pairs": [["all_cb", "hybrid"]], "bootstrap": 10,
                  "permutations": 10, "alpha": .05}
    profile = APIProfile(100, True, {"max_logical_llm_calls": 36, "max_network_attempts": 36})
    prompts = {name: SimpleNamespace(_messages=lambda text: [{"content": text}]) for name in names}
    calls = {"base": 0, "llm": 0}

    def run_base(args, *, request=None):
        import json
        calls["base"] += 1
        return json.dumps({"data": "real", "records": 4, "fixture_hash": digest(request["texts"]),
                           "protocol_hash": "bundle", "reservation_hash": request["protocol_hash"],
                           "methods": {name: {"scores": scores, "cost": {}} for name, scores in base.items()}})

    class Transport(SyntheticCompletions):
        def create(self, **kwargs):
            calls["llm"] += 1
            return super().create(**kwargs)

    def fake_collect(db, settings, profile, jobs, **kwargs):
        collect(db, Transport(), None, jobs, profile, record_context_rejection=True, single_attempt=True)
        return summary(db, jobs, profile)

    monkeypatch.setattr(executor, "run_base", run_base)
    monkeypatch.setattr(executor, "collect_api_votes", fake_collect)
    def interrupt(*args, **kwargs):
        raise RuntimeError("simulated failure")

    atomic_json = executor.atomic_json

    def interrupt_after_checkpoint(path, content):
        atomic_json(path, content)
        if path.name == "base-scores.json":
            interrupt()

    with monkeypatch.context() as fault:
        if interrupt_after == "checkpoint":
            fault.setattr(executor, "atomic_json", interrupt_after_checkpoint)
        else:
            fault.setattr(executor, "summarize", interrupt)
        args = (None, settings, split, seal, {}, ({}, profile, comparison), prompts, scenarios, "policy")
        with pytest.raises(RuntimeError, match="simulated failure"):
            executor.execute(*args)
        assert calls == {"base": 1, "llm": 0 if interrupt_after == "checkpoint" else 36}
    executor.execute(*args)
    assert calls == {"base": 1, "llm": 36}
    directory = next((tmp_path / "locks/reservations").glob("*/*"))
    import json
    result = json.loads((directory / "metrics.json").read_text())
    assert set(result["methods"]) == set(methods)
    for name in ("cascade", "hybrid"):
        assert result["methods"][name]["score_kind"] == "decision"
        assert result["methods"][name]["metrics"]["average_precision"][0] is not None
    assert result["methods"]["encoder_lr"]["score_kind"] == "uncalibrated_score"
    assert set(result["three_outcomes"]) == set(scenarios)
    assert result["usage"]["logical_llm_calls"] == 36
    assert (directory / "votes.sqlite").is_file()
    assert (directory / "comparison/exp1-exp3-tables.md").is_file()
    diagnostics = (directory / "comparison/exp1-diagnostics.md").read_text(encoding="utf-8")
    assert "| 36 | 36 |" in diagnostics
    assert "Точность ЦБ" in diagnostics or "Precision ЦБ" in diagnostics
    assert "macro-F1" in diagnostics
    assert "двухуровневое ранжирование" in diagnostics


def test_selected_dev_dispatches_only_dependencies(tmp_path, monkeypatch):
    from appeals.experiments import grouped_execution

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("APPEALS_DATA_DIR", str(tmp_path / "private"))
    protocol = tmp_path / "protocol.yaml"
    protocol.write_text("execution_admitted: true\n")
    cfg = {"name": "exp1_base", "split_name": "exp1", "execution_admitted": True,
           "protocol": str(protocol)}
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg))
    profile = yaml.safe_load((ROOT / "experiments/configs/exp1_grouped_api.yaml").read_text())
    profile["execution_admitted"] = True
    profile["transport"]["stage_limits"] = {"max_logical_llm_calls": 100, "max_network_attempts": 100}
    path = tmp_path / "api.yaml"
    path.write_text(yaml.safe_dump(profile))
    commands = []
    monkeypatch.setattr(grouped_execution.subprocess, "run",
                        lambda command, **kwargs: commands.append(command) or SimpleNamespace(returncode=0))
    monkeypatch.setattr(cli, "_load_data", lambda *args: object())
    monkeypatch.setattr(cli, "data_hash", lambda _: "synthetic")
    monkeypatch.setattr(cli, "_split", lambda *args: None)
    assert cli.main(["run", str(config), "--stage", "dev", "--api-profile", str(path),
                     "--methods", "cascade"]) == 0
    assert len(commands) == 2
    assert commands[0][-3:] == ["--methods", "llm_verify", "llm_zero"]
    assert Path(commands[0][1]).name == "collect_exp1_dev_votes.py"
    assert Path(commands[1][1]).name == "fit_exp1_dev_policies.py"
    assert commands[1][-2:] == ["--methods", "cascade"]


def test_partial_dev_resumes_other_components_with_remaining_budget(tmp_path):
    jobs = [Job(name, 0, [{"content": "synthetic"}]) for name, _, _ in COMPONENTS]
    limits = SimpleNamespace(max_input_bytes=100, max_attempts=9)
    with sqlite3.connect(tmp_path / "votes.sqlite") as db:
        setup_database(db, ("context",))
        collect(db, SyntheticCompletions(), None, jobs, limits, single_attempt=True,
                selected_components={"llm_zero"})
        assert summary(db, jobs, limits)["attempts"] == 3
        with pytest.raises(ValueError):
            collect(db, SyntheticCompletions(), None, jobs,
                    SimpleNamespace(max_input_bytes=100, max_attempts=8), single_attempt=True)
        assert summary(db, jobs, limits)["attempts"] == 3
        collect(db, SyntheticCompletions(), None, jobs, limits, single_attempt=True)
        assert summary(db, jobs, limits)["status"] == "ok"
        assert summary(db, jobs, limits)["attempts"] == 9


def test_saved_grouped_comparison_preserves_three_separate_families():
    from itertools import combinations

    from appeals.eval.bootstrap import holm_adjust
    from appeals.experiments.exp1 import CONFIRMATORY_PAIRS
    from appeals.experiments.grouped import ROUTES, combine_scores
    from compare_exp1_grouped_pairs import compare_pairs
    from plan_exp1_grouped_holdout import CONTROLS
    from run_exp1_grouped_holdout import summarize

    labels = np.array([0, 0, 1, 1, 0, 1])
    groups = np.array([0, 0, 1, 1, 2, 3])
    banks = np.array([False, True, False, True, True, False])
    scores = {
        "all_cb": [1] * 6,
        "tfidf_lr": labels.tolist(),
        "encoder_lr": [.1, .9, .8, .2, .2, .9],
        "llm_zero": [.1, .1, .7, .8, .3, .4],
        "llm_few": [.1, .9, .7, .8, .3, .1],
        "llm_verify": [.9, .1, .7, .8, .9, .9],
    }
    methods = {name: {"threshold": .5} for name in scores}
    methods["all_cb"]["threshold"] = None
    for name in ROUTES:
        methods[name] = {"threshold": .5, "policy": {"low": .25, "high": .75, "second_threshold": .5}}
    comparison = {"methods": sorted(methods), "controls": CONTROLS, "pairs": CONFIRMATORY_PAIRS,
                  "beta": .5, "bootstrap": 20, "permutations": 16, "alpha": .05, "correction": "holm"}
    original = summarize(labels, groups, banks, scores, methods, {}, comparison, seed=42)["confirmatory_pairs"]
    decisions = {name: np.asarray(item["decisions"])
                 for name, item in combine_scores(methods, scores, len(labels)).items()}
    first = original["tfidf_lr vs all_cb"]
    assert first["fbeta_difference_ci"] == pytest.approx([4 / 9, 0, .8])
    assert first["permutation"]["exact"] and first["permutation"]["pvalue"] == .5
    assert (first["mcnemar"]["b"], first["mcnemar"]["c"], first["mcnemar"]["pvalue"]) == (3, 0, None)
    # Older saved aggregates used a row-level McNemar p-value even with repeated groups.
    legacy = {key: {**value, "mcnemar": {
        **value["mcnemar"], "pvalue": 1.0, "reason": None, "valid_group_evidence": None,
    }} for key, value in original.items()}
    output = compare_pairs(labels, groups, decisions, comparison, legacy, seed=42)
    assert output["confirmatory_pairs"] == original
    exploratory = output["exploratory_pairs"]
    assert len(exploratory) == 20
    keys = [frozenset(CONTROLS.get(name, name) for name in key.split(" vs "))
            for key in [*original, *exploratory]]
    assert len(keys) == len(set(keys)) == 28
    assert set(keys) == {frozenset(pair) for pair in combinations(decisions, 2)}
    assert output["effect_direction"] == "F_beta(first) - F_beta(second)"
    effect = exploratory["hybrid vs tfidf_lr"]
    assert effect["fbeta_difference_ci"][0] < 0
    assert effect["n_boot_valid"] == 20
    assert effect["permutation"]["draws"] == 16
    assert effect["mcnemar"]["c"] > 0
    assert all(value["mcnemar"]["pvalue"] is None and value["mcnemar"]["reason"] == "repeated_groups"
               for value in [*original.values(), *exploratory.values()])
    correction = holm_adjust({key: value["permutation"]["pvalue"]
                              for key, value in exploratory.items()}, .05)
    assert {key: value["holm"] for key, value in exploratory.items()} == correction

    extended = compare_pairs(labels, groups, {**decisions, "onejev": labels}, comparison,
                             legacy, seed=42)
    assert extended["confirmatory_pairs"] == original
    assert extended["exploratory_pairs"] == exploratory
    additional = extended["additional_exploratory_pairs"]
    assert set(additional) == {f"onejev vs {name}" for name in decisions}
    assert {key: pair["holm"] for key, pair in additional.items()} == holm_adjust(
        {key: pair["permutation"]["pvalue"] for key, pair in additional.items()}, .05)
    assert additional["onejev vs tfidf_lr"]["fbeta_difference_ci"] == [0, 0, 0]
    assert all(pair["mcnemar"]["pvalue"] is None for pair in additional.values())

    with pytest.raises(FreezeError, match="решения OneJev"):
        compare_pairs(labels, groups, {**decisions, "onejev": labels[:-1]}, comparison, legacy, seed=42)
    with pytest.raises(FreezeError, match="состав восьми исходных сравнений"):
        compare_pairs(labels, groups, decisions, comparison, {}, seed=42)


@pytest.mark.parametrize("checkpoint_exists", [False, True])
def test_saved_comparison_requires_base_checkpoint_for_current_executor(tmp_path, checkpoint_exists):
    import pandas as pd

    from compare_exp1_grouped_pairs import BASE_METHODS, SCORE_METHODS, verify_decisions

    split = SimpleNamespace(holdout_ids=["synthetic"])
    frame = pd.DataFrame({"text": ["Синтетическое обращение"]})
    seal = {"protocol_hash": "bundle"}
    state = {"protocol_hash": "run", "base_request": {
        "bundle": "bundle", "rows": 1, "texts_sha256": digest(frame["text"].tolist()),
    }}
    scores = {name: [1.] for name in SCORE_METHODS}
    if checkpoint_exists:
        methods = {name: {"scores": scores[name]} for name in BASE_METHODS}
        (tmp_path / "base-scores.json").write_text(json.dumps({
            "binding": state["base_request"], "protocol_hash": "run",
            "methods": methods, "methods_hash": digest(methods),
        }))
    with pytest.raises(FreezeError, match="base-scores.json|контрольн"):
        verify_decisions(tmp_path, state, seal, split, frame, scores, {}, legacy_archive=False)


@pytest.mark.parametrize("relative", [False, True])
def test_protected_holdout_passes_selected_protocol_to_executor(tmp_path, monkeypatch, relative):
    from appeals.experiments import grouped_execution

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("APPEALS_DATA_DIR", str(tmp_path / "private"))
    protocol = tmp_path / "selected.yaml"
    protocol.write_text("execution_admitted: true\n")
    selected = "experiments/configs/protocol.yaml" if relative else str(protocol)
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"name": "exp1_base", "split_name": "exp1", "protocol": selected}))
    profile = yaml.safe_load((ROOT / "experiments/configs/exp1_grouped_api.yaml").read_text())
    profile["execution_admitted"] = True
    profile["transport"]["stage_limits"] = {"max_logical_llm_calls": 100, "max_network_attempts": 100}
    profile_path = tmp_path / "api.yaml"
    profile_path.write_text(yaml.safe_dump(profile))
    commands = []
    monkeypatch.setattr(grouped_execution.subprocess, "run",
                        lambda command, **kwargs: commands.append(command) or SimpleNamespace(returncode=0))
    assert cli.main(["run", str(config), "--stage", "holdout", "--api-profile", str(profile_path),
                     "--base-python", "/tmp/python", "--base-source", "/tmp/source"]) == 0
    command = commands[0]
    assert command[command.index("--protocol") + 1] == str((ROOT / selected).resolve())


@pytest.mark.parametrize("change", ["pair", "direction", "statistics", "roster", "confidence"])
def test_protected_cli_rejects_changes_to_frozen_comparison_before_data(change, tmp_path, monkeypatch, capsys):
    import copy
    import sys
    import run_exp1_grouped_holdout as executor
    from appeals.experiments import grouped_execution
    from appeals.experiments.grouped import ROUTES

    protocol = yaml.safe_load((ROOT / "experiments/configs/protocol.yaml").read_text())
    methods = {name: {} for name in ("all_cb", "tfidf_lr", "encoder_lr", "llm_zero", "llm_few", "llm_verify")}
    methods.update({name: {"components": stages} for name, stages in ROUTES.items()})
    stats = copy.deepcopy(protocol["statistics"])
    contract = {"methods": sorted(methods), "routes": copy.deepcopy(ROUTES),
                "statistics": stats, "controls": copy.deepcopy(protocol["comparison_controls"])}
    seal = {"config": {"experiment": "exp1", "stage": "grouped_dev_freeze", "split": "split",
                       "data": "data", "beta": .5, "specs": {name: {} for name in methods if name not in ROUTES},
                       "comparison": contract, "max_input_bytes": 100}, "selection": {"methods": methods}}
    split = SimpleNamespace(fingerprint=lambda: "split", params={"data_hash": "data"}, holdout_ids=["synthetic"])
    if change == "pair":
        protocol["statistics"]["confirmatory_pairs"].pop()
    elif change == "direction":
        protocol["statistics"]["confirmatory_pairs"][0].reverse()
    elif change == "statistics":
        protocol["statistics"]["bootstrap"]["n_resamples"] += 1
    elif change == "confidence":
        protocol["statistics"]["confidence_level"] = stats["confidence_level"] = 0.90
    else:
        seal["config"]["comparison"]["methods"].pop()
    protocol_path = tmp_path / "selected.yaml"
    protocol_path.write_text(yaml.safe_dump(protocol))
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({
        "name": "exp1_base", "split_name": "exp1", "protocol": str(protocol_path),
    }))
    profile = yaml.safe_load((ROOT / "experiments/configs/exp1_grouped_api.yaml").read_text())
    profile["execution_admitted"] = True
    profile["transport"]["stage_limits"] = {"max_logical_llm_calls": 100, "max_network_attempts": 100}
    profile_path = tmp_path / "api.yaml"
    profile_path.write_text(yaml.safe_dump(profile))
    seal["config"]["max_input_bytes"] = profile["input"]["max_input_bytes"]
    monkeypatch.setenv("APPEALS_DATA_DIR", str(tmp_path / "private"))
    monkeypatch.setattr(executor, "private_bundle", lambda _: (tmp_path, split))
    monkeypatch.setattr(executor, "checked_seal", lambda _: seal)
    accessed = []

    def data_access(*args):
        accessed.append(True)
        pytest.fail("protected holdout must stop before accessing the data")

    def launch(command, **kwargs):
        monkeypatch.setattr(sys, "argv", command[1:])
        return SimpleNamespace(returncode=executor.main())

    monkeypatch.setattr(executor, "_load_data", data_access)
    monkeypatch.setattr(grouped_execution.subprocess, "run", launch)
    with pytest.raises(SystemExit) as error:
        cli.main(["run", str(config), "--stage", "holdout", "--api-profile", str(profile_path),
                  "--base-python", "/tmp/python", "--base-source", "/tmp/source"])
    assert error.value.code == 2
    assert "сравнен" in capsys.readouterr().err
    assert not accessed
    assert not (tmp_path / "private" / "locks").exists()


def test_uncertain_base_request_never_runs_twice(tmp_path, monkeypatch):
    import json
    import run_exp1_grouped_holdout as executor

    settings = Settings(tmp_path, tmp_path / "cache")
    split = SimpleNamespace(fingerprint=lambda: "split", params={"data_hash": "data"})
    calls = []

    def interrupted(*args, **kwargs):
        calls.append(1)
        raise RuntimeError("synthetic interruption")

    monkeypatch.setattr(executor, "run_base", interrupted)
    reservation, _ = lock_group(settings, split, {"protocol_hash": "run"}, ["all_cb"])
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        executor.base_scores(None, reservation, "bundle", ["synthetic"])
    reservation.finish("failed")
    resumed, _ = lock_group(settings, split, {"protocol_hash": "run"}, ["all_cb"])
    with pytest.raises(FreezeError, match="неопредел"):
        executor.base_scores(None, resumed, "bundle", ["synthetic"])
    resumed.finish("failed")
    assert len(calls) == 1
    assert json.loads((resumed.directory / "reservation.json").read_text())["status"] == "failed"
    assert len((tmp_path / "locks/holdout_access.log").read_text().splitlines()) == 1


@pytest.mark.parametrize("damage", ["checkpoint", "binding", "missing_hash"])
def test_base_checkpoint_rejects_incompatible_reservation(tmp_path, monkeypatch, damage):
    import json
    import run_exp1_grouped_holdout as executor

    settings = Settings(tmp_path, tmp_path / "cache")
    split = SimpleNamespace(fingerprint=lambda: "split", params={"data_hash": "data"})
    calls = []

    def run_base(args, *, request):
        calls.append(1)
        return json.dumps({"data": "real", "records": 1, "fixture_hash": digest(request["texts"]),
                           "protocol_hash": "bundle", "reservation_hash": request["protocol_hash"],
                           "methods": {name: {"scores": [1.], "cost": {}} for name in executor.BASE_METHODS}})

    monkeypatch.setattr(executor, "run_base", run_base)
    reservation, _ = lock_group(settings, split, {"protocol_hash": "run"}, ["all_cb"])
    executor.base_scores(None, reservation, "bundle", ["synthetic"])
    if damage == "checkpoint":
        path = reservation.directory / "base-scores.json"
        saved = json.loads(path.read_text())
        saved["methods"][executor.BASE_METHODS[0]]["scores"] = [0.]
        saved["methods_hash"] = digest(saved["methods"])
        path.write_text(json.dumps(saved))
    elif damage == "binding":
        reservation.state["base_request"]["rows"] = 2
    else:
        del reservation.state["base_checkpoint_hash"]
    reservation.finish("failed")
    resumed, _ = lock_group(settings, split, {"protocol_hash": "run"}, ["all_cb"])
    with pytest.raises(FreezeError, match="контрольная точка"):
        executor.base_scores(None, resumed, "bundle", ["synthetic"])
    resumed.finish("failed")
    assert len(calls) == 1
