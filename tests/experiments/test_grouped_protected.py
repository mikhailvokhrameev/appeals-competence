"""Isolated checks of the protected API executor and the common command."""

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


def test_protected_executor_reuses_scores_for_all_methods_and_resume(tmp_path, monkeypatch):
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
    summarize_real = executor.summarize
    monkeypatch.setattr(executor, "summarize", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("simulated failure")))
    args = (None, settings, split, seal, {}, ({}, profile, comparison), prompts, scenarios, "policy")
    with pytest.raises(RuntimeError):
        executor.execute(*args)
    assert calls == {"base": 1, "llm": 36}
    monkeypatch.setattr(executor, "summarize", summarize_real)
    executor.execute(*args)
    assert calls == {"base": 1, "llm": 36}
    directory = next((tmp_path / "locks/reservations").glob("*/*"))
    import json
    result = json.loads((directory / "metrics.json").read_text())
    assert set(result["methods"]) == set(methods)
    assert set(result["three_outcomes"]) == set(scenarios)
    assert result["usage"]["logical_llm_calls"] == 36
    assert (directory / "votes.sqlite").is_file()
    assert (directory / "comparison/exp1-exp3-tables.md").is_file()
    diagnostics = (directory / "comparison/exp1-diagnostics.md").read_text(encoding="utf-8")
    assert "| 36 | 36 |" in diagnostics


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
