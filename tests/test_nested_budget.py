import json

import pytest

from appeals.cli import main
from appeals.experiments.nested_cache import RequestCache


def test_resume_and_identity(tmp_path):
    calls = []

    def request():
        calls.append(1)
        return .5

    key = ["model", "v1", {"text": "a"}, {"temperature": .7}, 0]
    with pytest.raises(InterruptedError), RequestCache(tmp_path, "profile") as cache:
        assert cache.fetch(key, request) == (.5, False)
        raise InterruptedError
    with RequestCache(tmp_path, "profile") as cache:
        assert cache.fetch(key, request) == (.5, True)
        for index, value in enumerate(["other", "v2", {"text": "b"}, {"temperature": .8}, 1]):
            changed = key.copy()
            changed[index] = value
            assert cache.fetch(changed, request) == (.5, False)
    assert len(calls) == 6


def test_plan_and_limit(tmp_path):
    args = ["nested-plan", "experiments/configs/nested_v1.yaml", "--out", str(tmp_path)]
    assert main([*args, "--max-requests", "0"]) != 0
    assert not (tmp_path / "nested-plan.json").exists()
    assert main(args) == 0
    plan = json.loads((tmp_path / "nested-plan.json").read_text())
    budget = plan["budget"]
    assert budget["onejev_unique"] == len(plan["groups"]) * 4
    assert budget["logical"] > budget["unique"]
    assert {row["repeat"] for row in budget["rows"]} == {0, 1, 2}


def test_protected_preflight_blocks_before_loading(tmp_path):
    from appeals.experiments.budget import VerifiedProbeContext
    from appeals.experiments.nested_admission import check_protected

    manifest = dict.fromkeys(("models", "instructions", "parser", "source", "lock", "python",
                              "dependencies", "tokenizer", "device", "data_hash", "rule_hash"), "v1")
    manifest["device"] = "cuda:0"
    profile = {"mode": "protected", "execution_admitted": True, "manifest": manifest}
    args = dict(observed=manifest, probe_device=lambda: "cuda:0", state=tmp_path,
                context=VerifiedProbeContext(128, lambda messages: 1, "v1"),
                load_dev=lambda: pytest.fail("unexpected data access"), requests=None)
    with pytest.raises(ValueError, match="допуск"):
        check_protected({**profile, "execution_admitted": False}, **args)
    with pytest.raises(ValueError, match="артефакты"):
        check_protected(profile, **{**args, "observed": {**manifest, "models": "v2"}})
    with pytest.raises(ValueError, match="устройства"):
        check_protected(profile, **{**args, "probe_device": lambda: "v2"})
    with pytest.raises(ValueError, match="квота"):
        check_protected(profile, **args)


def test_interrupted_onejev_reuses_completed_requests(tmp_path, monkeypatch):
    from appeals.models.onejev import OneJev

    args = ["nested-onejev-smoke", "experiments/configs/nested_v1.yaml", "--out", str(tmp_path)]
    predict = OneJev.predict_proba
    calls = 0

    def interrupt(self, texts, meta):
        nonlocal calls
        calls += 1
        if calls == 4:
            raise KeyboardInterrupt
        return predict(self, texts, meta)

    monkeypatch.setattr(OneJev, "predict_proba", interrupt)
    with pytest.raises(KeyboardInterrupt):
        main(args)
    assert not (tmp_path / "onejev").exists()
    assert main(args) == 0
    report = json.loads((tmp_path / "onejev/onejev-nested.json").read_text())
    assert report["cache_hits"] == 3
    assert report["attempts"] == report["synthetic_requests"] - 3
    assert calls == report["synthetic_requests"] + 1
    assert report["cumulative_cost"]["attempts"] == calls
    assert report["cumulative_cost"]["calls_with_prompt_tokens"] == 0


def test_protected_schedule_and_context(tmp_path, monkeypatch):
    import hashlib

    from appeals.cli import REPO_ROOT, SYNTHETIC_DATA
    from appeals.experiments.budget import VerifiedProbeContext
    from appeals.experiments.nested_admission import check_protected
    from appeals.experiments.nested_cache import digest
    from appeals.experiments.nested_plan import prepare

    config = REPO_ROOT / "experiments/configs/nested_v1.yaml"
    plan, dev = prepare(REPO_ROOT, config, tmp_path, SYNTHETIC_DATA)
    import yaml
    profile = yaml.safe_load(config.read_text())
    manifest = dict.fromkeys(("models", "instructions", "parser", "source", "lock", "python",
                              "dependencies", "tokenizer", "rule_hash"), "v1")
    request = ([{"role": "user", "content": "synthetic"}], 64)
    manifest.update(device="cuda:0", data_hash=plan["data_hash"],
                    schedule={"calls": 2, "sha256": hashlib.sha256(digest(request).encode() * 2).hexdigest()})
    profile.update(mode="protected", execution_admitted=True, manifest=manifest)
    profile["limits"].update(max_model_calls=2, max_tokens=130, max_input_tokens_per_call=64)
    monkeypatch.setenv("APPEALS_DATA_DIR", str(tmp_path))
    args = dict(observed=manifest, probe_device=lambda: "cuda:0", state=tmp_path,
                context=VerifiedProbeContext(128, lambda messages: 1, "v1"),
                load_dev=lambda: dev, requests=lambda dev, folds: [request] * 2)
    assert len(check_protected(profile, **args)) == 15
    with pytest.raises(ValueError, match="расписание"):
        check_protected(profile, **{**args, "requests": lambda dev, folds: [request]})
    with pytest.raises(ValueError, match="context budget"):
        check_protected(profile, **{**args, "context": VerifiedProbeContext(128, lambda messages: 65, "v1")})
    profile["limits"]["max_tokens"] = 129
    with pytest.raises(ValueError, match="квота"):
        check_protected(profile, **args)
    assert len((tmp_path / "nested-access.log").read_text().splitlines()) == 4
