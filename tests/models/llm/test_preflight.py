import pytest
import math
from pathlib import Path
from types import SimpleNamespace as NS

from appeals.models.llm.client import _p_yes, FakeLLM
from appeals.models.llm.prompting import LLMPrompt

PROMPT = Path("experiments/prompts/classify_v1.md")

def test_missing_other_label_is_unknown():
    choice = NS(logprobs=NS(content=[NS(top_logprobs=[NS(token="да", logprob=math.log(.02))])]))
    assert _p_yes(choice) is None

def test_partial_vote_is_refusal():
    model = LLMPrompt(FakeLLM(script=["да", "?", "?"]), PROMPT, n_runs=3, votes_only=True)
    assert math.isnan(model.score("Синтетический текст"))

def test_missing_logprob_is_refusal():
    model = LLMPrompt(FakeLLM(logprobs=False), PROMPT, scoring_mode="label_logprobs")
    assert math.isnan(model.score("Синтетический текст"))

def test_top_k_is_not_contract():
    from appeals.models.llm.preflight import check_label_scoring
    assert not check_label_scoring(FakeLLM(), {"labels": ["да", "нет"]})["eligible_logprobs"]


def test_check_llm_cli_is_synthetic_and_does_not_load_data(tmp_path, capsys):
    from appeals.cli import main
    cfg = tmp_path / "config.yaml"
    cfg.write_text("label_spec: {labels: [да, нет]}\n")
    assert main(["check-llm", str(cfg)]) == 0
    assert '"eligible_logprobs": false' in capsys.readouterr().out


def test_hybrid_does_not_replace_refusal():
    import numpy as np
    from appeals.models.base import CostLog
    from appeals.models.hybrid import Hybrid
    class Scores:
        cost = CostLog()
        def __init__(self, value): self.value = value
        def predict_proba(self, texts, meta): return np.full(len(texts), self.value)
    from appeals.eval.routing import RoutingPolicy
    import pandas as pd
    model = Hybrid(Scores(.5), Scores(float("nan")))
    model.policy = RoutingPolicy(.3, .7, .5)
    with pytest.raises(ValueError, match="incomplete"):
        model.predict_proba(["synthetic"], pd.DataFrame({"id": ["synthetic"]}))


@pytest.mark.parametrize(("case", "finish_reason", "valid_votes"), [
    ("complete", "stop", 3),
    ("truncated", "length", 0),
    ("missing_finish", None, 0),
    ("partial", "stop", 2),
])
def test_probe_diagnoses_both_prompts(tmp_path, case, finish_reason, valid_votes):
    from appeals.config import Settings
    from appeals.models.llm.client import LLMClient
    from appeals.models.llm.preflight import check_label_scoring

    class Transport:
        calls = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            text = "?" if case == "partial" and len(self.calls) % 3 == 0 else "да"
            choice = NS(message=NS(content=text))
            if finish_reason is not None:
                choice.finish_reason = finish_reason
            return NS(choices=[choice], usage=NS(prompt_tokens=15, completion_tokens=1),
                      model="mutable-alias", system_fingerprint="build-hint")

    transport = Transport()
    settings = Settings(tmp_path, tmp_path, "http://test", "stub", "stub", fake_backends=True)
    client = LLMClient(settings, tmp_path / "cache.sqlite", transport=transport, synthetic_transport=True)
    protocol = {
        "execution_admitted": False,
        "search": {"budget": {"max_input_tokens_per_call": 300}},
        "synthetic_budget": {"probes": {
            "max_lr_fits": 0,
            "max_policy_optimizations": 0,
            "max_logical_llm_calls": 12,
            "max_tokens": 12 * (300 + 64),
            "max_network_attempts": 60,
        }},
    }
    result = check_label_scoring(client, {"labels": ["да", "нет"]},
                                 prompt_dir=PROMPT.parent, protocol=protocol, settings=settings)
    diagnostics = result["diagnostics"]
    assert diagnostics["execution_admitted"] is False
    assert diagnostics["complete"] is (valid_votes == 3)
    assert diagnostics["immutable_server_version"] is None
    assert diagnostics["reproducibility_limitations"]
    assert {group["prompt"] for group in diagnostics["groups"]} == {"classify_v1", "verify_v1"}
    for group in diagnostics["groups"]:
        assert group["valid_votes"] == valid_votes
        assert len(group["responses"]) == 3
        for item in group["responses"]:
            assert item["finish_reason"] == finish_reason
            assert item["completion_tokens"] == 1
            assert item["response_chars"] in {1, 2}
            assert item["server_fingerprint"] == "build-hint"
    assert len(transport.calls) == 12
    assert len({item["messages"][0]["content"] for item in transport.calls}) == 2
    assert all(item["temperature"] == .7 and item["max_tokens"] == 64
               and "logprobs" not in item for item in transport.calls)


def test_context_budget_blocks_probe_transport(tmp_path):
    from appeals.config import Settings
    from appeals.experiments.budget import BudgetError, request_context
    from appeals.models.llm.client import LLMClient
    from appeals.models.llm.preflight import check_label_scoring

    class Transport:
        def create(self, **kwargs):
            pytest.fail("context failure must precede transport")

    settings = Settings(tmp_path, tmp_path, "http://test", "stub", "stub")
    client = LLMClient(settings, tmp_path / "cache.sqlite", transport=Transport(), synthetic_transport=True)
    with request_context(max_input_tokens=63, context_window=127,
                         count_tokens=lambda _: 64, stage="probes", calls=12):
        with pytest.raises(BudgetError, match="exceeds context budget"):
            check_label_scoring(client, {}, prompt_dir=PROMPT.parent)


def test_cli_writes_private_manifest_and_keeps_gate_closed(tmp_path, monkeypatch, capsys):
    import json
    import stat
    from appeals.cli import main

    cfg = tmp_path / "config.yaml"
    cfg.write_text("label_spec: {labels: [да, нет]}\n")
    monkeypatch.setenv("APPEALS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("EMBEDDER_PATH", str(tmp_path / "missing-embedder"))
    assert main(["check-llm", str(cfg), "--private-manifest"]) == 0
    destination = tmp_path / "model-preflight.json"
    manifest = json.loads(destination.read_text())
    assert stat.S_IMODE(destination.stat().st_mode) == 0o600
    assert manifest["diagnostics"]["execution_admitted"] is False
    assert manifest["diagnostics"]["embedder"]["fingerprint"] is None
    assert "missing-embedder" not in capsys.readouterr().out


def test_live_probe_refuses_before_transport_without_admission(tmp_path):
    from appeals.config import Settings
    from appeals.experiments.budget import BudgetError
    from appeals.models.llm.client import LLMClient
    from appeals.models.llm.preflight import check_label_scoring

    class Transport:
        def create(self, **kwargs):
            pytest.fail("live transport must remain closed")

    settings = Settings(tmp_path, tmp_path, "http://test", "stub", "stub")
    client = LLMClient(settings, tmp_path / "cache.sqlite", transport=Transport())
    with pytest.raises(BudgetError, match="admitted probe graph"):
        check_label_scoring(client, {}, prompt_dir=PROMPT.parent)


def test_embedding_fingerprint_uses_local_artifact(tmp_path):
    from appeals.config import Settings
    from appeals.experiments.protocol import artifact_identity
    from appeals.models.llm.preflight import check_label_scoring

    artifact = tmp_path / "test-embedder"
    artifact.write_bytes(b"synthetic artifact")
    settings = Settings(tmp_path, tmp_path, embedder_path=str(artifact))
    diagnostics = check_label_scoring(None, {}, settings=settings)["diagnostics"]
    assert diagnostics["embedder"] == {"fingerprint": artifact_identity(artifact)["fingerprint"],
                                       "status": "identified"}
    assert diagnostics["execution_admitted"] is False


def test_manifest_refuses_git_workspace(tmp_path):
    from appeals.config import ConfigError, Settings
    from appeals.models.llm.preflight import save_private_manifest

    (tmp_path / ".git").touch()
    with pytest.raises(ConfigError, match="outside Git"):
        save_private_manifest(Settings(tmp_path / "nested", tmp_path), {})
