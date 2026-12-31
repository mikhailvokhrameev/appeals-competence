import importlib.util
import json
from pathlib import Path

import pytest

from appeals.experiments.budget import BudgetError, nested_byte_envelope, validate_request_size
from appeals.experiments.nested_cache import digest


@pytest.fixture
def entrypoint(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location("run_nested_protected", scripts / "run_nested_protected.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_nested_envelope_is_byte_based_and_local():
    messages = [{"role": "user", "content": "да"}]
    with pytest.raises(BudgetError):
        validate_request_size(messages, 64, required=True)
    with nested_byte_envelope(4):
        validate_request_size(messages, 64, required=True)
        with pytest.raises(BudgetError):
            validate_request_size(messages + messages, 64)
        with pytest.raises(BudgetError):
            validate_request_size(messages, 65)
    with pytest.raises(BudgetError):
        validate_request_size(messages, 64, required=True)


def test_refuses_unbound_approval_before_loading_dev(entrypoint, monkeypatch, tmp_path):
    root = tmp_path / "protected"
    root.mkdir()
    manifest = root / "manifest.json"
    payload = {"kind": "protected_nested_profile", "data_sha256": "test"}
    manifest.write_text(json.dumps(payload))
    approval = root / "approval.json"
    approval.write_text(json.dumps({
        "author": "author", "date": "2026-12-31", "reference": "test",
        "execution_admitted": True, "manifest_sha256": digest(payload | {"new": "value"}),
    }))
    monkeypatch.setattr(entrypoint, "REPO_ROOT", tmp_path / "repository")
    from appeals.config import Settings
    monkeypatch.setattr(entrypoint, "load_settings", lambda _: Settings(
        data_dir=root, cache_dir=root, llm_base_url="https://example.invalid", llm_api_key="test", llm_model="test",
    ))
    monkeypatch.setattr(entrypoint, "prepare", lambda *a, **k: pytest.fail("dev loader reached"))
    monkeypatch.setattr("sys.argv", [
        "run_nested_protected.py", "run", "--dev-config", str(root / "dev.yaml"), "--evidence", str(root / "evidence"),
        "--run-dir", str(root / "run"), "--manifest", str(manifest), "--onejev-root", str(root / "onejev"),
        "--cuda-library", str(root / "cuda"), "--approval", str(approval),
    ])
    assert entrypoint.main() == 2
    assert not (root / "run").exists()

    payload["data_sha256"] = "bound"
    manifest.write_text(json.dumps(payload))
    approval.write_text(json.dumps({
        "author": "author", "date": "2026-12-31", "reference": "test",
        "execution_admitted": True, "manifest_sha256": digest(payload),
    }))
    monkeypatch.setattr(entrypoint, "prepare", lambda *a, **k: (payload,))
    monkeypatch.setattr(entrypoint, "run_comparison", lambda *a, **k: pytest.fail("inference reached"))
    import sys

    sys.argv[1] = "verify"
    assert entrypoint.main() == 0
    assert not (root / "run").exists()


def test_protected_comparison_uses_bound_transports(entrypoint, monkeypatch, tmp_path):
    from dataclasses import replace
    from types import SimpleNamespace

    from appeals.cli import REPO_ROOT, SYNTHETIC_DATA, _load_labeled_data
    from appeals.config import Settings
    from appeals.experiments.nested_api_plan import schedule_bytes
    from appeals.experiments.nested_plan import build_plan, load_profile
    from appeals.models import registry
    from appeals.models.embeddings import FakeEmbedder
    from appeals.models.llm.client import FakeLLM
    from appeals.experiments.nested_transport import NestedLLMClient
    from appeals.models.onejev import synthetic_onejev

    settings = Settings(
        data_dir=tmp_path, cache_dir=tmp_path / "cache", embedder_path=str(tmp_path),
        llm_base_url="https://example.invalid", llm_api_key="test", llm_model="test",
    )
    base = REPO_ROOT / SYNTHETIC_DATA["dir"]
    frame = _load_labeled_data(SYNTHETIC_DATA, base)
    raw, profile = load_profile(REPO_ROOT, REPO_ROOT / "experiments/configs/nested_v1.yaml")
    plan = build_plan(REPO_ROOT, raw, profile, frame, base / SYNTHETIC_DATA["rule"])
    plan["baseline_candidates"] = {name: specs[:1] for name, specs in plan["baseline_candidates"].items()}
    schedule, _ = schedule_bytes(plan, frame)
    max_bytes = max(value["total"] for value in schedule["shape_envelopes"].values())
    plan["kind"] = "protected_plan"
    transport = FakeLLM()
    # Use the production client, parser and response cache, with the network replaced.
    def reply(**request):
        transport.seen.clear()
        answer = transport.complete(request["messages"], temperature=request["temperature"], logprobs=False)
        return SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=answer.text))],
            usage=SimpleNamespace(prompt_tokens=answer.tokens_in, completion_tokens=1),
        )

    monkeypatch.setattr(registry, "_llm_client", lambda config: NestedLLMClient(
        config, config.cache_dir / "synthetic-transport.sqlite",
        transport=SimpleNamespace(create=reply),
    ))
    monkeypatch.setattr(registry, "_embedder", lambda *args, **kwargs: FakeEmbedder())
    fake_settings = replace(settings, fake_backends=True)
    from appeals.experiments import nested_onejev
    monkeypatch.setattr(nested_onejev, "OneJev", lambda *args, question_version, order, **kwargs:
                        synthetic_onejev(fake_settings, question_version=question_version, order=order))
    monkeypatch.setattr(entrypoint.onejev_service, "run", lambda artifacts, directory, data, profile, env, score:
                        score(synthetic_onejev(fake_settings), data, profile))

    out = tmp_path / "comparison"
    out.mkdir()
    prepared = ({"max_input_bytes": max_bytes}, plan, frame, {}, None, {})
    assert entrypoint.run_comparison(out, settings, prepared) == "complete"
    report = json.loads((out / "binary-comparison.json").read_bytes())
    assert report["kind"] == "protected_nested_comparison"
    assert len(report["rows"]) == 9
    assert len(report["pairs"]) == 36
    assert (out / "onejev" / "runtime.json").is_file()
    assert (out / "tables" / "pairs.csv").is_file()
    calls = transport.calls
    assert calls > 0
    import sqlite3

    with sqlite3.connect(out / "cache" / "synthetic-transport.sqlite") as db:
        assert db.execute("SELECT COUNT(*) FROM network_attempts").fetchone() == (calls,)
    assert entrypoint.run_comparison(out, settings, prepared) == "complete"
    assert transport.calls == calls
