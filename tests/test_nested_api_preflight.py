import json
from pathlib import Path

from appeals.cli import main

CONFIG = Path("experiments/configs/nested_v1.yaml")


def test_local_plan_is_reproducible_without_network(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("local planning must not create an API client")

    monkeypatch.setattr("openai.OpenAI", forbidden)
    monkeypatch.setattr("appeals.experiments.nested_api_probe.AsyncOpenAI", forbidden)
    reports = []
    for name in ("first", "second"):
        out = tmp_path / name
        assert main(["nested-api-preflight", str(CONFIG), "--out", str(out), "--data", "synthetic"]) == 0
        reports.append(json.loads((out / "report.json").read_text()))
    assert reports[0] == reports[1]
    report = reports[0]
    assert report["execution_admitted"] is False
    assert report["status"] == "local_plan"
    classes = report["schedule"]["classes"]
    assert any(row["stage"] == "second" and row["phase"] == "outer_control" for row in classes)
    few = next(row for row in classes if row["candidate"] == "original_nearest" and row["method"] == "llm_few")
    zero = next(row for row in classes if row["candidate"] == "original" and row["method"] == "llm_zero")
    assert few["max_input_bytes"] > zero["max_input_bytes"] > 1000
    assert few["max_tokens"] == 64
    assert few["attempts"] == 2 * few["logical_calls"]


def test_probe_with_separate_authorization(tmp_path, monkeypatch, capsys, caplog):
    import logging
    from types import SimpleNamespace

    import httpx2 as httpx
    import openai

    monkeypatch.setenv("APPEALS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("APPEALS_FAKE_BACKENDS", "false")
    monkeypatch.setenv("LLM_BASE_URL", "https://preflight.example.invalid")
    monkeypatch.setenv("LLM_API_KEY", "synthetic-credential")
    monkeypatch.setenv("LLM_MODEL", "synthetic-deployment")
    monkeypatch.delenv("LLM_DEPLOYMENT_VERSION", raising=False)

    sent = []
    outcomes = []

    class StubSDK:
        def __init__(self, *, max_retries, http_client, **kwargs):
            assert max_retries == 0
            assert http_client.follow_redirects is False
            self.http_client = http_client
            self.chat = SimpleNamespace(completions=self)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            await self.http_client.aclose()

        async def create(self, **kwargs):
            logging.getLogger("openai").warning("protected provider text")
            sent.append(kwargs)
            outcome = outcomes.pop(0) if outcomes else "accepted"
            error_statuses = {"quota_rejected": 429, "context_rejected": 400, "payload_rejected": 413}
            if outcome in error_statuses:
                status = error_statuses[outcome]
                raise openai.APIStatusError(
                    "protected provider text",
                    response=httpx.Response(status, request=httpx.Request("POST", "https://example.invalid")),
                    body={"code": "context_length_exceeded"} if status == 400 else {},
                )
            if outcome == "transport_error":
                raise TimeoutError
            if outcome == "unexpected_response_error":
                raise RuntimeError("protected provider text")
            content = "да, пояснение" if outcome == "invalid_format" else "да"
            finish = "length" if outcome == "truncated" else "stop"
            return SimpleNamespace(
                choices=[SimpleNamespace(finish_reason=finish, message=SimpleNamespace(content=content))],
                usage=SimpleNamespace(prompt_tokens=11_000 if outcome == "token_reservation_exceeded" else 42,
                                      completion_tokens=None),
                model="different-model" if outcome == "deployment_changed" else kwargs["model"],
            )

    monkeypatch.setattr("appeals.experiments.nested_api_probe.AsyncOpenAI", StubSDK)

    def invoke(name, *options):
        out = tmp_path / name
        code = main(["nested-api-preflight", str(CONFIG), "--out", str(out), "--data", "synthetic", *options])
        path = out / "report.json"
        return code, json.loads(path.read_text()) if path.exists() else None

    code, local = invoke("plan")
    assert code == 0 and sent == []
    approval = tmp_path / "approval.json"
    authorization = {
        "reference": "synthetic approval",
        "probes_authorized": True,
        "plan_sha256": local["plan_sha256"],
        "limits": {
            "max_probes": 16, "max_attempts": 17, "max_retries": 1, "max_seconds": 30,
            "timeout_seconds": 3, "max_cost_minor": 17, "cost_per_attempt_minor": 1,
            "max_input_bytes": 100_000, "rpm": 10**9, "tpm": 10**12,
            "reserved_tokens_per_attempt": 10_000,
        },
    }

    def probe(name, payload):
        approval.write_text(json.dumps(payload))
        return invoke(name, "--probe", "--approval", str(approval))

    assert invoke("missing", "--probe")[0] == 2
    assert probe("without-limits", authorization | {"limits": {}})[1]["stop_reason"] == "invalid_probe_limits"
    mixed_cost = authorization["limits"] | {"max_cost_minor": None}
    assert probe("mixed-cost", authorization | {"limits": mixed_cost})[1]["stop_reason"] == "invalid_probe_limits"
    assert probe("mismatch", authorization | {"plan_sha256": "stale"})[1]["stop_reason"] == "approval_mismatch"
    too_small = authorization["limits"] | {"max_input_bytes": 1}
    assert probe("too-small", authorization | {"limits": too_small})[1]["stop_reason"] == "request_limit"
    with monkeypatch.context() as changed:
        changed.setenv("LLM_MODEL", "changed-deployment")
        assert probe("deployment-profile-changed", authorization)[1]["stop_reason"] == "approval_mismatch"
        moved = tmp_path / "moved"
        moved.mkdir()
        changed.setenv("LLM_MODEL", "synthetic-deployment")
        changed.setenv("APPEALS_DATA_DIR", str(moved))
        moved_approval = moved / "approval.json"
        moved_approval.write_text(json.dumps(authorization))
        assert invoke("moved/out", "--probe", "--approval", str(moved_approval))[1]["stop_reason"] == "approval_mismatch"
    assert sent == []

    outcomes.append("transport_error")
    code, report = probe("covered", authorization)
    assert code == 0
    assert report["status"] == "synthetic_coverage"
    assert report["execution_admitted"] is False
    assert len(sent) == 17
    assert report["attempts"][0]["status"] == "transport_error"
    assert report["usage_summary"]["completion_tokens"] == {"observed": None, "missing": 17}
    assert report["usage_summary"]["prompt_tokens"] == {"observed": 16 * 42, "missing": 1}
    assert len(report["checked_shapes"]) == 8
    for row in report["schedule"]["classes"]:
        assert min(report["checked_shapes"][row["shape"]]) >= row["max_input_bytes"]
    for request, attempt in zip(sent, report["attempts"], strict=True):
        contents = [message["content"] for message in request["messages"]]
        assert attempt["input_bytes"] == sum(len(content.encode("utf-8")) for content in contents)
        assert attempt["input_bytes"] > sum(map(len, contents))
        assert request["temperature"] == 0.7 and request["max_tokens"] == 64
        assert [message["role"] for message in request["messages"]] == ["system", "user"]
        assert any(marker in request["messages"][1]["content"] for marker in
                   ("Синтетическое обращение", "Тестовая строка"))
    assert any("Примеры с правильными ответами" in request["messages"][0]["content"] for request in sent)
    assert probe("duplicate", authorization)[0] == 2
    assert len(sent) == 17

    for outcome in ("quota_rejected", "context_rejected", "payload_rejected", "invalid_format", "truncated",
                    "unexpected_response_error", "token_reservation_exceeded", "deployment_changed"):
        outcomes.append(outcome)
        code, blocked = probe(outcome, authorization | {"reference": outcome})
        assert code == 2
        assert blocked["stop_reason"] == outcome
        assert len(blocked["attempts"]) == 1
        assert blocked["checked_shapes"] == {}

    outcomes.append("transport_error")
    code, blocked = probe("exhausted", authorization | {
        "reference": "attempt cap",
        "limits": authorization["limits"] | {
            "max_attempts": 16, "max_cost_minor": None, "cost_per_attempt_minor": None,
        },
    })
    assert code == 2 and blocked["stop_reason"] == "probe_budget_exhausted"
    assert len(blocked["attempts"]) == 16
    assert blocked["reserved_cost_minor"] is None

    captured = capsys.readouterr()
    public = captured.out + captured.err + caplog.text
    for protected in ("protected provider text", "synthetic-deployment", "preflight.example.invalid",
                      "synthetic-credential", str(tmp_path), local["plan_sha256"]):
        assert protected not in public
