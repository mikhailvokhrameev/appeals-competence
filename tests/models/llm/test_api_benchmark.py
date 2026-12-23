import json

import httpx2 as httpx
import openai
import pytest

from appeals.cli import main


@pytest.fixture
def benchmark(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_BASE_URL", "https://private.example/v1")
    monkeypatch.setenv("LLM_API_KEY", "private-key")
    monkeypatch.setenv("LLM_MODEL", "private-model")
    monkeypatch.setenv("APPEALS_DATA_DIR", str(tmp_path / "research"))
    monkeypatch.setenv("APPEALS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("APPEALS_FAKE_BACKENDS", raising=False)
    def run(handler, *args):
        def client(**kwargs):
            return httpx.AsyncClient(transport=httpx.MockTransport(handler), **kwargs)

        monkeypatch.setattr(openai, "DefaultAsyncHttpxClient", client)
        result = main(["llm-api-benchmark", *args])
        if not args:
            assert list(tmp_path.iterdir()) == []
        return result

    return run


def test_saves_partial_report_after_first_api_error(benchmark, capsys, tmp_path):
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "private-response"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 25, "completion_tokens": 4, "total_tokens": 29},
            })
        return httpx.Response(429, json={"error": {"message": "private-error"}})

    path = tmp_path / "partial.json"
    assert benchmark(respond, "--out", str(path)) == 2
    output = capsys.readouterr()
    saved = path.read_text()
    assert "private-" not in saved + output.out + output.err
    report = json.loads(saved)
    assert report == json.loads(output.out)
    assert report["status"] == "request_error"
    assert report["attempts"] == len(requests) == 2
    assert report["responses"] == 1
    assert report["usage"] == {"prompt_tokens": 25, "completion_tokens": 4, "total_tokens": 29}
    assert report["seconds"] >= 0
    assert all(len(req["messages"][0]["content"].encode("utf-8")) <= 256 for req in requests)
    assert all(req["max_tokens"] == 64 for req in requests)


def test_full_series_saves_report_with_missing_usage(benchmark, capsys, tmp_path):
    prompts = []

    def respond(request):
        payload = json.loads(request.content)
        prompts.append(payload["messages"][0]["content"])
        body = {"choices": [{"message": {"content": "да"}, "finish_reason": "stop"}]}
        if len(prompts) != 2:
            body["usage"] = {"prompt_tokens": 25, "completion_tokens": 4, "total_tokens": 29}
        return httpx.Response(200, json=body)

    path = tmp_path / "report.json"
    assert benchmark(respond, "--out", str(path)) == 0
    report = json.loads(path.read_text())
    assert report == json.loads(capsys.readouterr().out)
    assert report["status"] == "ok"
    assert report["conditions"] == {
        "planned_requests": 3, "concurrency": 1, "max_input_bytes": 256,
        "max_output_tokens": 64, "timeout_seconds": 15, "max_retries": 0, "temperature": 0,
    }
    assert report["attempts"] == report["responses"] == len(set(prompts)) == 3
    assert report["usage"] == dict.fromkeys(("prompt_tokens", "completion_tokens", "total_tokens"))
    assert report["completion_tokens_per_second"] is None
    assert len(report["attempt_seconds"]) == 3


def test_timeout_aborts_series(benchmark, capsys, monkeypatch):
    import asyncio

    from appeals.models.llm import benchmark as module

    monkeypatch.setattr(module, "TIMEOUT_SECONDS", 0.01)

    async def respond(request):
        await asyncio.sleep(10)
        pytest.fail("the request should have timed out")

    assert benchmark(respond) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "timeout"
    assert report["attempts"] == 1
    assert report["responses"] == 0
    assert report["usage"]["prompt_tokens"] is None


@pytest.mark.parametrize("failure, status", [
    ("malformed", "request_error"),
    ("timeout", "timeout"),
    ("redirect", "request_error"),
])
def test_stops_on_invalid_transport_result(benchmark, capsys, failure, status):
    calls = []

    def respond(request):
        calls.append(request)
        if failure == "malformed":
            return httpx.Response(200, json={"choices": [{}]})
        if failure == "timeout":
            raise httpx.ReadTimeout("private-error")
        return httpx.Response(307, headers={"location": "https://private.example/other"})

    assert benchmark(respond) == 2
    output = capsys.readouterr()
    assert "private-" not in output.out + output.err
    report = json.loads(output.out)
    assert report["status"] == status
    assert report["attempts"] == len(calls) == 1
    assert report["responses"] == 0


def test_rejects_existing_report_before_sending_requests(benchmark, capsys, tmp_path):
    path = tmp_path / "report.json"
    previous = b'{"status": "ok"}\n'
    path.write_bytes(previous)

    def respond(request):
        pytest.fail("the existing report should prevent API requests")

    with pytest.raises(SystemExit) as exc:
        benchmark(respond, "--out", str(path))
    assert exc.value.code == 2
    assert path.read_bytes() == previous
    assert "уже существует" in capsys.readouterr().err


def test_rejects_report_path_inside_repo(benchmark, capsys, tmp_path):
    from appeals.cli import REPO_ROOT

    link = tmp_path / "repo"
    link.symlink_to(REPO_ROOT, target_is_directory=True)

    def respond(request):
        pytest.fail("the repository path should prevent API requests")

    with pytest.raises(SystemExit) as exc:
        benchmark(respond, "--out", "repo/benchmark-report.json")
    assert exc.value.code == 2
    assert "вне репозитория" in capsys.readouterr().err


def test_rejects_case_alias_of_repo_on_case_insensitive_filesystem(benchmark, capsys, tmp_path, monkeypatch):
    from appeals import cli

    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(cli, "REPO_ROOT", repo)
    alias = tmp_path / "REPO"
    if not alias.exists() or not alias.samefile(repo):
        pytest.skip("the repository has no case-insensitive alias")

    def respond(request):
        pytest.fail("the repository alias should prevent API requests")

    with pytest.raises(SystemExit) as exc:
        benchmark(respond, "--out", "REPO/benchmark-report.json")
    assert exc.value.code == 2
    assert "вне репозитория" in capsys.readouterr().err
    assert not (repo / "benchmark-report.json").exists()


def test_allows_relative_report_in_distinct_case_sensitive_directory(benchmark, tmp_path, monkeypatch):
    from appeals import cli

    repo = tmp_path / "repo"
    repo.mkdir()
    alias = tmp_path / "REPO"
    if alias.exists():
        pytest.skip("the filesystem is case-insensitive")
    alias.mkdir()
    monkeypatch.setattr(cli, "REPO_ROOT", repo)

    def respond(request):
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
        })

    assert benchmark(respond, "--out", "REPO/benchmark-report.json") == 0
    assert (alias / "benchmark-report.json").is_file()


def test_saves_report_after_operator_interrupt(benchmark, tmp_path):
    def respond(request):
        raise KeyboardInterrupt

    path = tmp_path / "interrupted.json"
    assert benchmark(respond, "--out", str(path)) == 2
    report = json.loads(path.read_text())
    assert report["status"] == "interrupted"
    assert report["attempts"] == 1
    assert report["responses"] == 0
