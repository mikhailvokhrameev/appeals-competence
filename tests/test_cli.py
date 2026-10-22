import json
from pathlib import Path

import pytest

from appeals import cli

SMOKE = Path(__file__).resolve().parents[1] / "experiments" / "configs" / "smoke.yaml"


@pytest.fixture
def env(tmp_path, monkeypatch):
    """APPEALS_DATA_DIR и результаты — во временном каталоге; .env разработчика не читается."""
    data = tmp_path / "data"
    monkeypatch.setenv("APPEALS_DATA_DIR", str(data))
    monkeypatch.delenv("APPEALS_CACHE_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    return data, tmp_path / "results"


def _run(stage, results, *extra):
    return cli.main(["run", str(SMOKE), "--stage", stage, "--results-dir", str(results), *extra])


def test_cli_smoke_dev_then_holdout(env, capsys):
    data, results = env
    assert _run("dev", results) == 0
    assert _run("holdout", results) == 0
    for stage in ("dev", "holdout"):
        out = results / "smoke" / "all_cb" / stage
        assert (out / "metrics.json").exists() and (out / "manifest.json").exists()
    assert (data / "splits" / "smoke.json").exists()
    assert (data / "runs" / "smoke" / "all_cb" / "holdout_scores.csv").exists()
    metrics = json.loads((results / "smoke" / "all_cb" / "holdout" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["metrics"]["recall"][0] == 1.0
    assert metrics["hypotheses"]


def test_cli_holdout_needs_dev(env):
    _, results = env
    with pytest.raises(SystemExit):
        _run("holdout", results)


def test_cli_holdout_twice_needs_force(env, capsys):
    data, results = env
    _run("dev", results)
    _run("holdout", results)
    with pytest.raises(SystemExit):
        _run("holdout", results)
    assert _run("holdout", results, "--force") == 0
    assert "docs/journal" in capsys.readouterr().out
    assert (data / "locks" / "overrides.log").exists()


def test_cli_reuses_split(env):
    data, results = env
    _run("dev", results)
    path = data / "splits" / "smoke.json"
    before = path.read_text(encoding="utf-8")
    _run("dev", results)
    assert path.read_text(encoding="utf-8") == before
