from pathlib import Path

import pytest

from appeals.config import ConfigError, load_settings


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    import os

    for k in list(os.environ):
        if k.startswith(("APPEALS_", "LLM_")) or k in ("EMBEDDER_PATH", "FORBIDDEN_PATTERNS_FILE"):
            monkeypatch.delenv(k)


def test_load_settings_reads_env(tmp_path, monkeypatch):
    monkeypatch.setenv("APPEALS_DATA_DIR", str(tmp_path))
    s = load_settings(env_file=None)
    assert s.data_dir == tmp_path
    assert s.embedder_path == "deepvk/USER-bge-m3"


def test_require_llm_fails_without_url(monkeypatch, tmp_path):
    monkeypatch.setenv("APPEALS_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    with pytest.raises(ConfigError, match="LLM_BASE_URL"):
        load_settings(None).require_llm()


def test_missing_data_dir_raises(monkeypatch):
    monkeypatch.delenv("APPEALS_DATA_DIR", raising=False)
    with pytest.raises(ConfigError, match="APPEALS_DATA_DIR"):
        load_settings(None)


def test_cache_dir_defaults_under_data_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("APPEALS_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("APPEALS_CACHE_DIR", raising=False)
    assert load_settings(None).cache_dir == tmp_path / "cache"


def test_require_llm_returns_triple(monkeypatch, tmp_path):
    monkeypatch.setenv("APPEALS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:1/v1")
    monkeypatch.setenv("LLM_API_KEY", "k")
    monkeypatch.setenv("LLM_MODEL", "m")
    assert load_settings(None).require_llm() == ("http://localhost:1/v1", "k", "m")


def test_fake_backends_and_patterns_file(monkeypatch, tmp_path):
    monkeypatch.setenv("APPEALS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("APPEALS_FAKE_BACKENDS", "1")
    monkeypatch.setenv("FORBIDDEN_PATTERNS_FILE", str(tmp_path / "p.txt"))
    s = load_settings(None)
    assert s.fake_backends is True
    assert s.forbidden_patterns_file == tmp_path / "p.txt"


def test_env_file_does_not_override_environ(monkeypatch, tmp_path):
    env = tmp_path / ".env"
    env.write_text(f"APPEALS_DATA_DIR={tmp_path}/from_file\nLLM_MODEL=from_file\n")
    monkeypatch.setenv("APPEALS_DATA_DIR", str(tmp_path / "from_env"))
    monkeypatch.setenv("LLM_MODEL", "tmp")  # чтобы monkeypatch откатил переменную после теста
    monkeypatch.delenv("LLM_MODEL")
    s = load_settings(env_file=env)
    assert s.data_dir == Path(tmp_path / "from_env")
    assert s.llm_model == "from_file"
