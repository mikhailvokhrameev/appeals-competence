"""Настройки из переменных окружения и .env."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
import yaml

DEFAULT_EMBEDDER = "deepvk/USER-bge-m3"


class ConfigError(RuntimeError):
    """Не хватает обязательной настройки."""


def load_experiment_config(path: Path) -> dict:
    """Загрузить конфиг; явно отмеченный путь протокола относится к каталогу конфига."""
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if isinstance(config, dict) and config.get("protocol_path_base") == "config":
        config["protocol"] = str((path.resolve().parent / config["protocol"]).resolve())
    return config


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    cache_dir: Path
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_model: str | None = None
    embedder_path: str = DEFAULT_EMBEDDER
    forbidden_patterns_file: Path | None = None
    fake_backends: bool = False
    llm_deployment_version: str | None = None
    protected_nested: bool = False

    def require_llm(self) -> tuple[str, str, str]:
        values = {
            "LLM_BASE_URL": self.llm_base_url,
            "LLM_API_KEY": self.llm_api_key,
            "LLM_MODEL": self.llm_model,
        }
        for name, value in values.items():
            if not value:
                raise ConfigError(f"Не задана переменная {name} (см. .env.example)")
        return self.llm_base_url, self.llm_api_key, self.llm_model  # type: ignore[return-value]


def _get(name: str) -> str | None:
    value = os.environ.get(name)
    return value if value else None


def load_settings(env_file: Path | None = None, *, state_dir: Path | None = None) -> Settings:
    """env_file=None читает только os.environ; иначе .env не перезаписывает уже заданное.

    `state_dir` (дымовой прогон на синтетике) подменяет APPEALS_DATA_DIR и APPEALS_CACHE_DIR: настоящий
    каталог данных не нужен и не затрагивается; кэш — `<state_dir>/cache`.
    """
    if env_file is not None:
        load_dotenv(env_file, override=False)
    data_dir = str(state_dir) if state_dir is not None else _get("APPEALS_DATA_DIR")
    if data_dir is None:
        raise ConfigError("Не задана переменная APPEALS_DATA_DIR (см. .env.example)")
    data_path = Path(data_dir)
    cache = None if state_dir is not None else _get("APPEALS_CACHE_DIR")
    patterns = _get("FORBIDDEN_PATTERNS_FILE")
    fake = (_get("APPEALS_FAKE_BACKENDS") or "").lower() in {"1", "true"}
    return Settings(
        data_dir=data_path,
        cache_dir=Path(cache) if cache else data_path / "cache",
        llm_base_url=_get("LLM_BASE_URL"),
        llm_api_key=_get("LLM_API_KEY"),
        llm_model=_get("LLM_MODEL"),
        llm_deployment_version=_get("LLM_DEPLOYMENT_VERSION"),
        embedder_path=_get("EMBEDDER_PATH") or DEFAULT_EMBEDDER,
        forbidden_patterns_file=Path(patterns) if patterns else None,
        fake_backends=fake,
    )
