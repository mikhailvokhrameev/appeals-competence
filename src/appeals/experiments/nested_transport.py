"""API client configuration and persistent attempt accounting for protected CV."""

from dataclasses import dataclass
from pathlib import Path
from sqlite3 import Connection
from typing import Any

from appeals.config import Settings
from appeals.models.llm.client import LLMClient, LLMReply, LLMUnavailableError


@dataclass
class _AttemptTransport:
    completions: Any
    database: Connection

    def create(self, **kwargs):
        # Record before sending, including attempts interrupted before an answer.
        with self.database:
            self.database.execute("INSERT INTO network_attempts DEFAULT VALUES")
        return self.completions.create(**kwargs)


class NestedLLMClient(LLMClient):
    def __init__(
        self, settings: Settings, cache_path: Path, *, transport: Any = None,
    ) -> None:
        synthetic = transport is not None
        if transport is None:
            from openai import DefaultHttpxClient, OpenAI

            url, key, _ = settings.require_llm()
            transport = OpenAI(
                base_url=url, api_key=key, timeout=120, max_retries=0,
                http_client=DefaultHttpxClient(follow_redirects=False, trust_env=False),
            ).chat.completions
        super().__init__(settings, cache_path, max_retries=1, transport=transport, synthetic_transport=synthetic)
        self._db.execute("CREATE TABLE IF NOT EXISTS network_attempts "
                         "(id INTEGER PRIMARY KEY, created TEXT DEFAULT CURRENT_TIMESTAMP)")
        self.transport = _AttemptTransport(self.transport, self._db)

    def _request(self, kwargs: dict) -> Any:
        response = super()._request(kwargs)
        if response is None:
            raise LLMUnavailableError("API недоступен для защищённого запуска")
        return response

    def complete(
        self, messages: list[dict], *, temperature: float, run: int = 0, logprobs: bool = False,
        max_tokens: int = 64, probe: bool = False,
    ) -> LLMReply:
        if logprobs or probe:
            raise ValueError("защищённое сравнение использует фиксированное голосование")
        reply = super().complete(messages, temperature=temperature, run=run, logprobs=False, max_tokens=max_tokens)
        if reply.rejected:
            raise LLMUnavailableError("LLM отклонила запрос защищённого запуска")
        return reply
