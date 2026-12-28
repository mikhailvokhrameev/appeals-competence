"""Клиент OpenAI-совместимого LLM: кэш SQLite, повторы, заглушка для тестов."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from appeals.config import Settings

RETRY_STATUSES = {408, 429}
CONFIG_STATUSES = {401, 403, 404}
TOP_LOGPROBS = 5  # больше 5 многие OpenAI-совместимые серверы отвергают; нужны только «да»/«нет»
DEFAULT_MAX_TOKENS = 16  # ответ — одно слово; рассуждающим моделям нужно больше (docs/methods/llm-prompt.md)
MAX_RETRY_AFTER = 120.0  # дольше Retry-After не ждём
CACHE_LOCK_TIMEOUT = 60  # секунд: кэш может открыть второй процесс
PROBE_MESSAGES = [{"role": "user", "content": "Ответь одним словом: да или нет. Это проверка связи."}]
VOTES = 3
MAX_OUTPUT_TOKENS = 64
VOTE_TEMPERATURE = 0.7
PARSE_VERSION = 4  # увеличить при изменении parse_yes_no / _p_yes; влияет на кэш и frozen
_YES_TOKENS = {"да"}
_NO_TOKENS = {"нет"}


class LLMConfigError(RuntimeError):
    """Ошибка настройки LLM (ключ, права, адрес, модель), а не отказ на обращении."""


class LLMUnavailableError(RuntimeError):
    """LLM не ответил на пробу: поддержку logprobs определить нельзя (временный сбой — повторить прогон)."""


class _Rejected(Exception):
    """Сервер отверг запрос кодом 4xx (кроме ошибок настройки и 408/429): повтор бессмыслен."""


@dataclass
class LLMReply:
    """Ответ LLM. `cached` — взят из кэша; `seconds` — исходное время ответа (из кэша — прежнее)."""

    text: str | None
    p_yes: float | None
    tokens_in: int
    tokens_out: int
    failed: bool
    cached: bool = False
    seconds: float = 0.0
    rejected: bool = False  # упал из-за отказа сервера 4xx (а не сбоя связи или 5xx)
    network_attempts: int = 0
    retry_wait_seconds: float = 0.0
    rejected_status: int | None = None
    finish_reason: str | None = None
    response_chars: int | None = None
    completion_tokens: int | None = None
    server_version: str | None = None
    server_fingerprint: str | None = None
    prompt_tokens: int | None = None


def _failed(rejected: bool = False) -> LLMReply:
    return LLMReply(text=None, p_yes=None, tokens_in=0, tokens_out=0, failed=True, rejected=rejected)


_ANSWER_RE = re.compile(r"(?<!\w)(не\s+цб|нет|да|цб|не)(?!\w)")


def parse_vote(text: str | None, finish_reason: str | None) -> tuple[int | None, str | None]:
    """Метка и причина отказа без сохранения текста ответа."""
    if finish_reason != "stop":
        return None, "truncated" if finish_reason == "length" else "incomplete"
    if not isinstance(text, str) or not text.strip():
        return None, "empty"
    labels = set()
    negated = False
    for match in _ANSWER_RE.finditer(text.lower()):
        word = match.group(1)
        if word == "не":
            negated = True
        elif word == "цб" and negated:
            return None, "ambiguous"
        else:
            labels.add(int(word in {"да", "цб"}))
    if len(labels) != 1:
        return None, "conflicting" if labels else "unrecognized"
    return labels.pop(), None


def parse_yes_no(text: str | None) -> int | None:
    return parse_vote(text, "stop")[0]


def reply_vote(reply: LLMReply) -> tuple[int | None, str | None]:
    if reply.rejected:
        return None, "rejected"
    if reply.failed and reply.finish_reason in (None, "stop"):
        return None, "no_response"
    return parse_vote(reply.text, reply.finish_reason or "stop")


def vote_share(votes: list[int | None]) -> float | None:
    if len(votes) != VOTES or any(vote not in (0, 1) for vote in votes):
        return None
    return votes.count(1) / VOTES


def _p_yes(choice: Any) -> float | None:
    """Диагностическая нормировка двух точных меток; отсутствие любой — неизвестно.

    Не является контрактом API и не используется для исследовательского скоринга."""
    try:
        top = choice.logprobs.content[0].top_logprobs
    except (AttributeError, IndexError, TypeError):
        return None
    yes = no = None
    for item in top or []:
        token = item.token
        if token in _YES_TOKENS:
            yes = math.exp(item.logprob)
        elif token in _NO_TOKENS:
            no = math.exp(item.logprob)
    if yes is None or no is None or not math.isfinite(yes + no) or yes + no == 0:
        return None
    return yes / (yes + no)


class LLMClient:
    """`transport` — объект с `create(**kwargs)` в форме openai `client.chat.completions`."""

    def __init__(
        self,
        settings: Settings,
        cache_path: Path,
        max_retries: int = 4,
        backoff: float = 2.0,
        timeout: float = 120,
        transport: Any = None,
        sleep: Any = time.sleep,
        synthetic_transport: bool = False,
    ) -> None:
        base_url, api_key, self.model = settings.require_llm()
        self._cache_contract = self._implementation_identity()
        self._endpoint = base_url
        self._deployment_version = settings.llm_deployment_version
        self._host = urlsplit(base_url).netloc  # в ключе кэша: та же модель у другого провайдера — другие ответы
        if synthetic_transport and transport is None:
            raise ValueError("synthetic transport must be supplied explicitly")
        self._live_transport = not synthetic_transport
        if transport is None:
            import openai

            transport = openai.OpenAI(
                base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0
            ).chat.completions
        self.transport = transport
        self.max_retries = max_retries
        self.backoff = backoff
        self._sleep = sleep
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(cache_path, timeout=CACHE_LOCK_TIMEOUT)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, text TEXT, p_yes REAL, "
            "tokens_in INTEGER, tokens_out INTEGER, seconds REAL)"
        )
        self._db.execute("CREATE TABLE IF NOT EXISTS capabilities (key TEXT PRIMARY KEY, supported INTEGER, status INTEGER)")
        self.logprobs_probe_status = None
        self._db.commit()

    @staticmethod
    def _implementation_identity():
        from appeals.experiments.protocol import runtime_identity
        return runtime_identity()

    def _key(self, messages: list[dict], temperature: float, run: int, logprobs: bool, max_tokens: int) -> str:
        # float(): 0 и 0.0 — один ключ; sort_keys: порядок ключей в сообщениях не влияет
        payload = json.dumps(
            [PARSE_VERSION, self._endpoint, self._deployment_version, self.model, self._cache_contract, messages, float(temperature), run, logprobs, max_tokens],
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def _delay(self, exc: Exception, attempt: int) -> float:
        """Пауза перед повтором: Retry-After сервера (не дольше MAX_RETRY_AFTER), иначе backoff·2^attempt."""
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None) or {}
        try:
            return min(float(headers.get("retry-after")), MAX_RETRY_AFTER)
        except (TypeError, ValueError):
            return self.backoff * 2**attempt

    def _request(self, kwargs: dict) -> Any | None:
        """Ответ транспорта; None после исчерпания повторов; `_Rejected` — отказ 4xx без повторов."""
        self._attempts = 0
        self._retry_wait = 0.0
        from appeals.experiments.budget import check_transport_attempt
        for attempt in range(self.max_retries + 1):
            check_transport_attempt(live=self._live_transport, attempt=attempt + 1)
            self._attempts += 1
            try:
                return self.transport.create(**kwargs)
            except Exception as exc:  # noqa: BLE001 — классифицируем ниже
                status = getattr(exc, "status_code", None)
                if status in CONFIG_STATUSES:
                    raise LLMConfigError(f"LLM вернул {status}: проверьте LLM_* в .env") from exc
                if status is not None and status not in RETRY_STATUSES and status < 500:
                    raise _Rejected(status) from exc
                if status is None and not _is_network_error(exc):
                    raise
                if attempt < self.max_retries and (delay := self._delay(exc, attempt)) > 0:
                    self._retry_wait += delay
                    self._sleep(delay)
        return None

    def complete(
        self,
        messages: list[dict],
        *,
        temperature: float,
        run: int = 0,
        logprobs: bool = True,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        probe: bool = False,
    ) -> LLMReply:
        from appeals.experiments.budget import check_request_context, check_transport_identity, require_probe_admission
        if probe:
            require_probe_admission(live=self._live_transport)
        check_transport_identity(live=self._live_transport)
        check_request_context(messages, max_tokens)
        key = self._key(messages, temperature, run, logprobs, max_tokens)
        if not probe:
            row = self._db.execute(
                "SELECT text, p_yes, tokens_in, tokens_out, seconds FROM replies WHERE key = ?", (key,)
            ).fetchone()
            if row is not None:
                return LLMReply(row[0], row[1], row[2] or 0, row[3] or 0,
                                failed=False, cached=True, seconds=row[4],
                                prompt_tokens=row[2], completion_tokens=row[3])
        kwargs: dict = {"model": self.model, "messages": messages, "temperature": temperature,
                        "max_tokens": max_tokens}
        if logprobs:
            kwargs.update(logprobs=True, top_logprobs=TOP_LOGPROBS)
        start = time.monotonic()
        try:
            response = self._request(kwargs)
        except _Rejected as exc:
            reply = _failed(rejected=True)
            reply.rejected_status = int(exc.args[0])
            reply.network_attempts = self._attempts
            reply.retry_wait_seconds = self._retry_wait
            reply.seconds = time.monotonic() - start
            return reply
        except Exception as exc:
            # Preserve configuration/programming errors while exposing incurred costs.
            reply = _failed()
            reply.seconds = time.monotonic() - start
            reply.network_attempts = self._attempts
            reply.retry_wait_seconds = self._retry_wait
            exc.llm_reply = reply
            raise
        seconds = time.monotonic() - start
        if response is None:
            reply = _failed()
            reply.seconds = seconds
            reply.network_attempts = self._attempts
            reply.retry_wait_seconds = self._retry_wait
            return reply
        reply = _failed()
        reply.seconds = seconds
        reply.network_attempts = self._attempts
        reply.retry_wait_seconds = self._retry_wait
        try:
            usage = getattr(response, "usage", None)
            prompt_tokens = getattr(usage, "prompt_tokens", None)
            completion_tokens = getattr(usage, "completion_tokens", None)
            if type(prompt_tokens) is int and prompt_tokens >= 0:
                reply.prompt_tokens = prompt_tokens
                reply.tokens_in = prompt_tokens
            if type(completion_tokens) is int and completion_tokens >= 0:
                reply.completion_tokens = completion_tokens
                reply.tokens_out = completion_tokens
            reply.server_version = getattr(response, "deployment_version", None)
            reply.server_fingerprint = getattr(response, "system_fingerprint", None)
            choice = response.choices[0]
            reply.finish_reason = getattr(choice, "finish_reason", None)
            text = choice.message.content
            reply.response_chars = len(text) if isinstance(text, str) else None
            if reply.finish_reason != "stop" or not isinstance(text, str):
                return reply
        except (AttributeError, IndexError, TypeError):
            return reply
        except Exception as exc:
            exc.llm_reply = reply
            raise
        reply.text = text
        reply.failed = False
        # Technical diagnostics require a fresh response and never populate the scoring cache.
        if probe:
            return reply
        # top-k does not guarantee full label scoring; p_yes stays unknown.
        try:
            self._db.execute(
                "INSERT OR REPLACE INTO replies VALUES (?, ?, ?, ?, ?, ?)",
                (key, reply.text, reply.p_yes, reply.prompt_tokens, reply.completion_tokens, seconds),
            )
            self._db.commit()
        except Exception as exc:
            exc.llm_reply = reply
            raise
        return reply

    def supports_logprobs(self) -> bool:
        """Проба на фиксированном сообщении; кэш делает её одним сетевым вызовом.

        Отказ 4xx (сервер не принимает logprobs/top_logprobs) — False: это свойство сервера, повтор
        не поможет; способ оценки попадает во frozen, и смена его между dev и отложенной выборкой
        отвергается. Прочая упавшая проба — `LLMUnavailableError`, а не False: иначе временный сбой
        молча переключил бы оценку с logprobs на голоса.
        """
        from appeals.experiments.budget import require_probe_admission
        require_probe_admission(live=self._live_transport)
        key = self._key(PROBE_MESSAGES, 0., 0, True, DEFAULT_MAX_TOKENS)
        row = self._db.execute('SELECT supported, status FROM capabilities WHERE key = ?', (key,)).fetchone()
        if row is not None:
            self.logprobs_probe_status = row[1]
            return bool(row[0])
        reply = self.complete(PROBE_MESSAGES, temperature=0.0)
        if reply.failed and not reply.rejected:
            raise LLMUnavailableError("LLM не ответил на пробу logprobs: повторите прогон позже")
        supported = not reply.rejected and reply.p_yes is not None
        self.logprobs_probe_status = reply.rejected_status
        self._db.execute('INSERT OR REPLACE INTO capabilities VALUES (?, ?, ?)',
                         (key, int(supported), reply.rejected_status))
        self._db.commit()
        return supported


def _is_network_error(exc: Exception) -> bool:
    import openai

    return isinstance(exc, OSError | openai.APIConnectionError)  # TimeoutError — подкласс OSError


def _flatten(items: list) -> list[str]:
    out: list[str] = []
    for item in items:
        out.extend(_flatten(item) if isinstance(item, list) else [item])
    return out


class FakeLLM:
    """Заглушка с интерфейсом LLMClient. Правило смотрит только последнее сообщение:
    слово из `not_cb_words` → «нет» (p_yes 0.1), иначе «да» (0.9). `script` — ответы по порядку
    вызовов (вложенные списки разворачиваются), затем снова правило; `fail_every=n` — каждый n-й вызов падает.
    """

    def __init__(
        self,
        not_cb_words: list[str] | None = None,
        logprobs: bool = True,
        fail_every: int | None = None,
        script: list | None = None,
    ) -> None:
        self.not_cb_words = [w.lower() for w in not_cb_words or []]
        self.logprobs = logprobs
        self.fail_every = fail_every
        self.script = _flatten(script or [])
        self.calls = 0
        self.seen: list[list[dict]] = []

    def complete(
        self,
        messages: list[dict],
        *,
        temperature: float,
        run: int = 0,
        logprobs: bool = True,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> LLMReply:
        from appeals.experiments.budget import check_request_context
        check_request_context(messages, max_tokens)
        self.calls += 1
        self.seen.append(messages)
        if self.fail_every and self.calls % self.fail_every == 0:
            return _failed()
        content = messages[-1]["content"].lower()
        if self.calls <= len(self.script):
            text = self.script[self.calls - 1]
        else:
            text = "нет" if any(w in content for w in self.not_cb_words) else "да"
        p_yes = None
        if self.logprobs and logprobs:
            p_yes = {1: 0.9, 0: 0.1}.get(parse_yes_no(text))
        return LLMReply(text, p_yes, len(content.split()), 1, failed=False,
                        prompt_tokens=len(content.split()), completion_tokens=1)

    def supports_logprobs(self) -> bool:
        return self.logprobs
