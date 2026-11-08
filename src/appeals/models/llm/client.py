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
PARSE_VERSION = 1  # увеличить при изменении parse_yes_no / _p_yes; влияет на кэш и frozen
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
    rejected_status: int | None = None


def _failed(rejected: bool = False) -> LLMReply:
    return LLMReply(text=None, p_yes=None, tokens_in=0, tokens_out=0, failed=True, rejected=rejected)


_ANSWER_RE = re.compile(r"(?<!\w)(не\s+цб|нет|да|цб|не)(?!\w)")


def parse_yes_no(text: str | None) -> int | None:
    """1 для «да/ЦБ», 0 для «нет/не ЦБ», None для пустого и неразборчивого ответа.

    Ответ — первое отдельное слово «да», «нет», «ЦБ» или «не ЦБ» («Ответ: да», «да, относится»).
    «ЦБ» после отдельного «не» («не относится к ЦБ») — неразборчиво, а не «да».
    """
    if not text:
        return None
    negated = False
    for match in _ANSWER_RE.finditer(text.lower()):
        word = match.group(1)
        if word == "не":
            negated = True
        elif word == "цб":
            return None if negated else 1
        else:
            return 1 if word == "да" else 0
    return None


def _p_yes(choice: Any) -> float | None:
    """P(да)/(P(да)+P(нет)) по top_logprobs первого токена; None, если нет ни того, ни другого."""
    try:
        top = choice.logprobs.content[0].top_logprobs
    except (AttributeError, IndexError, TypeError):
        return None
    yes = no = 0.0
    for item in top or []:
        token = item.token.strip().lower()
        if token in _YES_TOKENS:
            yes += math.exp(item.logprob)
        elif token in _NO_TOKENS:
            no += math.exp(item.logprob)
    if yes + no == 0:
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
    ) -> None:
        base_url, api_key, self.model = settings.require_llm()
        self._host = urlsplit(base_url).netloc  # в ключе кэша: та же модель у другого провайдера — другие ответы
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

    def _key(self, messages: list[dict], temperature: float, run: int, logprobs: bool, max_tokens: int) -> str:
        # float(): 0 и 0.0 — один ключ; sort_keys: порядок ключей в сообщениях не влияет
        payload = json.dumps(
            [PARSE_VERSION, self._host, self.model, messages, float(temperature), run, logprobs, max_tokens],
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
        for attempt in range(self.max_retries + 1):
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
    ) -> LLMReply:
        key = self._key(messages, temperature, run, logprobs, max_tokens)
        row = self._db.execute(
            "SELECT text, p_yes, tokens_in, tokens_out, seconds FROM replies WHERE key = ?", (key,)
        ).fetchone()
        if row is not None:
            return LLMReply(row[0], row[1], row[2], row[3], failed=False, cached=True, seconds=row[4])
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
            reply.seconds = time.monotonic() - start
            return reply
        seconds = time.monotonic() - start
        if response is None:
            return _failed()
        choice = response.choices[0]
        usage = response.usage
        reply = LLMReply(
            text=choice.message.content,
            p_yes=_p_yes(choice) if logprobs else None,
            tokens_in=getattr(usage, "prompt_tokens", 0) or 0,
            tokens_out=getattr(usage, "completion_tokens", 0) or 0,
            failed=False,
            seconds=seconds,
        )
        self._db.execute(
            "INSERT OR REPLACE INTO replies VALUES (?, ?, ?, ?, ?, ?)",
            (key, reply.text, reply.p_yes, reply.tokens_in, reply.tokens_out, seconds),
        )
        self._db.commit()
        return reply

    def supports_logprobs(self) -> bool:
        """Проба на фиксированном сообщении; кэш делает её одним сетевым вызовом.

        Отказ 4xx (сервер не принимает logprobs/top_logprobs) — False: это свойство сервера, повтор
        не поможет; способ оценки попадает во frozen, и смена его между dev и отложенной выборкой
        отвергается. Прочая упавшая проба — `LLMUnavailableError`, а не False: иначе временный сбой
        молча переключил бы оценку с logprobs на голоса.
        """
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
        return LLMReply(text, p_yes, len(content.split()), 1, failed=False)

    def supports_logprobs(self) -> bool:
        return self.logprobs
