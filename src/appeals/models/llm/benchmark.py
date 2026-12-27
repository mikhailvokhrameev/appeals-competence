"""Ограниченный замер API на встроенных синтетических входах."""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic
from typing import TextIO

from appeals.config import load_settings

PROMPTS = (
    "Назови одним словом цвет ясного неба.",
    "Ответь одним словом: является ли квадрат прямоугольником?",
    "Напиши словами результат сложения двух и трёх.",
)
MAX_INPUT_BYTES = 256
MAX_OUTPUT_TOKENS = 64
TIMEOUT_SECONDS = 15
MAX_RETRIES = 0
TEMPERATURE = 0
USAGE_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")


@dataclass
class Measurements:
    attempt_seconds: list[float] = field(default_factory=list)
    response_seconds: float = 0.0
    responses: int = 0
    usage: dict[str, int | None] = field(default_factory=lambda: dict.fromkeys(USAGE_FIELDS, 0))

    def record_response(self, usage: object) -> None:
        self.responses += 1
        self.response_seconds += self.attempt_seconds[-1]
        for name, previous in self.usage.items():
            value = getattr(usage, name, None)
            self.usage[name] = (
                previous + value if previous is not None and type(value) is int and value >= 0 else None
            )


async def _measure(measurements: Measurements) -> None:
    from openai import AsyncOpenAI, DefaultAsyncHttpxClient

    # Путь служит только для загрузки настроек без обязательного APPEALS_DATA_DIR.
    settings = load_settings(Path(".env"), state_dir=Path("."))
    if settings.fake_backends:
        raise ValueError("live transport disabled")
    base_url, api_key, model = settings.require_llm()
    if any(len(prompt.encode("utf-8")) > MAX_INPUT_BYTES for prompt in PROMPTS):
        raise ValueError("synthetic prompt exceeds the input limit")

    async with AsyncOpenAI(
        base_url=base_url,
        api_key=api_key,
        timeout=TIMEOUT_SECONDS,
        max_retries=MAX_RETRIES,
        http_client=DefaultAsyncHttpxClient(follow_redirects=False),
    ) as client:
        for prompt in PROMPTS:
            start = monotonic()
            try:
                async with asyncio.timeout(TIMEOUT_SECONDS):
                    response = await client.chat.completions.create(
                        model=model,
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=MAX_OUTPUT_TOKENS,
                        temperature=TEMPERATURE,
                    )
                content = response.choices[0].message.content if response.choices else None
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("missing completion text")
            finally:
                measurements.attempt_seconds.append(monotonic() - start)
            measurements.record_response(getattr(response, "usage", None))


def llm_api_benchmark(output: TextIO | None = None) -> int:
    measurements = Measurements()
    status = "ok"
    start = monotonic()
    log_level = logging.root.manager.disable
    # SDK и HTTP-транспорт могут логировать адрес, тело запросов и детали ошибок.
    logging.disable(max(log_level, logging.CRITICAL))
    try:
        from openai import APITimeoutError

        try:
            asyncio.run(_measure(measurements))
        except (TimeoutError, APITimeoutError):
            status = "timeout"
    except KeyboardInterrupt:
        status = "interrupted"
    except Exception:
        status = "request_error" if measurements.attempt_seconds else "setup_error"
    finally:
        logging.disable(log_level)

    usage = measurements.usage if measurements.responses else dict.fromkeys(USAGE_FIELDS)
    output_tokens = usage["completion_tokens"]
    response_seconds = measurements.response_seconds
    report = {
        "status": status,
        "conditions": {
            "planned_requests": len(PROMPTS),
            "concurrency": 1,
            "max_input_bytes": MAX_INPUT_BYTES,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "timeout_seconds": TIMEOUT_SECONDS,
            "max_retries": MAX_RETRIES,
            "temperature": TEMPERATURE,
        },
        "attempts": len(measurements.attempt_seconds),
        "responses": measurements.responses,
        "attempt_seconds": measurements.attempt_seconds,
        "usage": usage,
        "seconds": monotonic() - start,
        "completion_tokens_per_second": (
            output_tokens / response_seconds if output_tokens is not None and response_seconds > 0 else None
        ),
    }
    serialized = json.dumps(report, allow_nan=False)
    if output is not None:
        print(serialized, file=output)
    print(serialized)
    return 0 if status == "ok" else 2
