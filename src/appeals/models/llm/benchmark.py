"""Ограниченный замер API на встроенных синтетических входах."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from time import monotonic

from appeals.config import load_settings

PROMPTS = (
    "Назови одним словом цвет ясного неба.",
    "Ответь одним словом: является ли квадрат прямоугольником?",
    "Напиши словами результат сложения двух и трёх.",
)
MAX_INPUT_BYTES = 256
MAX_OUTPUT_TOKENS = 64
TIMEOUT_SECONDS = 15
USAGE_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")


async def _measure(report: dict) -> None:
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
        max_retries=0,
        http_client=DefaultAsyncHttpxClient(follow_redirects=False),
    ) as client:
        for prompt in PROMPTS:
            report["attempts"] += 1
            start = monotonic()
            try:
                async with asyncio.timeout(TIMEOUT_SECONDS):
                    response = await client.chat.completions.create(
                        model=model,
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=MAX_OUTPUT_TOKENS,
                        temperature=0,
                    )
                if not response.choices:
                    raise ValueError("missing completion")
            finally:
                report["attempt_seconds"].append(monotonic() - start)
            report["responses"] += 1
            usage = getattr(response, "usage", None)
            for field in USAGE_FIELDS:
                value = getattr(usage, field, None)
                previous = report["usage"][field]
                report["usage"][field] = previous + value if (
                    previous is not None and type(value) is int and value >= 0
                ) else None


def llm_api_benchmark() -> int:
    report = {
        "status": "ok",
        "attempts": 0,
        "responses": 0,
        "attempt_seconds": [],
        "usage": dict.fromkeys(USAGE_FIELDS, 0),
    }
    start = monotonic()
    log_level = logging.root.manager.disable
    # SDK и HTTP-транспорт могут логировать адрес, тело запросов и детали ошибок.
    logging.disable(max(log_level, logging.CRITICAL))
    try:
        asyncio.run(_measure(report))
    except TimeoutError:
        report["status"] = "timeout"
    except Exception:
        report["status"] = "request_error" if report["attempts"] else "setup_error"
    finally:
        logging.disable(log_level)
    report["seconds"] = monotonic() - start
    if not report["responses"]:
        report["usage"] = dict.fromkeys(USAGE_FIELDS)
    output_tokens = report["usage"]["completion_tokens"]
    response_seconds = sum(report["attempt_seconds"][:report["responses"]])
    report["completion_tokens_per_second"] = (
        output_tokens / response_seconds if output_tokens is not None and response_seconds > 0 else None
    )
    print(json.dumps(report, allow_nan=False))
    return 0 if report["status"] == "ok" else 2
