"""Общий интерфейс методов и учёт стоимости прогона."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd


@dataclass
class CostLog:
    """Стоимость прогона: вызовы LLM, токены, отказы, время (с)."""

    llm_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    failures: int = 0
    seconds: float = 0.0
    network_attempts: int = 0
    cache_hits: int = 0
    retry_wait_seconds: float = 0.0
    historical_seconds: float = 0.0
    calls_with_prompt_tokens: int = 0
    calls_with_completion_tokens: int = 0

    def add(self, other: CostLog) -> CostLog:
        """Прибавить `other` на месте; возвращает self."""
        for f in fields(self):
            setattr(self, f.name, getattr(self, f.name) + getattr(other, f.name))
        return self

    def per_item(self, n: int) -> dict:
        """Каждое поле, делённое на число обращений (0.0 при n = 0)."""
        return {k: float(v) / n if n > 0 else 0.0 for k, v in asdict(self).items()}


@runtime_checkable
class Method(Protocol):
    """Метод классификации; оценка — P(ЦБ), `NaN` — отказ.

    Классификаторы получают `meta=None`. Гибрид использует группы для разбиения и ID для журнала. Конструктор принимает
    `settings` (`appeals.config.Settings`) и параметры из спецификации эксперимента.
    `frozen_state()` — всё, что фиксируется до отложенной выборки: хэши промптов, число и хэш
    примеров few-shot (не их ID), полоса гибрида и т. п.
    """

    name: str
    cost: CostLog

    def fit(self, texts: list[str], labels: np.ndarray, meta: pd.DataFrame | None) -> Method: ...

    def predict_proba(self, texts: list[str], meta: pd.DataFrame | None) -> np.ndarray: ...

    def frozen_state(self) -> dict: ...
