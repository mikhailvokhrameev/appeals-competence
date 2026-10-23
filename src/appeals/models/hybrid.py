"""Гибрид: дешёвый классификатор решает уверенные случаи, LLM — неуверенную полосу его оценок."""

from __future__ import annotations

import numpy as np
import pandas as pd

from appeals.models.base import CostLog, Method


class Hybrid:
    """Оценка дешёвого метода; для обращений с `lo < p < hi` — оценка LLM-метода.

    Полоса строгая: оценка, равная `lo` или `hi`, остаётся оценкой дешёвого метода. `NaN` от LLM
    (отказ) — остаётся оценка дешёвого метода, счётчик `llm_fallback`. `stage_counts` — `n`
    (обращений), `llm` (ушло на LLM), `llm_fallback`; харнесс суммирует их по фолдам и пишет
    `llm_share` — долю обращений, на которые потрачен вызов LLM. Полоса выбирается харнессом на dev
    (`select_band`) из кандидатов `bands` конфига и попадает во `frozen_state()`.
    """

    name = "hybrid"

    def __init__(self, cheap: Method, llm: Method, band: tuple[float, float] | list[float]) -> None:
        if len(band) != 2 or not 0.0 <= band[0] < band[1] <= 1.0:
            raise ValueError(f"полоса гибрида должна быть [lo, hi] с 0 ≤ lo < hi ≤ 1, получено {list(band)}")
        self.cheap, self.llm = cheap, llm
        self.band = (float(band[0]), float(band[1]))
        self.stage_counts = {"n": 0, "llm": 0, "llm_fallback": 0}

    @property
    def cost(self) -> CostLog:
        """Сумма стоимостей дешёвого метода и LLM за все вызовы `predict_proba`."""
        return CostLog().add(self.cheap.cost).add(self.llm.cost)

    def fit(self, texts: list[str], labels: np.ndarray, meta: pd.DataFrame) -> Hybrid:
        """Оба метода обучаются на одних и тех же данных (LLM — выбор примеров few-shot)."""
        self.cheap.fit(texts, labels, meta)
        self.llm.fit(texts, labels, meta)
        return self

    def predict_proba(self, texts: list[str], meta: pd.DataFrame) -> np.ndarray:
        scores = np.asarray(self.cheap.predict_proba(texts, meta), dtype=float).copy()
        lo, hi = self.band
        idx = np.flatnonzero((scores > lo) & (scores < hi))
        self.stage_counts["n"] += len(texts)
        self.stage_counts["llm"] += len(idx)
        if len(idx):
            sub_meta = meta.iloc[idx].reset_index(drop=True) if meta is not None else None
            llm_scores = np.asarray(self.llm.predict_proba([texts[i] for i in idx], sub_meta), dtype=float)
            ok = np.isfinite(llm_scores)
            self.stage_counts["llm_fallback"] += int((~ok).sum())
            scores[idx[ok]] = llm_scores[ok]
        return scores

    def frozen_state(self) -> dict:
        """Полоса и frozen обоих методов вложенными словарями (сверяются с dev перед отложенной выборкой)."""
        return {"band": list(self.band), "cheap": self.cheap.frozen_state(), "llm": self.llm.frozen_state()}
