"""Каскад LLM: голосование прогонов -> согласие -> проверочный промпт; оценка непрерывная."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from appeals.models.base import CostLog
from appeals.models.llm.client import DEFAULT_MAX_TOKENS
from appeals.models.llm.prompting import LLMPrompt

STAGE_COLUMNS = ["id", "v", "unanimous", "verified", "score"]


class Cascade:
    """Три этапа на каждое обращение, оценка — число в [0, 1], а не только «да/нет».

    1. `n_runs` прогонов промпта классификации (при нескольких — с температурой > 0); `v` — доля
       «да» среди разобранных ответов. Нет ни одного разобранного — `NaN` (счётчик `failed`).
    2. Все разобранные прогоны согласны — оценка `v` (0 или 1), проверки нет (`unanimous`).
    3. Иначе — проверочный промпт с тем же правилом метки при температуре 0 (`verified`); оценка —
       P(да) проверки при поддержке logprobs, иначе её разобранный ответ. Проверка упала или не
       разобрана — оценка `v` (`verify_failed`).

    Примеры few-shot (`k_shot`) — только в промпте классификации. Обрезки текста по умолчанию нет.
    `stage_counts` суммирует харнесс по фолдам; `stage_log` (id, v, unanimous, verified, score) копится
    по вызовам `predict_proba` и живёт только в памяти: в нём ID обращений.
    """

    name = "cascade"

    def __init__(
        self,
        client,
        classify_prompt: str | Path,
        verify_prompt: str | Path,
        n_runs: int = 3,
        k_shot: int = 0,
        max_chars: int | None = None,
        temperature: float | None = None,
        seed: int = 20261022,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        self.classifier = LLMPrompt(client, classify_prompt, k_shot=k_shot, n_runs=n_runs,
                                    temperature=temperature, max_chars=max_chars, seed=seed, votes_only=True,
                                    max_tokens=max_tokens)
        self.verifier = LLMPrompt(client, verify_prompt, n_runs=1, temperature=0.0, max_chars=max_chars,
                                  max_tokens=max_tokens)
        self.stage_counts = {"n": 0, "unanimous": 0, "verified": 0, "failed": 0, "verify_failed": 0}
        self._log: list[dict] = []

    @property
    def cost(self) -> CostLog:
        """Стоимость обоих этапов (каждый ответ, включая попадания в кэш)."""
        return CostLog().add(self.classifier.cost).add(self.verifier.cost)

    @property
    def stage_log(self) -> pd.DataFrame:
        return pd.DataFrame(self._log, columns=STAGE_COLUMNS)

    def fit(self, texts: list[str], labels: np.ndarray, meta: pd.DataFrame) -> Cascade:
        """Выбрать примеры few-shot для классификации; больше ничего."""
        self.classifier.fit(texts, labels, meta)
        return self

    def _score(self, text: str) -> tuple[float, bool, bool, float]:
        """(v, единогласно, ушло на проверку, оценка) одного обращения; счётчики обновляются здесь."""
        votes = self.classifier.votes(text)
        self.stage_counts["n"] += 1
        if not votes:
            self.stage_counts["failed"] += 1
            return float("nan"), False, False, float("nan")
        v = float(np.mean(votes))
        if len(set(votes)) == 1:
            self.stage_counts["unanimous"] += 1
            return v, True, False, v
        self.stage_counts["verified"] += 1
        checked = self.verifier.score(text)
        if np.isnan(checked):
            self.stage_counts["verify_failed"] += 1
            return v, False, True, v
        return v, False, True, checked

    def predict_proba(self, texts: list[str], meta: pd.DataFrame) -> np.ndarray:
        ids = meta["id"].tolist() if meta is not None else [None] * len(texts)
        scores = []
        for item_id, text in zip(ids, texts):
            v, unanimous, verified, score = self._score(text)
            self._log.append({"id": item_id, "v": v, "unanimous": unanimous, "verified": verified, "score": score})
            scores.append(score)
        return np.array(scores, dtype=float)

    def stage_summary(self) -> dict:
        """Доли обращений по этапам: `{k}_share` для каждого счётчика, кроме `n` (0.0 без обращений)."""
        n = self.stage_counts["n"]
        return {f"{k}_share": v / n if n else 0.0 for k, v in self.stage_counts.items() if k != "n"}

    def frozen_state(self) -> dict:
        """Frozen обоих промптов вложенными словарями; этап 1 всегда голосует."""
        return {"classify": self.classifier.frozen_state(), "verify": self.verifier.frozen_state()}
