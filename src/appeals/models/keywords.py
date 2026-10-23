"""Словарный метод: оценка по числу признаков компетенции ЦБ и иных органов в тексте."""

from __future__ import annotations

import hashlib
import math
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from appeals.config import Settings
from appeals.models.base import CostLog

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LEXICON = REPO_ROOT / "experiments" / "configs" / "keywords_lexicon.yaml"
_TOKEN = re.compile(r"\w+")


def _normalise(text: str) -> str:
    return text.lower().replace("ё", "е")


class Keywords:
    """score = sigmoid(n_cb − n_other); n — число различных основ словаря, найденных в тексте.

    Основа находится, если с неё начинается какой-либо токен; элементы из нескольких слов
    ищутся как подстрока. Без совпадений оценка 0.5. Обучения нет: `fit` ничего не делает.
    """

    name = "keywords"

    def __init__(self, lexicon_path: str | Path | None = None, settings: Settings | None = None) -> None:
        self.settings = settings
        self.cost = CostLog()
        self.lexicon_path = Path(lexicon_path) if lexicon_path else DEFAULT_LEXICON
        raw = self.lexicon_path.read_bytes()
        self._sha256 = hashlib.sha256(raw).hexdigest()
        lexicon = yaml.safe_load(raw)
        self._cb = self._stems(lexicon["cb"])
        self._other = self._stems(lexicon["other"])

    @staticmethod
    def _stems(items: list[str]) -> list[str]:
        return sorted({_normalise(str(s)).strip() for s in items if str(s).strip()})

    @staticmethod
    def _hits(stems: list[str], text: str, tokens: list[str]) -> int:
        n = 0
        text = " ".join(text.split())  # единый пробел: многословные основы не промахиваются через перенос строки
        for stem in stems:
            if " " in stem:
                n += stem in text
            else:
                n += any(t.startswith(stem) for t in tokens)
        return n

    def fit(self, texts: list[str], labels: np.ndarray, meta: pd.DataFrame) -> Keywords:
        return self

    def predict_proba(self, texts: list[str], meta: pd.DataFrame) -> np.ndarray:
        start = time.perf_counter()
        scores = np.empty(len(texts), dtype=float)
        for i, raw in enumerate(texts):
            text = _normalise(raw)
            tokens = _TOKEN.findall(text)
            diff = self._hits(self._cb, text, tokens) - self._hits(self._other, text, tokens)
            scores[i] = 1.0 / (1.0 + math.exp(-diff))
        self.cost.seconds += time.perf_counter() - start
        return scores

    def frozen_state(self) -> dict:
        return {"lexicon_sha256": self._sha256}
