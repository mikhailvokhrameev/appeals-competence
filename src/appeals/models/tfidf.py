"""TF-IDF (слова и символы) + логистическая регрессия."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from appeals.config import Settings
from appeals.models.base import CostLog


class TfidfLR:
    """Словные и символьные n-граммы TF-IDF, на них — логистическая регрессия."""

    name = "tfidf_lr"

    def __init__(
        self,
        C: float = 1.0,
        word_ngrams: tuple[int, int] = (1, 2),
        char_ngrams: tuple[int, int] = (3, 5),
        class_weight: str | None = "balanced",
        seed: int = 20261022,
        sublinear_tf: bool = True,
        max_iter: int = 2000,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings
        self.cost = CostLog()
        self.C = C
        self.word_ngrams = tuple(word_ngrams)
        self.char_ngrams = tuple(char_ngrams)
        self.class_weight = class_weight
        self.seed = seed
        self.sublinear_tf = sublinear_tf
        self.max_iter = max_iter
        self._pipe: Pipeline | None = None

    def fit(self, texts: list[str], labels: np.ndarray, meta: pd.DataFrame | None) -> TfidfLR:
        features = FeatureUnion([
            ("word", TfidfVectorizer(analyzer="word", ngram_range=self.word_ngrams, sublinear_tf=self.sublinear_tf)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=self.char_ngrams, sublinear_tf=self.sublinear_tf)),
        ])
        clf = LogisticRegression(
            C=self.C, class_weight=self.class_weight, max_iter=self.max_iter, random_state=self.seed
        )
        self._pipe = Pipeline([("features", features), ("clf", clf)]).fit(texts, np.asarray(labels))
        return self

    def predict_proba(self, texts: list[str], meta: pd.DataFrame | None) -> np.ndarray:
        if self._pipe is None:
            raise RuntimeError("TfidfLR: сначала fit")
        start = time.perf_counter()
        p = self._pipe.predict_proba(texts)[:, 1].astype(float)
        self.cost.seconds += time.perf_counter() - start
        return p

    def frozen_state(self) -> dict:
        return {}
