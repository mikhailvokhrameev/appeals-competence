"""Логистическая регрессия на эмбеддингах (один эмбеддер для всех подходов)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from appeals.models.base import CostLog


class EncoderLR:
    """Эмбеддинги текстов -> логистическая регрессия; оценка — вероятность класса «ЦБ».

    Учёт стоимости: `cost.seconds` — только инференс (`predict_proba`): `charged_seconds` эмбеддера
    (сохранённое время вычисления каждого запрошенного текста, одинаковое при попадании в кэш и при
    промахе) плюс время регрессии. Эмбеддинг обучающей выборки в `fit` — обучение, в стоимость не входит.
    """

    name = "encoder_lr"

    def __init__(
        self,
        embedder,
        C: float = 1.0,
        class_weight: str | None = "balanced",
        seed: int = 20261022,
        max_iter: int = 2000,
    ) -> None:
        self.embedder = embedder
        self.cost = CostLog()
        self.C = C
        self.class_weight = class_weight
        self.seed = seed
        self.max_iter = max_iter
        self._clf: LogisticRegression | None = None

    def fit(self, texts: list[str], labels: np.ndarray, meta: pd.DataFrame | None) -> EncoderLR:
        x = self.embedder.encode(list(texts))
        self._clf = LogisticRegression(
            C=self.C, class_weight=self.class_weight, max_iter=self.max_iter, random_state=self.seed
        ).fit(x, np.asarray(labels))
        return self

    def predict_proba(self, texts: list[str], meta: pd.DataFrame | None) -> np.ndarray:
        if self._clf is None:
            raise RuntimeError("EncoderLR: сначала fit")
        embedding_before = self.embedder.charged_seconds
        x = self.embedder.encode(list(texts))
        embedding_spent = self.embedder.charged_seconds - embedding_before
        start = time.perf_counter()
        p = self._clf.predict_proba(x)[:, 1].astype(float)
        self.cost.seconds += embedding_spent + (time.perf_counter() - start)
        return p

    def frozen_state(self) -> dict:
        # только имя каталога модели: манифест попадает в git, путь на сервере там не нужен
        from appeals.experiments.protocol import digest, artifact_identity
        fingerprint = (self.embedder.artifact_fingerprint() if hasattr(self.embedder, 'artifact_fingerprint')
                       else digest({'fake_embedder_dim': self.embedder.dim}) if hasattr(self.embedder, 'dim')
                       else artifact_identity(Path(self.embedder.model_path))['fingerprint'])
        state = {"embedder_fingerprint": fingerprint}
        max_length = getattr(self.embedder, "max_length", None)
        if max_length is not None:  # у подделки длины нет
            state["max_length"] = max_length
        return state
