"""Тривиальный метод «всё — ЦБ»: нижняя граница для сравнения."""

from __future__ import annotations

import numpy as np
import pandas as pd

from appeals.config import Settings
from appeals.models.base import CostLog


class AllCB:
    """Каждому обращению — оценка 1.0 (полнота 1, точность равна доле «ЦБ»)."""

    name = "all_cb"

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings
        self.cost = CostLog()

    def fit(self, texts: list[str], labels: np.ndarray, meta: pd.DataFrame | None) -> AllCB:
        return self

    def predict_proba(self, texts: list[str], meta: pd.DataFrame | None) -> np.ndarray:
        return np.ones(len(texts), dtype=float)

    def frozen_state(self) -> dict:
        return {}
