"""Группы дублей и близких текстов: одна группа не должна попадать в разные части разбиения."""

from __future__ import annotations

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

DEFAULT_THRESHOLD = 0.9
_BLOCK = 1000  # число строк матрицы сходства, считаемых за один проход

_SPACES = re.compile(r"\s+")
_DIGITS = re.compile(r"\d")


def normalize_text(text: str) -> str:
    """Регистр, пробелы и цифры приводятся к единому виду (цифры -> `0`)."""
    return _SPACES.sub(" ", _DIGITS.sub("0", str(text).lower())).strip()


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, node: int) -> int:
        while self.parent[node] != node:
            self.parent[node] = self.parent[self.parent[node]]
            node = self.parent[node]
        return node

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def near_duplicate_groups(texts: list[str], threshold: float = DEFAULT_THRESHOLD) -> np.ndarray:
    """Номер группы для каждого текста.

    В одну группу попадают тексты, совпадающие после нормализации, и пары с косинусом TF-IDF по
    символьным 3-5-граммам не меньше `threshold`; связи замыкаются транзитивно (union-find).
    Номера идут подряд в порядке первого появления группы.
    """
    n = len(texts)
    if n == 0:
        return np.zeros(0, dtype=int)
    norm = [normalize_text(t) for t in texts]
    uf = _UnionFind(n)

    first_seen: dict[str, int] = {}
    for i, text in enumerate(norm):
        uf.union(first_seen.setdefault(text, i), i)

    try:
        matrix = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), sublinear_tf=True).fit_transform(norm)
    except ValueError:  # ни одного символьного n-грамма (все тексты короче 3 символов)
        matrix = None
    if matrix is not None:
        transposed = matrix.T.tocsc()
        cutoff = threshold - 1e-9
        for start in range(0, n, _BLOCK):
            sims = (matrix[start:start + _BLOCK] @ transposed).tocoo()
            keep = (sims.data >= cutoff) & (sims.row + start < sims.col)
            for i, j in zip(sims.row[keep] + start, sims.col[keep]):
                uf.union(int(i), int(j))

    labels: dict[int, int] = {}
    return np.array([labels.setdefault(uf.find(i), len(labels)) for i in range(n)], dtype=int)


def group_report(groups, labels) -> dict[str, int]:
    """Безопасные агрегаты; конфликтующие группы требуют проверки до разбиения."""
    import pandas as pd

    frame = pd.DataFrame({"group": groups, "label": labels})
    sizes = frame.groupby("group").size()
    return {"n_groups": len(sizes), "max_group_size": int(sizes.max()) if len(sizes) else 0,
            "multi_groups": int((sizes > 1).sum()),
            "conflicting_groups": int((frame.groupby("group").label.nunique() > 1).sum())}
